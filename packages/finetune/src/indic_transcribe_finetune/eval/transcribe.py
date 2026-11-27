"""Manifest reading and the (lazy-NeMo) transcriber.

``Transcriber`` is a protocol so the evaluation pipeline is testable on CPU with fakes. The NeMo
implementation imports NeMo only when constructed. NEEDS NeMo/GPU verification (tests/nemo, tests/gpu).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Protocol

from ..adapters import contracts
from ..errors import ConfigError


class Transcriber(Protocol):
    def __call__(self, entries: list[dict]) -> list[str]: ...


_FLAG = {"true": True, "false": False, True: True, False: False}


def row_mode(row: dict, default: str = "native") -> str:
    """Output mode of a manifest row: ``mode`` (a mode name), else the ``itn`` / ``romanized`` flags, which must be the
    strings ``"true"`` / ``"false"`` (or JSON booleans). Anything else is refused: other spellings that NeMo itself
    accepts (``"yes"``, ``"1"``, ``"<|itn|>"``) used to be read as false, so an ITN row was decoded and scored as native."""
    where = f"row {row.get('id')}"
    if row.get("mode"):
        if row["mode"] not in contracts.modes():
            raise ConfigError(f"{where}: unknown mode {row['mode']!r}; expected one of {sorted(contracts.modes())}")
        return str(row["mode"])
    if "itn" in row or "romanized" in row:
        flags = []
        for k in ("itn", "romanized"):
            v = row.get(k, False)
            if not isinstance(v, (bool, str)) or v not in _FLAG:
                raise ConfigError(f"{where}: {k}={v!r} is not a mode flag; use the strings \"true\" / \"false\" "
                                  "(as `itdb` writes them) or a \"mode\" column (native | itn | romanized)")
            flags.append(_FLAG[v])
        try:
            return contracts.mode_name_from_flags(*flags)
        except ValueError as e:
            raise ConfigError(f"{where}: {e}") from e
    return default


def check_language(lang: str, where: str, family: str | None = None) -> None:
    """The prompt takes the model's own language codes; anything else fails deep inside NeMo with no useful message."""
    known = contracts.languages(family or "flex")
    if lang in known:
        return
    if family and lang in contracts.languages("flex"):
        raise ConfigError(f"{where}: language {lang!r} is not a language of the {family} model")
    hint = contracts.language_code_hint(lang)
    raise ConfigError(
        f"{where}: unknown language code {lang!r}" + (f" (did you mean {hint!r}?)" if hint else "") + ". Use the model's "
        "codes: ISO 639-1 two-letter codes where one exists (kn, not kan; hi, not hin), three-letter ISO 639-3 codes "
        f"for the rest: {' '.join(sorted(known))}")


def resolve_audio_path(audio: str, manifest_dir: Path) -> str:
    """A relative ``audio_filepath`` is relative to the manifest that names it (the NeMo convention, and what `itdb`
    writes in ``packed/flat``); the path is made absolute here because decoding reads it through a manifest written
    elsewhere. A relative path found only under the current directory is accepted too."""
    p = Path(audio)
    if p.is_absolute() or "://" in str(audio):
        return str(audio)
    for base in (manifest_dir, Path.cwd()):
        if (base / p).is_file():
            return str((base / p).resolve())
    return str(audio)


def read_manifest(path: str | Path, limit: int | None = None, family: str | None = None) -> list[dict]:
    """``family``: also refuse languages and modes the model does not have (Core has no itn / romanized mode)."""
    rows = []
    mdir = Path(path).resolve().parent
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise ConfigError(f"{path}:{ln}: invalid JSON ({e})") from e
            lang = r.get("target_lang") or r.get("lang") or r.get("source_lang")
            if not lang or "audio_filepath" not in r:
                raise ConfigError(f"{path}:{ln}: needs audio_filepath and a language (target_lang|lang)")
            check_language(lang, f"{path}:{ln}", family)
            try:
                mode = row_mode({**r, "id": r.get("id", f"row{ln}")})
            except ConfigError as e:
                raise ConfigError(f"{path}:{ln}: {e}") from e
            if family and mode not in contracts.model_modes(family):
                raise ConfigError(f"{path}:{ln}: mode {mode!r} is not a mode of the {family} model "
                                  f"({', '.join(contracts.model_modes(family))})")
            refs = r.get("references") or []
            audio = resolve_audio_path(r["audio_filepath"], mdir)
            dur = float(r.get("duration") or 0.0)
            if dur <= 0:   # a plain id/audio/text/lang manifest has no duration column: read it from the audio header
                try:
                    import soundfile as sf
                    dur = float(sf.info(audio).duration)
                except Exception:
                    dur = 0.0
            rows.append({"id": r.get("id", f"row{ln}"), "audio_filepath": audio,
                         "duration": dur, "lang": lang, "mode": mode,
                         "reference": r.get("text", ""), "references": list(refs),
                         "is_silence": bool(r.get("is_silence", False)), "pnc": r.get("pnc", "yes")})
            if limit and len(rows) >= limit:
                break
    return rows


def prompt_entry(r: dict) -> dict:
    """Prompt fields for one row; ``source_lang == target_lang`` always (no translation at inference)."""
    itn, rom = contracts.mode_prompt_tuple(r["mode"])
    return {"audio_filepath": r["audio_filepath"], "duration": r["duration"], "taskname": "asr",
            "source_lang": r["lang"], "target_lang": r["lang"], "pnc": r.get("pnc", "yes"),
            "itn": "true" if itn else "false", "romanized": "true" if rom else "false", "text": ""}


def default_device() -> str:
    """``cuda`` when a GPU is visible, else ``cpu`` (slow, but `itf eval` only warns about that; it must not crash)."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class NemoTranscriber:
    """Greedy decode of a ``.nemo`` (or a Lightning .ckpt restored into the base architecture)."""

    def __init__(self, model_path: str, batch_size: int = 16, device: str | None = None, allow_untested: bool = False,
                 workdir: str | Path = "."):
        from ..compat import plugin
        plugin.apply(allow_untested=allow_untested)
        from nemo.collections.asr.models import EncDecMultiTaskModel
        device = device or default_device()
        self.model = EncDecMultiTaskModel.restore_from(model_path, map_location=device)
        self.model.eval()
        self.batch_size = batch_size
        self.workdir = Path(workdir)

    def __call__(self, entries: list[dict]) -> list[str]:
        import tempfile
        self.workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", dir=self.workdir, delete=False,
                                         encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            mf = f.name
        try:
            out = self.model.transcribe(audio=mf, batch_size=self.batch_size, return_hypotheses=False,
                                        verbose=False)
        finally:
            Path(mf).unlink(missing_ok=True)
        if isinstance(out, tuple):  # older NeMo returns (best, all)
            out = out[0]
        return [getattr(h, "text", h) for h in out]


def run_transcription(rows: list[dict], transcriber: Callable[[list[dict]], list[str]],
                      clock: Callable[[], float] = time.perf_counter) -> tuple[list[dict], float]:
    t0 = clock()
    hyps = transcriber([prompt_entry(r) for r in rows])
    wall = clock() - t0
    if len(hyps) != len(rows):
        raise ConfigError(f"transcriber returned {len(hyps)} hypotheses for {len(rows)} rows")
    out = []
    for r, h in zip(rows, hyps):
        out.append({**r, "hypothesis": h or ""})
    return out, wall
