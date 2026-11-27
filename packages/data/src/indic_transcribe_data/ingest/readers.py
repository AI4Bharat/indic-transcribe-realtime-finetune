"""Manifest readers for short transcribed clips: jsonl, csv, tsv, Kaldi dirs, HF audiofolder-style folders.
Every reader yields plain dicts with canonical keys; paths are kept as given (relative to the audio root)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from ..config.recipe import SourceCfg

DEFAULTS = {
    "id": ("id", "utt_id", "utterance_id", "source_record_id"),
    "audio": ("audio_filepath", "audio", "path", "file_name", "wav"),
    "text": ("text", "transcript", "transcription", "sentence"),
    "lang": ("lang", "language", "source_lang"),
    "mode": ("mode", "output_mode"),
    "itn": ("itn",),
    "romanized": ("romanized",),
    "speaker": ("speaker_id", "speaker", "client_id"),
    "document": ("document_id", "doc_id"),
    "duration": ("duration",),
    "transliterated": ("text_native", "text_transliterated"),   # realtime: transcript with Latin words in native script
}


class SourceError(ValueError):
    pass


def _pick(row: dict, cfg: SourceCfg, key: str):
    names = (cfg.columns[key],) if key in cfg.columns else DEFAULTS[key]
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def _normalise_row(row: dict, cfg: SourceCfg) -> dict:
    out = {k: _pick(row, cfg, k) for k in DEFAULTS}
    for k in ("itn", "romanized"):
        if isinstance(out[k], bool):
            out[k] = "true" if out[k] else "false"   # accept bool from JSON but store the manifest string
    if out["duration"] is not None:
        try:
            out["duration"] = float(out["duration"])
        except (TypeError, ValueError):
            out["duration"] = None
    for k in ("id", "audio", "text", "speaker", "document", "lang", "mode", "transliterated"):
        if out[k] is not None and not isinstance(out[k], str):
            out[k] = str(out[k])
    return out


def read_source(cfg: SourceCfg) -> tuple[list[dict], list[dict], Path]:
    """Returns (rows, bad_rows, audio_root). bad_rows carry {"key": str, "reason": code, "detail": str}."""
    p = Path(cfg.path)
    if not p.exists():
        raise SourceError(f"source {cfg.id}: path does not exist")
    base = p if p.is_dir() else p.parent
    root = Path(cfg.audio_root) if cfg.audio_root else base
    rows: list[dict] = []
    bad: list[dict] = []
    if cfg.format == "jsonl":
        for n, raw in enumerate(p.read_bytes().split(b"\n")):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("not an object")
            except (UnicodeDecodeError, ValueError) as e:
                import hashlib
                bad.append({"key": "bad-" + hashlib.sha256(raw).hexdigest()[:20], "reason": "unexpected_control_chars",
                            "detail": f"unparseable_manifest_line:{type(e).__name__}"})
                continue
            rows.append(_normalise_row(obj, cfg))
    elif cfg.format in ("csv", "tsv"):
        try:
            text = p.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError:
            raise SourceError(f"source {cfg.id}: manifest is not valid UTF-8") from None
        rd = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if cfg.format == "tsv" else ",")
        rows = [_normalise_row(r, cfg) for r in rd]
    elif cfg.format == "hf_folder":
        meta = next((p / n for n in ("metadata.jsonl", "metadata.csv") if (p / n).exists()), None)
        if meta is None:
            raise SourceError(f"source {cfg.id}: hf_folder needs metadata.jsonl or metadata.csv")
        if meta.suffix == ".jsonl":
            objs = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            objs = list(csv.DictReader(io.StringIO(meta.read_text(encoding="utf-8-sig"), newline="")))
        for o in objs:
            r = _normalise_row(o, cfg)
            if r["id"] is None:
                r["id"] = r["audio"]
            rows.append(r)
        root = Path(cfg.audio_root) if cfg.audio_root else p
    elif cfg.format == "kaldi":
        wav = _kaldi_pairs(p / "wav.scp")
        text = _kaldi_pairs(p / "text")
        spk = _kaldi_pairs(p / "utt2spk") if (p / "utt2spk").exists() else {}
        if (p / "segments").exists():
            raise SourceError(f"source {cfg.id}: Kaldi `segments` files are long-form input (not supported here)")
        for uid in sorted(set(wav) | set(text)):
            ap = wav.get(uid)
            if ap is None or "|" in ap:
                bad.append({"key": uid, "reason": "audio_missing" if ap is None else "audio_decode_failure",
                            "detail": "no_wav_scp_entry" if ap is None else "kaldi_pipe_command_unsupported"})
                continue
            rows.append({"id": uid, "audio": ap, "text": text.get(uid), "lang": None, "mode": None, "itn": None,
                         "romanized": None, "speaker": spk.get(uid), "document": None, "duration": None})
        root = Path(cfg.audio_root) if cfg.audio_root else p
    return rows, bad, root


def _kaldi_pairs(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        k, _, v = line.strip().partition(" ")
        out[k] = v.strip()
    return out
