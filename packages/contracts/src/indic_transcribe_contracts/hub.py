"""Fetch the released models from the Hugging Face Hub and read their embedded tokenizer (added in 1.0.3).

The released repositories ``bodhan-ai/indic-transcribe-core`` and ``bodhan-ai/indic-transcribe-flex`` are public but
gated: the user must accept the licence on the Hub and be logged in (``huggingface-cli login`` or ``HF_TOKEN``).
``fetch_model`` downloads the family's ``.nemo`` at a pinned commit and verifies its sha256.
``extract_tokenizer`` pulls the SentencePiece files out of a ``.nemo`` so data recipes can say
``tokenizer: core`` / ``flex`` / ``realtime`` instead of pointing at a directory. ``huggingface_hub`` is imported lazily.

Realtime (added in 1.0.4): ``bodhan-ai/indic-transcribe-realtime``, file ``nemo/indic_transcribe_rt.nemo``. The pin below
was read from the Hub on 2026-11-26, when the repository was still private: until it is opened, fetching needs an
account with access (any other account gets the ``not_found`` / ``login`` error), or pass a local ``.nemo`` path.
The 27 per-language models are extracted to ``<dest>/<lang>/tokenizer.model``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
from pathlib import Path
from typing import Any, Callable

from .languages import REALTIME_LANGUAGES
from .tokenizer_lock import (MULTI_FILE, NEMO_TOKENIZER_SHA256, SPL_FILE, TOKENIZER_LOCK, marker_file,
                             verify_tokenizer_dir)

FAMILIES = ("core", "flex", "realtime")
HF_ORG = "bodhan-ai"

#: Pinned release artefacts (immutable commit + sha256 of the .nemo, as reported by the Hub).
MODEL_PINS: dict[str, dict[str, Any]] = {
    "core": {"repo": f"{HF_ORG}/indic-transcribe-core", "filename": "nemo/indic_transcribe_core.nemo",
             "revision": "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537",
             "sha256": "461c0a74325e14009ebb6fd866dabc7e4c58cb472c397b932693bb5cf852150d", "size": 4891883520},
    "flex": {"repo": f"{HF_ORG}/indic-transcribe-flex", "filename": "nemo/indic_transcribe_flex.nemo",
             "revision": "ecba9bac9013c0340fe814b336897ee51ed80be9",
             "sha256": "ca2711c55925c59cbb711a48edb88dec14aa77de925213efbe70619a34944f46", "size": 4891883520},
    "realtime": {"repo": f"{HF_ORG}/indic-transcribe-realtime", "filename": "nemo/indic_transcribe_rt.nemo",
                 "revision": "5025babf34a5ce2aa1cdc8d08ad4f84ba50c5700",
                 "sha256": "7a710f0376094b2ad7b044964596e6b183820ee23aa0a066884b18f5e82c70d9", "size": 2556590080},
}


class ModelFetchError(Exception):
    """An actionable model-download / model-identity problem. ``kind`` is one of: login, licence, not_found,
    network, checksum, dependency, spec, tokenizer."""

    def __init__(self, message: str, kind: str = "other"):
        super().__init__(message)
        self.kind = kind


def default_cache_dir() -> Path:
    return Path(os.environ.get("INDIC_TRANSCRIBE_CACHE", Path.home() / ".cache" / "indic-transcribe"))


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def parse_model_spec(spec: str) -> str | None:
    """``core`` | ``flex`` | ``realtime`` | ``hf:bodhan-ai/indic-transcribe-<family>`` -> family; anything else (a
    path) -> None."""
    s = str(spec).strip()
    if s in FAMILIES:
        return s
    if s.startswith("hf:"):
        repo = s[3:].strip()
        for fam, pin in MODEL_PINS.items():
            if repo == pin["repo"]:
                return fam
        raise ModelFetchError(f"unsupported Hub model {repo!r}: only {', '.join('hf:' + p['repo'] for p in MODEL_PINS.values())} "
                              "are supported (or pass a local .nemo path)", "spec")
    return None


def _default_downloader(**kw):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ModelFetchError("huggingface_hub is not installed: pip install huggingface_hub", "dependency") from e
    return hf_hub_download(**kw)


def _default_token() -> str | None:
    try:
        from huggingface_hub import get_token
    except ImportError:  # pragma: no cover
        return os.environ.get("HF_TOKEN")
    return get_token()


def _translate(e: Exception, repo: str, has_token: bool) -> ModelFetchError:
    name, text = type(e).__name__, str(e)
    low = text.lower()
    status = getattr(getattr(e, "response", None), "status_code", None)
    gated = name == "GatedRepoError" or "gated" in low or ("accept" in low and "licen" in low)
    if gated and not has_token:      # the Hub answers a gated repo with 401/gated when no token is sent: log in first
        status = 401
    if gated and has_token:
        return ModelFetchError(
            f"Access to {repo} is gated and your account has not accepted the licence. Open https://huggingface.co/{repo}, "
            "read and accept the licence while logged in as the same account you use here, then retry.", "licence")
    if name == "LocalTokenNotFoundError" or status == 401 or "401" in low or "invalid username or password" in low:
        return ModelFetchError(
            f"Not logged in to Hugging Face (or the token was rejected) while fetching {repo}. Run `huggingface-cli login` "
            "(or `hf auth login`), or export HF_TOKEN=<token>, then retry. The model is gated: accept its licence at "
            f"https://huggingface.co/{repo} first.", "login")
    if name in ("RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError") or status == 404:
        hint = ("" if has_token else " You are not logged in: gated repositories look like 404 without a token "
                "(run `huggingface-cli login`).")
        return ModelFetchError(f"{repo}: not found on the Hub ({name}: check --revision and the filename).{hint}", "not_found")
    if status == 403 or "403" in low:
        return ModelFetchError(f"Access to {repo} was refused (403). Accept the licence at https://huggingface.co/{repo} and "
                               "make sure your token can read gated repositories.", "licence")
    if any(k in name for k in ("Connection", "Timeout", "Offline", "Network")) or (isinstance(e, OSError) and not status):
        return ModelFetchError(f"Could not reach the Hugging Face Hub while fetching {repo} ({name}: {text[:200]}). "
                               "Check your network, or pass a local .nemo path with --model.", "network")
    return ModelFetchError(f"Downloading {repo} failed: {name}: {text[:300]}", "network")


def fetch_model(family: str, revision: str | None = None, cache_dir: str | os.PathLike | None = None, *,
                downloader: Callable[..., str] | None = None, token_getter: Callable[[], str | None] | None = None,
                verify: bool = True) -> Path:
    """Download the family's ``.nemo`` and return its local path (sha256 verified against the pin).

    ``revision`` defaults to the pinned commit. Any other revision has no pinned hash, so the check is skipped for it.
    """
    if family not in MODEL_PINS:
        raise ModelFetchError(f"unknown family {family!r}; expected one of {', '.join(MODEL_PINS)}", "spec")
    pin = MODEL_PINS[family]
    rev = revision or pin["revision"]
    token = (token_getter or _default_token)()
    kw = dict(repo_id=pin["repo"], filename=pin["filename"], revision=rev)
    if cache_dir:
        kw["cache_dir"] = str(cache_dir)
    try:
        path = Path((downloader or _default_downloader)(**kw))
    except ModelFetchError:
        raise
    except Exception as e:  # noqa: BLE001
        raise _translate(e, pin["repo"], bool(token)) from e
    if not path.is_file():
        raise ModelFetchError(f"download of {pin['repo']} returned no file at {path}", "network")
    if verify and rev == pin["revision"]:
        marker = default_cache_dir() / "verified" / f"{family}-{pin['sha256'][:16]}.json"
        st = path.stat()
        stamp = {"path": str(path.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}
        ok = False
        try:
            ok = json.loads(marker.read_text()) == stamp
        except (OSError, ValueError):
            pass
        if not ok:
            got = sha256_file(path)
            if got != pin["sha256"]:
                raise ModelFetchError(f"sha256 mismatch for {path}: {got} != pinned {pin['sha256']}. The download is corrupt or "
                                      "not the released file; delete it and retry.", "checksum")
            try:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps(stamp))
            except OSError:
                pass
    return path


def resolve_model(spec: str | os.PathLike | None, *, revision: str | None = None, cache_dir=None, **fetch_kw) -> str | None:
    """A ``--model`` value to a local path: ``core``/``flex``/``realtime``/``hf:bodhan-ai/...`` are fetched; a path
    passes through."""
    if spec is None:
        return None
    fam = parse_model_spec(str(spec))
    if fam is None:
        return str(spec)
    return str(fetch_model(fam, revision=revision, cache_dir=cache_dir, **fetch_kw))


# ---------------------------------------------------------------------------- tokenizer from the .nemo
_HASH_PREFIX = re.compile(r"^[0-9a-f]{16,}_")


def _members_by_name(tf: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    out = {}
    for m in tf.getmembers():
        if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk() or m.isdev():
            raise ModelFetchError(f"unsafe member {m.name!r} in .nemo archive", "tokenizer")
        if m.isfile():
            out[Path(m.name).name] = m
    return out


def _tokenizer_members(langs: dict, family: str) -> list[tuple[str, str, str]]:
    """(key in ``tokenizer.langs``, output path relative to the tokenizer directory, description) per file to extract."""
    if family == "realtime":
        from .realtime import TOKENIZER_FILE
        extra = sorted(set(langs) - set(REALTIME_LANGUAGES))
        if extra:
            raise ModelFetchError(f"the .nemo has tokenizer language(s) {extra} that the realtime release does not", "tokenizer")
        if list(langs) != list(REALTIME_LANGUAGES) and set(langs) == set(REALTIME_LANGUAGES):
            # the order IS the vocabulary layout (global id = language index * 256 + local id)
            raise ModelFetchError("tokenizer.langs of the .nemo is not in the released order: "
                                  f"{list(langs)} != {list(REALTIME_LANGUAGES)}", "tokenizer")
        return [(lang, f"{lang}/{TOKENIZER_FILE}", f"language {lang!r}") for lang in REALTIME_LANGUAGES]
    return [("spl_tokens", SPL_FILE, "'spl_tokens'"), ("multilingual", MULTI_FILE, "'multilingual'")]


def _check_realtime_config(cfg: dict) -> None:
    """The archive's config must state the prompt indices and the language field, and agree with the contract on both.
    Entries of ``prompt_dictionary`` for languages outside the contract (the released one has many) are not checked."""
    from . import realtime as rt
    tds = cfg.get("train_ds") or {}
    pd = tds.get("prompt_dictionary")
    if not isinstance(pd, dict):
        raise ModelFetchError("the .nemo config has no train_ds.prompt_dictionary: the language prompt indices cannot be "
                              "checked against the contract", "tokenizer")
    bad = {k: (pd.get(k), v) for k, v in rt.PROMPT_INDEX.items() if pd.get(k) != v}
    if bad:
        raise ModelFetchError(f"prompt indices of the .nemo differ from the contract (language: (archive, contract)): {bad}",
                              "tokenizer")
    if "lang_field" not in tds:
        raise ModelFetchError("the .nemo config has no train_ds.lang_field: the manifest field that selects the language "
                              f"cannot be checked (the contract says {rt.LANG_FIELD!r})", "tokenizer")
    if tds["lang_field"] != rt.LANG_FIELD:
        raise ModelFetchError(f"lang_field of the .nemo is {tds['lang_field']!r}, the contract says {rt.LANG_FIELD!r}", "tokenizer")


def extract_tokenizer(nemo_path: str | os.PathLike, family: str, dest: str | os.PathLike | None = None) -> Path:
    """Extract the released SentencePiece files from a ``.nemo`` into ``dest`` and verify them against the lock
    (core/flex: the two files, HF lock or embedded-in-.nemo table; realtime: 27 files, ``<lang>/tokenizer.model``).
    Returns ``dest``."""
    import yaml

    if family not in FAMILIES:
        raise ModelFetchError(f"unknown family {family!r}; expected one of {', '.join(FAMILIES)}", "spec")
    nemo_path = Path(nemo_path)
    if dest is None:
        dest = default_cache_dir() / "tokenizers" / family / sha256_file(nemo_path)[:16]
    dest = Path(dest)
    try:
        tf = tarfile.open(nemo_path, "r:*")
    except (tarfile.TarError, OSError) as e:
        raise ModelFetchError(f"{nemo_path} is not a readable .nemo (tar) archive: {e}", "tokenizer") from e
    with tf:
        by_name = _members_by_name(tf)
        cfg_m = next((m for n, m in by_name.items() if _HASH_PREFIX.sub("", n) == "model_config.yaml"), None)
        if cfg_m is None:
            raise ModelFetchError("model_config.yaml is missing from the .nemo archive", "tokenizer")
        cfg = yaml.safe_load(tf.extractfile(cfg_m).read().decode("utf-8")) or {}
        langs = (cfg.get("tokenizer") or {}).get("langs") or {}
        dest.mkdir(parents=True, exist_ok=True)
        if family == "realtime":
            _check_realtime_config(cfg)
            (dest / "model_config.yaml").write_bytes(tf.extractfile(cfg_m).read())
        for role, fname, what in _tokenizer_members(langs, family):
            spec = langs.get(role) or {}
            ref = next((str(spec[k]) for k in ("model_path", "dir") if spec.get(k)), None)
            bare = Path(ref.replace("nemo:", "")).name if ref else None
            m = by_name.get(bare) if bare else None
            if m is None:
                raise ModelFetchError(f"tokenizer {what} ({bare}) not found in the .nemo archive", "tokenizer")
            (dest / fname).parent.mkdir(parents=True, exist_ok=True)
            (dest / fname).write_bytes(tf.extractfile(m).read())
    problems = verify_tokenizer_dir(dest, family)
    if problems:
        raise ModelFetchError(f"tokenizer inside {nemo_path.name} does not match the {family} lock: " + "; ".join(problems[:5]),
                              "tokenizer")
    return dest


def local_tokenizer_hint(family: str) -> str:
    """What to do when the model repository cannot be reached: use tokenizer files you already have."""
    return (f"Without Hub access you can still build data: if you have the {family} .nemo locally, run "
            f"`python -c \"from indic_transcribe_contracts.hub import extract_tokenizer; "
            f"extract_tokenizer('/path/to/model.nemo', '{family}', '/path/to/tokenizers/{family}')\"` and then either set "
            f"`models.tokenizer.path: /path/to/tokenizers/{family}` in the recipe or export "
            f"INDIC_TRANSCRIBE_TOKENIZER_DIR=/path/to/tokenizers (the directory that contains `{family}/`). "
            "The files are checked against the locked SHA-256 either way.")


def tokenizer_dir_for(family: str, explicit: str | os.PathLike | None = None, *, fetcher: Callable[..., Path] | None = None,
                      cache_dir=None) -> Path:
    """Tokenizer directory for a family: ``explicit`` path; else ``$INDIC_TRANSCRIBE_TOKENIZER_DIR/<family>`` (optional
    override); else the cached extraction from the pinned ``.nemo``; else fetch the ``.nemo`` and extract it."""
    if explicit:
        return Path(explicit)
    if family not in MODEL_PINS:
        raise ModelFetchError(f"unknown family {family!r}; expected one of {', '.join(MODEL_PINS)}", "spec")
    env = os.environ.get("INDIC_TRANSCRIBE_TOKENIZER_DIR")
    if env and (Path(env) / family / marker_file(family)).exists():
        return Path(env) / family
    cached = default_cache_dir() / "tokenizers" / family / MODEL_PINS[family]["sha256"][:16]
    if (cached / marker_file(family)).exists() and not verify_tokenizer_dir(cached, family):
        return cached
    try:
        nemo = (fetcher or fetch_model)(family, cache_dir=cache_dir)
    except ModelFetchError as e:
        if e.kind not in ("login", "licence", "not_found", "network", "dependency"):
            raise
        raise ModelFetchError(f"{e} {local_tokenizer_hint(family)}", e.kind) from e
    return extract_tokenizer(nemo, family, cached if Path(nemo).stat().st_size == MODEL_PINS[family]["size"] else None)


__all__ = ["MODEL_PINS", "ModelFetchError", "fetch_model", "resolve_model", "parse_model_spec", "extract_tokenizer",
           "tokenizer_dir_for", "default_cache_dir", "sha256_file", "FAMILIES", "TOKENIZER_LOCK", "NEMO_TOKENIZER_SHA256"]
