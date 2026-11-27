"""The single seam to ``indic_transcribe_contracts`` (shared language/mode/schema contracts).

Everything else in this package reads languages, modes, tokenizer/prompt hashes and the
attestation / run-manifest schemas through this module only. When the contracts wheel is
installed it is used directly (``SOURCE == "contracts"``). Without it a small local fallback
mirrors the v1 decisions so unit tests and ``itf resolve`` still run; the fallback cannot
verify a tokenizer lock and never produces contract-valid hashes (``SOURCE == "fallback"``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

try:
    import indic_transcribe_contracts as _c
except Exception:  # noqa: BLE001
    _c = None

SOURCE = "contracts" if _c is not None else "fallback"
CONTRACT_VERSION = getattr(_c, "CONTRACT_VERSION", "itcontracts/1.0")
CONTRACTS_DEPENDENCY = getattr(_c, "CONTRACTS_DEPENDENCY", "indic-transcribe-contracts==1.0.4")
FAMILIES = ("core", "flex", "realtime")
#: families whose identity (languages, tokenizer lock, hashes) is served by ``realtime/registry.py``, which itself
#: reads the contracts package (1.0.4 or newer)
LOCAL_FAMILIES = ("realtime",)

SPL_FILE = "tokenizer_spl_tokens.model"
MULTI_FILE = "tokenizer_multilingual.model"
#: tokenizer.langs sub-tokenizer name in the .nemo config -> contract file name
ROLE_FILES = {"spl_tokens": SPL_FILE, "multilingual": MULTI_FILE}

_FB_FLEX_LANGS = ("as", "bgc", "bhb", "bho", "bn", "brx", "doi", "en", "gu", "hi", "hne", "kn", "kok", "ks",
                  "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur")
_FB_MODES = {"native": (False, False), "itn": (True, False), "romanized": (False, True)}
_FB_MODEL_MODES = {"core": ("native",), "flex": ("native", "itn", "romanized")}


def role_files(family: str) -> dict[str, str]:
    """tokenizer.langs sub-tokenizer name in the .nemo config -> contract file name, per family."""
    if family in LOCAL_FAMILIES:
        from ..realtime import registry
        return dict(registry.ROLE_FILES)
    return dict(ROLE_FILES)


def languages(family: str = "flex") -> tuple[str, ...]:
    if family in LOCAL_FAMILIES:
        from ..realtime import registry
        return registry.LANGUAGES
    if _c is not None:
        return tuple(_c.languages_for(family))
    return _FB_FLEX_LANGS


def language_code_hint(code: str) -> str | None:
    """The model's code for a language given by another common code (ISO 639-3 ``kan`` -> ``kn``), else None."""
    c = str(code).strip().lower().replace("_", "-").split("-")[0]
    if c in languages("flex"):
        return c
    if _c is not None:
        for lang in _c.LANGUAGES.values():
            if c == lang.iso639_3:
                return lang.code
    return {"ori": "or", "npi": "ne"}.get(c)       # ISO 639-2 / individual-language codes not in the registry


def model_modes(family: str) -> tuple[str, ...]:
    if family in LOCAL_FAMILIES:
        return ("native",)
    return tuple(_c.modes_for(family)) if _c is not None else _FB_MODEL_MODES[family]


def modes() -> dict[str, tuple[bool, bool]]:
    if _c is not None:
        return {k: (m.itn, m.romanized) for k, m in _c.MODES.items()}
    return dict(_FB_MODES)


def mode_prompt_tuple(mode: str) -> tuple[bool, bool]:
    table = modes()
    if mode not in table:
        raise ValueError(f"unknown output mode {mode!r}; expected one of {sorted(table)}")
    return table[mode]


def mode_name_from_flags(itn: bool, romanized: bool) -> str:
    """Mode name for an (itn, romanized) tuple; (True, True) is invalid (D-10)."""
    if itn and romanized:
        raise ValueError("itn=true and romanized=true is not a valid mode tuple")
    return "itn" if itn else "romanized" if romanized else "native"


def prompt_schema_hash(family: str) -> str:
    if family in LOCAL_FAMILIES:
        from ..realtime import registry
        return registry.prompt_schema_hash()
    if _c is not None:
        return _c.prompt_schema_hash(family)
    payload = {"model": family, "modes": {m: list(_FB_MODES[m]) for m in _FB_MODEL_MODES[family]}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# The released-.nemo tokenizer table lives in the contracts package (>= 1.0.3): `tokenizer_lock.NEMO_TOKENIZER_SHA256`.
if _c is not None:
    from indic_transcribe_contracts.tokenizer_lock import NEMO_TOKENIZER_SHA256
else:  # pragma: no cover - fallback mode cannot verify a lock anyway
    NEMO_TOKENIZER_SHA256 = {}


def tokenizer_identity(family: str, file_sha256: Mapping[str, str]) -> tuple[str, list[str]]:
    """(observed tokenizer hash, problems) for ``{SPL_FILE|MULTI_FILE: sha256}`` observed in a .nemo.

    Files equal to the contract (HF) lock, or to the released-.nemo table, count as matching; either way the
    reported hash is then the contract's canonical ``tokenizer_hash(family)``.
    """
    if family in LOCAL_FAMILIES:
        from ..realtime import registry
        return registry.tokenizer_identity(file_sha256)
    problems = []
    if _c is not None:
        from indic_transcribe_contracts import tokenizer_lock as tl
        lock = tl.TOKENIZER_LOCK[family]
        names = tl.REQUIRED_FILES
        nemo = NEMO_TOKENIZER_SHA256.get(family, {})
        for n in names:
            if n not in file_sha256:
                problems.append(f"tokenizer file {n} not found in the archive")
            elif file_sha256[n] not in (lock[n], nemo.get(n)):
                problems.append(f"{n}: sha256 {file_sha256[n]} != locked {lock[n]}")
        if not problems:
            return _c.tokenizer_hash(family), []
    else:
        names = (SPL_FILE, MULTI_FILE)
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode() + b"\0" + file_sha256.get(n, "").encode() + b"\0")
    return h.hexdigest(), problems


def locked_tokenizer_hash(family: str) -> str | None:
    if family in LOCAL_FAMILIES:
        from ..realtime import registry
        return registry.locked_tokenizer_hash()
    return _c.tokenizer_hash(family) if _c is not None else None


def validate_attestation(att: Mapping[str, Any]) -> list[str]:
    if _c is not None:
        return list(_c.validate_attestation(dict(att)))
    req = ("schema_version", "status", "model_family", "dataset_hash", "split_manifest_hashes", "tokenizer_hash",
           "model_prompt_schema_hash", "created_at", "minimum_finetune_version", "contract_version")
    return [f"missing field {k!r}" for k in req if k not in att]


def validate_run_manifest(doc: Mapping[str, Any]) -> list[str]:
    if _c is not None:
        return list(_c.validate_run_manifest(dict(doc)))
    return ["indic-transcribe-contracts is not installed: the run manifest cannot be validated "
            "(never contract-valid in fallback mode)"]


def contracts_sha256() -> str | None:
    """sha256 identifying the installed contracts package: hash of its committed lock file."""
    if _c is None:
        return None
    try:
        from indic_transcribe_contracts import lockgen
        return hashlib.sha256(Path(lockgen.lock_path()).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        return None
