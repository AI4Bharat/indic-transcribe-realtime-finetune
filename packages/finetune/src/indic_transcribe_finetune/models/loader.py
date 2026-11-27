"""Released-model loader: validate artefact identity and derive the training config.

The .nemo's own ``model_config.yaml`` is the architecture authority; nothing here defines
an architecture. Archive handling is read-only and refuses unsafe members (D-24 / R-14).
No NeMo import is needed for any function in this module.
"""
from __future__ import annotations

import copy
import hashlib
import re
import tarfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf  # noqa: F401

from ..adapters import contracts
from ..errors import ModelValidationError

MAX_CONFIG_BYTES = 8 * 1024 * 1024
#: sections ordinary overrides may NOT change (changing them needs tokenizer extension, v1.1)
IMMUTABLE_SECTIONS = ("encoder", "transf_encoder", "transf_decoder", "head", "prompt_format",
                      "encoder_decoder_proj", "tokenizer")
MUTABLE_SECTIONS = ("train_ds", "validation_ds", "test_ds", "optim", "spec_augment", "decoding")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class ModelInfo:
    path: str
    sha256: str
    target: str
    nemo_version: str | None
    vocab_size: int | None
    prompt_format: str | None
    tokenizer_class: str | None
    tokenizer_langs: list[str]
    tokenizer_hash: str
    prompt_schema_hash: str
    tokenizer_files: dict = field(default_factory=dict)      # contract file name -> sha256
    tokenizer_problems: list = field(default_factory=list)   # mismatches vs the contract lock
    model_config: dict = field(repr=False, default_factory=dict)
    members: dict = field(default_factory=dict)  # name -> size

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("model_config")
        d.pop("members")
        return d


def _safe_members(tf: tarfile.TarFile) -> list[tarfile.TarInfo]:
    out = []
    for m in tf.getmembers():
        n = m.name
        if n.startswith("/") or ".." in Path(n).parts:
            raise ModelValidationError(f"unsafe member path in .nemo archive: {n!r}")
        if m.issym() or m.islnk() or m.isdev():
            raise ModelValidationError(f"link/device member in .nemo archive: {n!r}")
        out.append(m)
    return out


_HASH_PREFIX = re.compile(r"^[0-9a-f]{16,}_")


def _norm(name: str) -> str:
    base = Path(name).name
    return _HASH_PREFIX.sub("", base)


def _find_key(cfg: Any, key: str):
    """First value for ``key`` anywhere in a nested mapping (tolerant to layout drift)."""
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for v in cfg.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(cfg, list):
        for v in cfg:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _tokenizer_files(tf, members, tok_cfg, role_files=None) -> dict:
    """Map contract tokenizer file names to sha256 using tokenizer.langs -> archive members."""
    role_files = contracts.ROLE_FILES if role_files is None else role_files
    by_norm = {}
    for m in members:
        if m.isfile():
            by_norm.setdefault(_norm(m.name), []).append(m)
            by_norm.setdefault(Path(m.name).name, []).append(m)
    out = {}
    for role, fname in role_files.items():
        spec = (tok_cfg.get("langs") or {}).get(role) or {}
        ref = next((str(spec[k]) for k in ("model_path", "dir") if spec.get(k)), None)
        if ref:
            bare = Path(ref.replace("nemo:", "")).name
            # exact (hash-prefixed) member name first: stripped names collide between the two tokenizers
            cands = [m for m in members if m.isfile() and Path(m.name).name == bare] \
                or by_norm.get(_norm(bare)) or []
            if len(cands) >= 1:
                out[fname] = sha256_bytes(tf.extractfile(cands[0]).read())
    return out


def inspect_nemo(path: str | Path, family: str = "flex", compute_sha256: bool = True) -> ModelInfo:
    path = Path(path)
    if not path.is_file():
        raise ModelValidationError(f"model file not found: {path}")
    try:
        tf = tarfile.open(path, "r:*")
    except tarfile.TarError as e:
        raise ModelValidationError(f"{path} is not a .nemo (tar) archive: {e}") from e
    with tf:
        members = _safe_members(tf)
        cfg_m = next((m for m in members if _norm(m.name) == "model_config.yaml"), None)
        if cfg_m is None:
            raise ModelValidationError("model_config.yaml missing from .nemo archive")
        if cfg_m.size > MAX_CONFIG_BYTES:
            raise ModelValidationError(f"model_config.yaml is {cfg_m.size} bytes (> {MAX_CONFIG_BYTES})")
        cfg = OmegaConf.to_container(OmegaConf.create(tf.extractfile(cfg_m).read().decode("utf-8")),
                                     resolve=False)
        tok = cfg.get("tokenizer", {}) or {}
        tok_files = _tokenizer_files(tf, members, tok, contracts.role_files(family))
        sizes = {m.name: m.size for m in members if m.isfile()}
    tok_hash, tok_problems = contracts.tokenizer_identity(family, tok_files)
    langs = sorted((tok.get("langs") or {}).keys())
    tcls = _find_key(tok, "_target_") or _find_key(tok, "type")
    # realtime: the RNNT joint's class count (27 languages x 256; the shared blank is not counted)
    vocab = _find_key(cfg.get("joint" if family in contracts.LOCAL_FAMILIES else "head", {}), "num_classes")
    pf = cfg.get("prompt_format")
    return ModelInfo(
        path=str(path), sha256=sha256_file(path) if compute_sha256 else "",
        target=str(cfg.get("target", "")), nemo_version=cfg.get("nemo_version"),
        vocab_size=int(vocab) if vocab is not None else None, prompt_format=pf,
        tokenizer_class=tcls, tokenizer_langs=langs, tokenizer_hash=tok_hash,
        prompt_schema_hash=contracts.prompt_schema_hash(family),
        tokenizer_files=tok_files, tokenizer_problems=tok_problems,
        model_config=cfg, members=sizes)


def validate_model(info: ModelInfo, base: DictConfig) -> list[str]:
    """Validate a ModelInfo against the ``base_model`` config. Returns warnings; raises on errors."""
    errs, warns = [], []
    pinned = base.get("sha256")
    rev = base.get("revision")
    if rev and not re.fullmatch(r"[0-9a-f]{40}", str(rev)):
        errs.append("base_model.revision must be an immutable 40-hex commit, not a branch/tag")
    if pinned:
        if info.sha256 != pinned:
            errs.append(f"sha256 mismatch: file {info.sha256} != pinned {pinned}")
    elif base.get("allow_unpinned"):
        warns.append("model sha256 not pinned (allow_unpinned): run will be stamped model_unverified")
    else:
        errs.append("base_model.sha256 is not set; pin the release hash or set base_model.allow_unpinned=true")
    if not base.get("revision") and not base.get("allow_unpinned") and base.get("hf_repo"):   # no Hub source: nothing to pin
        errs.append("base_model.revision (immutable HF revision) is not set")
    if info.target.rsplit(".", 1)[-1] != base.expected_arch:
        errs.append(f"model family: target {info.target!r} is not {base.expected_arch}")
    if info.vocab_size != base.vocab_size:
        errs.append(f"vocab size {info.vocab_size} != expected {base.vocab_size}")
    if info.prompt_format != base.prompt_format:
        errs.append(f"prompt_format {info.prompt_format!r} != expected {base.prompt_format!r}")
    if base.get("verify_tokenizer_lock", True) and info.tokenizer_problems:
        errs.append("tokenizer does not match the contract lock: " + "; ".join(info.tokenizer_problems))
    if base.get("tokenizer_hash") and info.tokenizer_hash != base.tokenizer_hash:
        errs.append(f"tokenizer hash {info.tokenizer_hash} != expected {base.tokenizer_hash}")
    want = base.get("tokenizer_langs")
    if want and sorted(want) != info.tokenizer_langs:
        errs.append(f"tokenizer sub-tokenizers {info.tokenizer_langs} != expected {sorted(want)}")
    if base.family not in contracts.FAMILIES:
        errs.append(f"base_model.family must be one of {'|'.join(contracts.FAMILIES)}, got {base.family!r}")
    if base.family == "realtime":
        from ..realtime.identity import config_problems
        errs += [f"realtime model config: {x}" for x in config_problems(info.model_config)]
    if errs:
        raise ModelValidationError("; ".join(errs))
    return warns


def _null_paths(d: Any):
    """Null dataset paths the release stripped/never had (never trust embedded paths)."""
    if isinstance(d, dict):
        for k in list(d):
            if k in ("manifest_filepath", "tarred_audio_filepaths", "shar_path", "input_cfg", "tokenizer_root"):
                d[k] = None
            else:
                _null_paths(d[k])


def derive_train_cfg(model_config: dict, overrides: Any) -> dict:
    """Training model-config = the .nemo's own config + mutable sections (``overrides``, built by config.resolve.compute_model_overrides).

    Architecture sections (IMMUTABLE_SECTIONS) are never taken from user config; an attempt to
    override any of them is an error (needs ``itf extend-tokenizer``, v1.1).
    """
    out = copy.deepcopy(model_config)
    user = overrides or {}
    bad = [k for k in user if k in IMMUTABLE_SECTIONS]
    if bad:
        raise ModelValidationError(
            f"model_overrides may not change {bad}: architecture comes from the .nemo "
            "(tokenizer/vocabulary changes need `itf extend-tokenizer`, planned for v1.1)")
    unknown = [k for k in user if k not in MUTABLE_SECTIONS]
    if unknown:
        raise ModelValidationError(f"unknown model_overrides sections {unknown}; mutable: {list(MUTABLE_SECTIONS)}")
    immutable_before = {k: copy.deepcopy(out.get(k)) for k in IMMUTABLE_SECTIONS}
    for k in ("train_ds", "validation_ds", "test_ds"):   # never trust paths embedded in the release
        if isinstance(out.get(k), dict):
            _null_paths(out[k])
    for k in MUTABLE_SECTIONS:
        if k in user:
            base = out.get(k) or {}
            out[k] = OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(base), user[k]), resolve=True)
    out["optim"] = out.get("optim") or {}
    assert all(out.get(k) == v for k, v in immutable_before.items()), "immutable section changed"
    return out
