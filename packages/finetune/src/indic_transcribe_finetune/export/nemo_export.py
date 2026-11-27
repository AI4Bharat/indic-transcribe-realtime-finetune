"""Canonical ``.nemo`` export: the BASE archive with its weights member replaced.

The architecture, tokenizers and prompt-format metadata are copied byte-for-byte from the base ``.nemo``
(so the contract hashes cannot drift); only ``model_weights.ckpt`` changes. The tar is written
deterministically (sorted members, zero mtime/uid) so identical inputs give identical bytes.
Producing ``weights_bytes`` from a Lightning checkpoint needs torch (lazy); the repack itself does not.
"""
from __future__ import annotations

import io
import tarfile
import uuid
from pathlib import Path

from ..errors import ModelValidationError
from ..models.loader import _norm, _safe_members

WEIGHTS = "model_weights.ckpt"


def load_checkpoint_state(path: str | Path, with_meta: bool = False):
    """``state_dict`` of a Lightning .ckpt / averaged state / bare state file, loaded with ``weights_only=True``.

    NeMo Lightning checkpoints also carry ``hyper_parameters`` holding OmegaConf containers; only those omegaconf
    classes (data containers, no callables) are allow-listed so the safe unpickler can skip past them.
    ``with_meta``: return ``(state_dict, {"global_step": int, "epoch": int})`` (keys present in Lightning checkpoints).
    """
    import collections
    import typing

    import torch
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import (AnyNode, BooleanNode, BytesNode, EnumNode, FloatNode, IntegerNode, PathNode,
                                 StringNode)
    allow = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, BooleanNode, BytesNode, EnumNode,
             FloatNode, IntegerNode, PathNode, StringNode, typing.Any, collections.defaultdict, collections.OrderedDict,
             dict, list, set, tuple, int, float, str, bool]
    with torch.serialization.safe_globals(allow):
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if with_meta:
        return obj.get("state_dict", obj), {k: obj[k] for k in ("global_step", "epoch") if isinstance(obj.get(k), int)}
    return obj.get("state_dict", obj)


def checkpoint_to_weights_bytes(ckpt_path: str | Path, key_prefix: str = "") -> bytes:
    """state_dict of a Lightning .ckpt (or averaged state) serialised the way NeMo stores weights. Needs torch."""
    import torch
    sd = load_checkpoint_state(ckpt_path)
    sd = {k[len(key_prefix):] if key_prefix and k.startswith(key_prefix) else k: v for k, v in sd.items()}
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


def repack_nemo(base_nemo: str | Path, out_nemo: str | Path, weights_bytes: bytes, config_extra: dict | None = None) -> Path:
    """``config_extra``: top-level keys added to model_config.yaml (adapter runs: ``itf_adapters``); None = byte-identical."""
    base_nemo, out_nemo = Path(base_nemo), Path(out_nemo)
    with tarfile.open(base_nemo, "r:*") as tf:
        members = _safe_members(tf)
        w = [m for m in members if _norm(m.name) == WEIGHTS]
        if len(w) != 1:
            raise ModelValidationError(f"base .nemo must contain exactly one {WEIGHTS}; found {len(w)}")
        payload = []
        for m in sorted(members, key=lambda m: m.name):
            if not m.isfile():
                continue
            data = weights_bytes if m is w[0] else tf.extractfile(m).read()
            if config_extra and _norm(m.name) == "model_config.yaml":
                import yaml
                cfg = yaml.safe_load(data)
                cfg.update(config_extra)
                data = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True).encode()
            payload.append((m.name, data))
    out_nemo.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_nemo.with_name(f"{out_nemo.name}.{uuid.uuid4().hex}.tmp")     # unique: never shared with another writer
    try:
        with tarfile.open(tmp, "w") as tf:
            for name, data in payload:
                ti = tarfile.TarInfo(name)
                ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
                tf.addfile(ti, io.BytesIO(data))
        tmp.replace(out_nemo)
    finally:
        tmp.unlink(missing_ok=True)
    return out_nemo


def extract_member(nemo: str | Path, normalized_name: str) -> bytes:
    with tarfile.open(nemo, "r:*") as tf:
        for m in _safe_members(tf):
            if m.isfile() and _norm(m.name) == normalized_name:
                return tf.extractfile(m).read()
    raise ModelValidationError(f"{normalized_name} not found in {nemo}")


def nemo_state_dict(nemo: str | Path) -> dict:
    """Weights of a .nemo as a torch state dict (``weights_only=True``). Needs torch."""
    import torch
    return torch.load(io.BytesIO(extract_member(nemo, WEIGHTS)), map_location="cpu", weights_only=True)
