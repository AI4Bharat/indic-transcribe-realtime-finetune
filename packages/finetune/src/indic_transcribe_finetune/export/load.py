"""Load an exported ``safetensors`` or ``adapter`` package for inference (NeMo + torch required).

Neither package is a standalone model: both are weights for the architecture and tokenizer of the released
base ``.nemo``. Loading is therefore "restore the base, rebuild the adapters from the spec the package carries,
load the package's tensors"::

    from indic_transcribe_finetune.export.load import load_package
    model = load_package("indic_transcribe_core.nemo", "export_dir")      # kind is read from the package
    model.transcribe(...)

``safetensors``: every tensor of the model is in the package and is loaded strictly. ``adapter``: only the adapter
tensors are loaded and every other parameter stays the base's, so the package reproduces the fine-tuned model only
if nothing but the adapters was trained (regime ``adapter_linear``). The base must be the one the package names
(sha256 in ``config.json`` / ``base_model.json``); anything else is refused.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..errors import ItfError
from .packages import ADAPTER_SECTION, ADAPTER_SPEC_KEYS, has_adapter_tensors


class PackageLoadError(ItfError):
    pass


def package_kind(package_dir: str | Path) -> str:
    d = Path(package_dir)
    if (d / "adapter_config.json").is_file():
        return "adapter"
    if (d / "config.json").is_file() and (d / "model.safetensors.index.json").is_file():
        return "safetensors"
    raise PackageLoadError(f"{d} is neither a safetensors package (config.json + model.safetensors.index.json) "
                           "nor an adapter package (adapter_config.json)")


def read_package(package_dir: str | Path, kind: str | None = None) -> dict:
    """Metadata needed to load a package, without torch or NeMo: {kind, base_nemo_sha256, adapter_spec, files}.

    Raises :class:`PackageLoadError` when the package cannot be reloaded on its own (adapter tensors without a
    complete adapter spec, missing shard, unknown layout)."""
    from . import safetensors_io as sio
    d = Path(package_dir)
    kind = kind or package_kind(d)
    if kind == "safetensors":
        cfg = json.loads((d / "config.json").read_text())
        index = json.loads((d / "model.safetensors.index.json").read_text())
        files = sorted(set(index["weight_map"].values()))
        spec, sha, names = cfg.get(ADAPTER_SECTION), cfg.get("base_nemo_sha256"), list(index["weight_map"])
    elif kind == "adapter":
        cfg = json.loads((d / "adapter_config.json").read_text())
        files = ["adapter_model.safetensors"]
        spec = {k: cfg[k] for k in ADAPTER_SPEC_KEYS if k in cfg}
        sha = json.loads((d / "base_model.json").read_text()).get("nemo_sha256")
        names = None
    else:
        raise PackageLoadError(f"unknown package kind {kind!r}; expected safetensors|adapter")
    missing = [f for f in files if not (d / f).is_file()]
    if missing:
        raise PackageLoadError(f"{d}: weight file(s) missing: {missing}")
    if names is None:
        names = [k for k in sio.read_header(d / files[0]) if k != "__metadata__"]
    if kind == "adapter" or has_adapter_tensors(names):
        lacking = [k for k in ADAPTER_SPEC_KEYS if k not in (spec or {})]
        if lacking:
            raise PackageLoadError(f"{d}: the weights contain adapter tensors but the adapter spec is incomplete "
                                   f"(missing {lacking}); re-export with `itf export --run-dir`")
    else:
        spec = None
    return {"kind": kind, "base_nemo_sha256": sha, "adapter_spec": spec or None, "files": files, "tensor_names": names}


def load_package(base_nemo: str | Path, package_dir: str | Path, kind: str | None = None, map_location: str | None = None,
                 verify_base: bool = True):
    """Base ``.nemo`` + package -> ``EncDecMultiTaskModel`` in eval mode. See the module docstring."""
    from ..models.loader import sha256_file

    d = Path(package_dir)
    meta = read_package(d, kind)
    if verify_base:       # checked before NeMo is imported: a wrong or unnamed base fails fast
        if not meta["base_nemo_sha256"]:
            raise PackageLoadError(f"{d} does not name the sha256 of its base model, so the base cannot be checked; "
                                   "pass verify_base=False only if you know which .nemo it was exported from")
        if sha256_file(base_nemo) != meta["base_nemo_sha256"]:
            raise PackageLoadError(f"{base_nemo} is not the base model of this package "
                                   f"(expected sha256 {meta['base_nemo_sha256']})")
    from ..compat import plugin
    plugin.apply()
    import torch
    from nemo.collections.asr.models import EncDecMultiTaskModel
    from safetensors.torch import load_file

    from ..models import itf_adapters

    device = map_location or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EncDecMultiTaskModel.restore_from(str(base_nemo), map_location="cpu")
    if meta["adapter_spec"]:
        from omegaconf import OmegaConf
        itf_adapters.add_adapters(model, OmegaConf.create(meta["adapter_spec"]))    # also records the spec in model.cfg
    state = {}
    for f in meta["files"]:
        state.update(load_file(str(d / f)))
    apply_package_state(model, state, meta["kind"])
    return model.to(device).eval()


def apply_package_state(model, state: dict, kind: str) -> None:
    """Load ``state`` into ``model`` and refuse anything but an exact fit (strict for ``safetensors``; for ``adapter``
    exactly the model's adapter tensors, nothing else and none missing)."""
    if kind == "safetensors":
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            raise PackageLoadError(f"package weights do not fit the base architecture: {str(e)[:600]}") from e
        return
    own = {k for k in model.state_dict() if has_adapter_tensors([k])}
    extra, lacking = sorted(set(state) - own), sorted(own - set(state))
    if extra or lacking:
        raise PackageLoadError(f"adapter tensors do not fit the adapters built from the package's spec: "
                               f"{len(extra)} unexpected (e.g. {extra[:2]}), {len(lacking)} missing (e.g. {lacking[:2]})")
    model.load_state_dict(state, strict=False)
