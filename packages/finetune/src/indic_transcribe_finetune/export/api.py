"""High-level export orchestration used by ``itf export``."""
from __future__ import annotations

import json
from pathlib import Path

from ..errors import ItfError
from . import nemo_export, packages
from . import provenance as prov
from . import safetensors_io as sio


def export_model(fmt: str, base_nemo: str | Path, weights: str | Path, out_dir: str | Path, *, family: str,
                 revision: str | None = None, license_dir=None, allow_missing_licenses: bool = False,
                 training_args: dict | None = None, metrics: dict | None = None, run: dict | None = None,
                 adapter_cfg: dict | None = None, state: dict | None = None) -> dict:
    """``weights``: a Lightning .ckpt / averaged state file (loaded with torch ``weights_only=True``);
    tests pass ``state`` (RawTensor dict) instead. Returns the provenance record."""
    out = Path(out_dir)
    if family == "realtime" and fmt == "safetensors":
        raise ItfError("safetensors export is not available for the realtime model in v1 (use --format nemo or adapter)")
    if fmt == "nemo":
        from ..models.loader import inspect_nemo
        info = inspect_nemo(base_nemo, family=family)
        out.mkdir(parents=True, exist_ok=True)
        closure = prov.copy_licenses(license_dir, out, allow_missing_licenses, family=family)
        if family == "realtime" and state is None:      # a .nemo whose two names of one tensor disagree would load wrongly
            from ..realtime.rows import alias_problems
            bad = alias_problems(nemo_export.load_checkpoint_state(weights))
            if bad:
                raise ItfError("refusing to export: the full-vocabulary layers are inconsistent in the weights: " + "; ".join(bad))
        wb = nemo_export.checkpoint_to_weights_bytes(weights) if state is None else _state_bytes(state)
        spec = resolve_adapter_spec(_keys(weights, state), adapter_cfg, weights)
        extra = {"itf_adapters": spec} if spec else None
        nemo_export.repack_nemo(base_nemo, out / "model.nemo", wb, config_extra=extra)
        (out / "metrics.json").write_text(json.dumps(metrics or {}, indent=2, sort_keys=True))
        hashes = prov.hash_tree(out)
        (out / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True))
        return prov.write_provenance(out, kind="nemo", base=packages._base_record(info, family, revision), run=run,
                                     closure=closure, hashes=hashes)
    if state is None:
        state = nemo_export.load_checkpoint_state(weights)
    spec = resolve_adapter_spec(state, adapter_cfg, weights)      # None when the state has no adapter tensors
    if fmt == "safetensors":
        return packages.export_safetensors(base_nemo, out, state, family=family, revision=revision,
                                           license_dir=license_dir, allow_missing_licenses=allow_missing_licenses,
                                           training_args=training_args, metrics=metrics, run=run, adapter_cfg=spec)
    if fmt == "adapter":
        rows = None
        if family == "realtime" and (spec or {}).get("gate_languages"):
            from ..realtime.rows import alias_problems, extract_target_rows
            bad = alias_problems(state)
            if bad:
                raise ItfError("refusing to export: the full-vocabulary layers are inconsistent in the weights: " + "; ".join(bad))
            rows = extract_target_rows(state, spec["gate_languages"])
        return packages.export_adapter(base_nemo, out, state, family=family, revision=revision,
                                       adapter_cfg=spec, license_dir=license_dir,
                                       allow_missing_licenses=allow_missing_licenses, run=run, target_rows=rows)
    raise ItfError(f"unknown export format {fmt!r}; expected nemo|safetensors|adapter")


def run_context(run_dir, base_nemo, family: str) -> dict:
    """Provenance context of a training run for ``itf export --run-dir``; refuses a base/family that is not the run's."""
    import yaml
    from .. import run_manifest as rm
    from ..models.loader import inspect_nemo
    d = Path(run_dir)
    if not (d / rm.FILES["state"]).is_file():
        raise ItfError(f"{d} is not a finished itf run dir (no {rm.FILES['state']})")
    st = rm.read(d)
    if st.get("base_model_family") != family:
        raise ItfError(f"run {st.get('run_name')!r} was trained from family {st.get('base_model_family')!r}, not {family!r}")
    inp = d / rm.FILES["inputs"]
    if inp.is_file():
        sha = ((json.loads(inp.read_text()).get("model") or {}).get("sha256"))
        if sha and sha != inspect_nemo(base_nemo, family=family).sha256:
            raise ItfError("--model is not the base .nemo this run was trained from (sha256 differs)")
    cfg = yaml.safe_load((d / rm.FILES["config"]).read_text()) if (d / rm.FILES["config"]).is_file() else {}
    last = rm.find_resume_ckpt(d)
    mf = d / rm.FILES["manifest"]
    return {"weights": str(last) if last else None, "revision": (cfg.get("base_model") or {}).get("revision"),
            "adapter_cfg": _adapter_spec(cfg),
            "run": {"run_name": st.get("run_name"), "run_id": st.get("run_id"), "status": st.get("status"), "regime": st.get("regime"),
                    "preset": st.get("preset"), "flags": st.get("flags"), "data_gate": st.get("data_gate"),
                    "resolved_config_sha256": st.get("resolved_config_sha256"),
                    "run_manifest_sha256": (rm_sha(mf) if mf.is_file() else None)}}


def rm_sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _keys(weights, state):
    return state if state is not None else nemo_export.load_checkpoint_state(weights)


def resolve_adapter_spec(keys, adapter_cfg: dict | None, weights=None) -> dict | None:
    """The injection spec {dim, norm, dropout, locations} every export of an adapter-trained state must carry: without
    it the adapters cannot be rebuilt (``norm`` pre/post changes the forward pass and cannot be read off the tensors).
    From ``adapter_cfg`` (``--run-dir``), else the run config next to ``weights``. None when there are no adapter tensors."""
    if not packages.has_adapter_tensors(keys):
        return None
    spec = adapter_cfg or (run_adapter_spec(weights) if weights is not None else None)
    missing = [k for k in packages.ADAPTER_SPEC_KEYS if k not in (spec or {})]
    if missing:
        raise ItfError("weights contain adapter parameters but the adapter spec is missing or incomplete "
                       f"(missing {missing}; expected <run>/resolved_config.yaml next to checkpoints/, or --run-dir)")
    out = {"dim": int(spec["dim"]), "norm": str(spec["norm"]), "dropout": float(spec["dropout"]),
           "locations": [str(x) for x in spec["locations"]]}
    if spec.get("gate_languages"):      # realtime adapter_lang_gated: the languages whose adapters fire
        out["gate_languages"] = [str(x) for x in spec["gate_languages"]]
    return out


def run_adapter_spec(weights) -> dict | None:
    """Adapter spec of the run that produced ``weights`` (<run>/checkpoints/x.ckpt -> <run>/resolved_config.yaml)."""
    import yaml
    for d in (Path(weights).parent.parent, Path(weights).parent):
        f = d / "resolved_config.yaml"
        if f.is_file():
            return _adapter_spec(yaml.safe_load(f.read_text()) or {})
    return None


def _adapter_spec(cfg: dict) -> dict | None:
    """Adapter injection spec of a resolved run config (None when the run has no adapters)."""
    a = cfg.get("adapter") or {}
    if not a.get("enabled"):
        return None
    spec = {"dim": a["dim"], "norm": a["norm"], "dropout": a["dropout"], "locations": list(a["locations"])}
    if (cfg.get("regime") or {}).get("name") == "adapter_lang_gated":
        spec["gate_languages"] = list((cfg.get("data") or {}).get("languages") or [])
    return spec


def _state_bytes(state: dict) -> bytes:
    """Serialise a RawTensor state as safetensors bytes (used by CPU tests as a stand-in weights member)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        sio.save_state(Path(d) / "w.safetensors", state)
        return (Path(d) / "w.safetensors").read_bytes()
