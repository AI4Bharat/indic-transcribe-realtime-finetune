"""CPU-only preflight for a training run: validate, verify model + gate, write run files."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .. import __version__, run_manifest as rm
from ..config.resolve import compute_model_overrides, config_hash, redact, to_plain
from ..config.validate import validate
from ..data.gate import check_gate
from ..errors import ItfError, PreflightError
from ..models.loader import derive_train_cfg, inspect_nemo, validate_model


@dataclass
class RunContext:
    cfg: DictConfig
    run_dir: Path
    model_info: object
    model_cfg: dict
    flags: list = field(default_factory=list)
    gate_state: str = "PASS"
    gate: object = None
    resume_ckpt: Path | None = None
    warnings: list = field(default_factory=list)


def resolve_model_path(cfg: DictConfig, model_path: str | None) -> str:
    p = model_path or cfg.base_model.get("local_path")
    if not p:
        raise PreflightError("no model file: pass --model or set base_model.local_path to the .nemo")
    return str(p)


def _manifest_paths(value) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, str):
        return [Path(x) for x in value.split(",") if x.strip()]
    return [p for v in value for p in _manifest_paths(v)]         # NeMo accepts lists (and lists of lists) of manifests


def check_manifest_audio(cfg: DictConfig, sample: int = 50) -> None:
    """Flat JSONL manifests (as written by `itdb` in ``packed/flat``) name their audio RELATIVE TO THE MANIFEST. A copy of
    the manifest somewhere else points at nothing, and NeMo only says so at the first batch that touches the file
    (for a validation manifest: after the first training interval). Check the first ``sample`` rows up front."""
    import json
    values = [cfg.data.get("manifest_filepath"), cfg.data.get("validation_manifest")]
    for mp in [p for v in values for p in _manifest_paths(OmegaConf.to_container(v) if OmegaConf.is_config(v) else v)]:
        if not mp.is_file():
            continue                                               # not this check's business (NeMo reports it)
        with open(mp, encoding="utf-8") as f:
            for i, line in zip(range(sample), f):
                try:
                    audio = json.loads(line).get("audio_filepath")
                except (ValueError, AttributeError):
                    break                                          # not a JSONL manifest
                if not isinstance(audio, str) or Path(audio).is_absolute() or "://" in audio:
                    continue
                if not (mp.parent / audio).is_file():
                    raise PreflightError(
                        f"{mp}:{i + 1}: audio_filepath {audio!r} is relative and {mp.parent / audio} does not exist. "
                        "Relative audio paths are resolved against the manifest's own directory: use the `itdb` manifests "
                        "where they were written (packed/flat/), or copy / symlink that directory's audio/ next to the "
                        "copied manifest, or rewrite the paths as absolute.")


MODE_SHARE_TOLERANCE = 0.02


def _free_bytes(path) -> int:
    import shutil
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def check_disk_space(cfg: DictConfig, model_path: str, ranks: int = 1, free=_free_bytes) -> list[str]:
    """Disk a run needs, checked before the GPU is touched. Returns warnings; raises when it cannot even start.

    * ``$TMPDIR``: NeMo unpacks the whole ``.nemo`` (about 4.9 GB) there for every rank that restores the model.
    * ``run.output_dir``: each checkpoint is about the size of the ``.nemo`` (measured 3.7 to 4.5 GB for a 4.9 GB
      model; more when most parameters train, because optimizer state is saved too). A run keeps ``train.save_top_k``
      best checkpoints plus ``*-last.ckpt``, and one more is on disk while a save is in progress."""
    import tempfile
    size = Path(model_path).stat().st_size
    gb = 1024 ** 3
    tmp, out = Path(tempfile.gettempdir()), Path(cfg.run.output_dir)
    need_tmp = int(size * 1.05) * max(1, int(ranks))
    keep = max(0, int(cfg.train.save_top_k)) + 1
    need_min, need_full = 2 * size, (keep + 1) * size
    try:
        same = tmp.resolve().stat().st_dev == _existing(out).stat().st_dev
    except OSError:
        same = False
    free_tmp, free_out = free(tmp), free(out)
    extra = []
    if int(cfg.train.save_top_k) < 0:      # Lightning: -1 keeps every checkpoint; the budget below counts only one
        extra = [f"train.save_top_k={cfg.train.save_top_k} keeps every checkpoint (about {size / gb:.1f} GB each, one per "
                 "validation): the free-space check below cannot bound that; set a positive value for a bounded budget"]
    if same:
        if free_out < need_tmp + need_min:
            raise PreflightError(_disk_msg(out, free_out, need_tmp + need_min, "to unpack the model and write the first checkpoints"))
        return extra if free_out >= need_tmp + need_full else extra + [
            f"{free_out / gb:.1f} GB free under {out}; this run can need about {(need_tmp + need_full) / gb:.0f} GB "
            f"(model unpacked {ranks}x in $TMPDIR, {keep} kept checkpoints + 1 being written, each about {size / gb:.1f} GB). "
            "Lower train.save_top_k or free space."]
    if free_tmp < need_tmp:
        raise PreflightError(_disk_msg(tmp, free_tmp, need_tmp, f"to unpack the .nemo ({ranks} rank(s)); point TMPDIR at a larger disk"))
    if free_out < need_min:
        raise PreflightError(_disk_msg(out, free_out, need_min, "for one checkpoint plus the last checkpoint"))
    return extra if free_out >= need_full else extra + [
        f"{free_out / gb:.1f} GB free under {out}; this run keeps up to {keep} checkpoints of about {size / gb:.1f} GB each "
        f"(train.save_top_k={cfg.train.save_top_k} + last) and writes one more while saving: about {need_full / gb:.0f} GB. "
        "Lower train.save_top_k or free space."]


def _existing(p: Path) -> Path:
    p = p.resolve()
    while not p.exists():
        p = p.parent
    return p


def _disk_msg(path, have, need, what) -> str:
    gb = 1024 ** 3
    return f"not enough disk space: {have / gb:.1f} GB free under {path}, about {need / gb:.1f} GB needed {what}"


def measured_mode_share(cfg: DictConfig) -> dict | None:
    """Share of training examples per output mode, read from the training source itself: the rows of flat manifests,
    or the families of an `itdb` pack (tarred / SHAR / input_cfg). None when it cannot be read (missing files, a
    source that is not an itdb pack)."""
    import json

    from ..data import gate
    from ..errors import GateError
    from ..eval.transcribe import row_mode
    try:
        src = gate.training_sources(cfg.data)
    except GateError:
        return None
    counts: dict[str, int] = {}
    for f in src["train"]:
        if not Path(f).is_file():
            return None
        with open(f, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    m = row_mode(json.loads(line))
                except (ValueError, ItfError) as e:        # invalid JSON, or a bad itn / romanized flag
                    raise PreflightError(f"{f}:{ln}: cannot read the output mode of this row: {e}") from e
                counts[m] = counts.get(m, 0) + 1
    for e in src["packed"]:
        d = e.get("dir") or (Path(e["tars"][0]).parent if e.get("tars") else None)
        fmt = "shar" if e["fmt"] == "shar" else "nemo_tar"
        root = gate.find_pack_root(d) if d else None
        if root is None:
            return None
        idx = json.loads((root / gate.PACK_INDEX).read_text())
        rel = Path(d).resolve().relative_to(root).as_posix()
        fam = next((f for f in idx.get("families", {}).values() if (f.get(fmt) or {}).get("dir") == rel), None)
        if fam is None:
            return None
        counts[fam["mode"]] = counts.get(fam["mode"], 0) + int(fam.get("examples") or fam[fmt].get("n_members") or 0)
    total = sum(counts.values())
    return {m: n / total for m, n in sorted(counts.items())} if total else None


def check_flex_mode_share(cfg: DictConfig, flags: list) -> None:
    """The Flex native-only guard reads ``data.mode_share``, which the user types. Compare it with the data: a
    declaration that the training source does not bear out is refused (it would let a native-only fine-tune through
    unflagged, erasing the ITN and romanized modes); a source that cannot be read stamps the run instead."""
    if cfg.base_model.family != "flex" or cfg.flex.preservation_exception in ("uncertified", "teacher_consistency"):
        return                      # uncertified: already stamped flex_modes_unverified; teacher_consistency: no replay claim
    declared = {m: float(v) for m, v in dict(cfg.data.get("mode_share") or {}).items()}
    measured = measured_mode_share(cfg)
    if measured is None:
        flags.append("flex_modes_declared_unverified")
        return
    off = {m: (round(declared.get(m, 0.0), 4), round(measured.get(m, 0.0), 4)) for m in sorted(set(declared) | set(measured))
           if abs(declared.get(m, 0.0) - measured.get(m, 0.0)) > MODE_SHARE_TOLERANCE}
    if off:
        sets = " ".join(f"--set data.mode_share.{m}={measured.get(m, 0.0):.4f}" for m in ("native", "itn", "romanized"))
        raise PreflightError(
            f"data.mode_share does not describe the training data (declared vs measured share of examples: {off}; "
            f"tolerance {MODE_SHARE_TOLERANCE}). Measured: {sets}. If ITN / romanized replay is then below the minimum, the "
            "native-only guard applies: add replay data or set flex.preservation_exception=uncertified.")


def prepare_run(cfg: DictConfig, model_path: str | None = None, world_size: int | None = None,
                write: bool = True) -> RunContext:
    v = validate(cfg)
    check_manifest_audio(cfg)
    check_flex_mode_share(cfg, v["flags"])
    warnings = list(v["warnings"])
    flags = list(v["flags"])
    info = inspect_nemo(resolve_model_path(cfg, model_path), family=cfg.base_model.family)
    warnings += validate_model(info, cfg.base_model)
    if not cfg.base_model.get("sha256"):
        flags.append("model_unverified")
    gate = check_gate(cfg.data.gate, family=cfg.base_model.family, tokenizer_hash=info.tokenizer_hash, prompt_schema_hash=info.prompt_schema_hash)
    if not gate.verified:
        flags.append("data_gate_unverified")
        warnings += [f"gate: {r}" for r in gate.reasons]
    if cfg.base_model.family == "realtime":
        from ..realtime.config import derive_train_cfg as derive_realtime
        model_cfg = derive_realtime(info.model_config, cfg)
    else:
        model_cfg = derive_train_cfg(info.model_config, compute_model_overrides(cfg))

    run_dir = Path(cfg.run.output_dir) / cfg.run.name
    # world size: an explicit value (`itf train --launch` passes what its launcher will start), else the launcher's
    # environment (torchrun WORLD_SIZE / SLURM_NTASKS: this process is one of the ranks), else the cluster default
    ws = world_size or rm.detect_world_size(
        rm.intended_world_size(cfg.cluster) if cfg.get("cluster") and cfg.cluster.get("kind") == "slurm"
        else rm.lightning_world_size(cfg.trainer))
    resume = None
    prev = _read_state(run_dir) if cfg.run.resume != "never" else None
    if prev is not None:
        if prev.get("resolved_config_sha256") != config_hash(cfg):
            raise PreflightError(f"run {cfg.run.name!r} exists with a different resolved config "
                                 f"({prev.get('resolved_config_sha256','?')[:12]} vs {config_hash(cfg)[:12]}); "
                                 "use a new run.name or restore the original config")
        resume = rm.find_resume_ckpt(run_dir)
        # the guard protects a checkpoint written under another world size (sharding, sampler state). A run that was
        # only prepared (`--dry-run`, `--launch`, or stopped before its first checkpoint) has nothing to protect.
        if resume is not None and prev.get("world_size") != ws and not cfg.run.allow_world_size_change:
            raise PreflightError(f"resume refused: world size changed {prev.get('world_size')} -> {ws} "
                                 "(set run.allow_world_size_change=true only for a tested resharding path)")
    elif cfg.run.resume == "auto" and not rm.is_rank_zero():
        # a launched rank can read the run dir while rank zero's exp_manager is moving run_state.json; every rank must
        # still pick the same checkpoint as rank zero (Lightning restores it on all ranks), so look at checkpoints/ itself
        resume = rm.find_resume_ckpt(run_dir)
    elif cfg.run.resume not in ("auto", "never"):
        resume = Path(cfg.run.resume)
        if not resume.is_file():
            raise PreflightError(f"run.resume checkpoint not found: {resume}")
        if not _inside(resume, run_dir / rm.FILES["checkpoints"]):
            # weights from outside this run: nothing ties them to this run's data gate or base model, so the run can
            # no longer claim either (certify refuses `pass` for every *_unverified stamp)
            flags.append("resume_external_unverified")
            warnings.append(f"run.resume={resume} is not a checkpoint of this run ({run_dir / rm.FILES['checkpoints']}): "
                            "run stamped resume_external_unverified")
    ctx = RunContext(cfg, run_dir, info, model_cfg, flags, gate.state, gate, resume, warnings)
    ctx.world_size, ctx.data_source = ws, v["data_source"]
    if write and rm.is_rank_zero():
        write_run_files(ctx, gate, ws, v["data_source"])
    return ctx


def _inside(path: Path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def _read_state(run_dir: Path) -> dict | None:
    """run_state.json, or None when there is none (also when rank zero's exp_manager is moving it at this instant)."""
    try:
        return rm.read(run_dir)
    except FileNotFoundError:
        return None


def write_run_files(ctx: RunContext, gate, world_size: int, data_source: str, prev: dict | None = None) -> None:
    """Write the run files. ``prev``: the earlier run_state.json when it is no longer on disk (see train.run)."""
    cfg, d = ctx.cfg, ctx.run_dir
    (d / rm.FILES["checkpoints"]).mkdir(parents=True, exist_ok=True)
    if cfg.run.save_resolved_config:
        rm.write_text_atomic(d / rm.FILES["config"], OmegaConf.to_yaml(OmegaConf.create(redact(to_plain(cfg)))))
    rm.write_text_atomic(d / rm.FILES["model_config"], OmegaConf.to_yaml(OmegaConf.create(ctx.model_cfg)))
    rm.write_json_atomic(d / rm.FILES["inputs"], {
        "gate_state": gate.state, "gate_reasons": gate.reasons, "attestation": gate.attestation,
        "model": ctx.model_info.summary()})
    sf = d / rm.FILES["state"]
    prev = (_read_state(d) or {}) if prev is None else prev
    state = {
        "schema": rm.STATE_SCHEMA, "layout": rm.LAYOUT, "run_name": cfg.run.name,
        "status": prev.get("status", "prepared"), "created_at": prev.get("created_at", rm.now_iso()),
        "updated_at": rm.now_iso(), "itf_version": __version__,
        "resolved_config_sha256": config_hash(cfg), "world_size": world_size,
        "regime": cfg.regime.name, "preset": cfg.preset.name, "data_source": data_source,
        "run_id": prev.get("run_id") or uuid.uuid4().hex,
        # an *_unverified stamp stays for the life of the run: weights trained in an earlier leg carry it into every later one
        "base_model_family": cfg.base_model.family, "warnings": ctx.warnings,
        "flags": sorted(set(ctx.flags) | {f for f in (prev.get("flags") or []) if str(f).endswith("_unverified")}),
        "data_gate": {"state": gate.state, "reasons": gate.reasons, "attestation_sha256": gate.sha256},
        "parameter_report": prev.get("parameter_report"), "contract_valid": prev.get("contract_valid"),
        "contract_problems": prev.get("contract_problems"),
        "resume_from": str(ctx.resume_ckpt) if ctx.resume_ckpt else None, "files": rm.FILES,
    }
    for k in ("runtime_status", "capabilities"):       # set by train.run once the runtime is known
        if k in prev:
            state[k] = prev[k]
    rm.write_json_atomic(sf, state)


def output_modes(cfg) -> list[str]:
    from ..adapters import contracts
    share = [m for m, v in (cfg.data.get("mode_share") or {}).items() if v]
    if share:
        return share
    return list(contracts.model_modes(cfg.base_model.family))


def write_contract_manifest(ctx: RunContext, runtime: dict, gate, finalise: bool = False) -> list[str]:
    from ..adapters import contracts
    cfg = ctx.cfg
    if not rm.is_rank_zero():      # run files belong to global rank zero; the others must not even read them here
        return []
    return rm.write_manifest(ctx.run_dir, rm.build_manifest(
        run_name=cfg.run.name, config_sha256=config_hash(cfg), family=cfg.base_model.family,
        revision=cfg.base_model.get("revision"), nemo_sha256=ctx.model_info.sha256,
        tokenizer_hash=ctx.model_info.tokenizer_hash, prompt_schema_hash=ctx.model_info.prompt_schema_hash,
        runtime=runtime, gate=gate, regime=cfg.regime.name, output_modes=output_modes(cfg),
        flex_modes_unverified="flex_modes_unverified" in ctx.flags,
        checkpoints=rm.list_checkpoints(ctx.run_dir, with_sha256=finalise),
        contracts_sha256=cfg.runtime.get("contracts_sha256") or contracts.contracts_sha256(),
        created_at=rm.read(ctx.run_dir).get("created_at")))
