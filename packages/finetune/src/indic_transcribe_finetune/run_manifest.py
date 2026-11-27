"""Run-directory interface for downstream packages (eval / average / export).

Layout (``itf.run_layout/v1``)::

    <output_dir>/<run.name>/
        run_manifest.json          contract record (itf.run-manifest/v1.0, validated by the contracts
                                   package); written when the runtime is known, finalised with checkpoints.
                                   ``run_id`` = "<run.name>-<first 12 hex of resolved_config_sha256>".
        run_state.json             our own operational state (itf.run-state/v1): status, FULL
                                   resolved_config_sha256, world_size, flags, warnings, resume point,
                                   parameter-report summary, contract_valid + problems.
        resolved_config.yaml       redacted resolved config (its sha256 == resolved_config_sha256)
        inputs.lock.json           verified gate attestation (or UNVERIFIED reasons) + model identity
        parameter_report.json      trainable-parameter report
        model_config.derived.yaml  model config derived from the .nemo
        checkpoints/               Lightning .ckpt files; ``*-last.ckpt`` is the resume point

The contracts run-manifest schema (>= 1.0.1) carries the optional ``resolved_config_sha256``; the manifest
written here always sets it. ``run_id`` embeds its first 12 hex digits.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import os
import platform
import re
import json
import uuid
from pathlib import Path

from .adapters import contracts

STATE_SCHEMA = "itf.run-state/v1"
MANIFEST_SCHEMA = "itf.run-manifest/v1.0"
LAYOUT = "itf.run_layout/v1"
FILES = {"manifest": "run_manifest.json", "state": "run_state.json", "config": "resolved_config.yaml",
         "inputs": "inputs.lock.json", "params": "parameter_report.json",
         "model_config": "model_config.derived.yaml", "checkpoints": "checkpoints"}
LAUNCHERS = ("train.sh", "train.sbatch")       # written by `itf train --launch` next to the run files


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def detect_world_size(default: int = 1) -> int:
    for k in ("WORLD_SIZE", "SLURM_NTASKS"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return default


def intended_world_size(cluster) -> int:
    """Number of ranks the launcher rendered from ``cluster`` starts: nodes x processes per node."""
    if cluster.get("kind") == "slurm":
        return int(cluster.get("nodes", 1)) * int(cluster.get("gpus_per_node", 1))
    return int(cluster.get("nnodes", 1)) * int(cluster.get("nproc_per_node", 1))


def lightning_world_size(trainer) -> int:
    """Ranks Lightning itself starts for a plain `itf train` (no launcher): it re-runs the same command line in one child
    per extra device with WORLD_SIZE set, so the parent must record that number, not its own 1, or every child refuses
    a resume as "world size changed 1 -> N"."""
    if str(trainer.get("accelerator", "gpu")) not in ("gpu", "cuda", "auto"):
        return 1
    dev = trainer.get("devices", 1)
    if isinstance(dev, str) and "," in dev:      # Lightning reads "0,1" as a list of device indices
        dev = [d for d in dev.split(",") if d.strip()]
    if isinstance(dev, (list, tuple)) or (hasattr(dev, "__len__") and not isinstance(dev, str)):
        n = len(dev)
    elif str(dev).strip() in ("-1", "auto"):
        try:
            import torch
            n = torch.cuda.device_count()
        except Exception:  # noqa: BLE001
            n = 1
    else:
        n = int(dev)
    return max(1, n) * max(1, int(trainer.get("num_nodes", 1)))


def _env_int(*names: str) -> int | None:
    for k in names:
        v = os.environ.get(k, "")
        if v.isdigit():
            return int(v)
    return None


def is_rank_zero() -> bool:
    """Global rank zero, decided the way NeMo's ``is_global_rank_zero`` does (the same process that ``exp_manager``
    lets touch the log dir): torchrun ``RANK``, else ``SLURM_PROCID``, else the MPI rank, else ``NODE_RANK`` /
    ``LOCAL_RANK`` (set by Lightning for the DDP children it starts itself). No launcher variables: rank zero."""
    for k in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        r = _env_int(k)
        if r is not None:
            return r == 0
    return (_env_int("NODE_RANK", "GROUP_RANK") or 0) == 0 and (_env_int("LOCAL_RANK") or 0) == 0


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write through a temporary file that no other process can share, then rename over ``path``.

    The temporary name is unique per call (not per pid: ranks on different nodes of a shared filesystem can have the
    same pid), so concurrent writers never rename each other's file away; the last rename wins with a complete file."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: str | Path, obj) -> None:
    write_text_atomic(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


# ------------------------------------------------------------------ run_state.json
def read(run_dir: str | Path) -> dict:
    return json.loads((Path(run_dir) / FILES["state"]).read_text())


def update(run_dir: str | Path, **fields) -> dict:
    """Merge ``fields`` into run_state.json. Only global rank zero owns the run files: every other rank returns ``{}``
    without touching the directory (a read-modify-write from N ranks loses updates, and rank zero's ``exp_manager``
    moves the files away for a moment at start-up)."""
    if not is_rank_zero():
        return {}
    m = read(run_dir)
    m.update(fields)
    m["updated_at"] = now_iso()
    write_json_atomic(Path(run_dir) / FILES["state"], m)
    return m


# ------------------------------------------------------------------ checkpoints
def checkpoint_step(name: str) -> int:
    m = re.search(r"step=(\d+)", name)
    return int(m.group(1)) if m else 0


def list_checkpoints(run_dir: str | Path, with_sha256: bool = False) -> list[dict]:
    d = Path(run_dir) / FILES["checkpoints"]
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.ckpt")):
        e = {"path": f"{FILES['checkpoints']}/{p.name}", "step": checkpoint_step(p.name)}
        if with_sha256:
            from .models.loader import sha256_file
            e["sha256"] = sha256_file(p)
        out.append(e)
    return out


def find_resume_ckpt(run_dir: str | Path) -> Path | None:
    d = Path(run_dir) / FILES["checkpoints"]
    if not d.is_dir():
        return None
    # names start with the monitored metric (`<run>--val_wer_avg=0.2848-epoch=1-step=30-last.ckpt`), so a name sort does not
    # find the newest one when two `-last` files exist (a crash between saving the new one and removing the old one)
    last = list(d.glob("*-last.ckpt")) + list(d.glob("last.ckpt"))
    return max(last, key=lambda p: (checkpoint_step(p.name), p.stat().st_mtime)) if last else None


# ------------------------------------------------------------------ run_manifest.json
def _ver(dist: str) -> str:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return "unknown"


def collect_runtime(nemo_version: str | None, allow_untested: bool) -> dict:
    cuda = cudnn = "unknown"
    try:
        import torch
        cuda = str(torch.version.cuda or "unknown")
        cudnn = str(torch.backends.cudnn.version() or "unknown")
    except Exception:  # noqa: BLE001
        pass
    env = os.environ.get
    return {"nemo": nemo_version or "unknown", "python": platform.python_version(), "torch": _ver("torch"),
            "cuda": cuda, "cudnn": cudnn, "lightning": _ver("lightning"), "lhotse": _ver("lhotse"),
            "sentencepiece": _ver("sentencepiece"), "ffmpeg_build": env("ITF_FFMPEG_BUILD", "unknown"),
            "soxr_build": env("ITF_SOXR_BUILD", "unknown"),
            "container_digest": env("ITF_CONTAINER_DIGEST", "unknown"),
            "shim_commit": env("ITF_SHIM_COMMIT", "unknown"), "allow_untested": bool(allow_untested)}


def build_manifest(*, run_name: str, config_sha256: str, family: str, revision: str | None, nemo_sha256: str,
                   tokenizer_hash: str, prompt_schema_hash: str, runtime: dict, gate, regime: str,
                   output_modes: list[str], flex_modes_unverified: bool, checkpoints: list[dict],
                   contracts_sha256: str | None, created_at: str | None = None) -> dict:
    att = gate.attestation or {}
    splits = att.get("split_manifest_hashes", {})
    data = {"attestation_sha256": gate.sha256 or "", "attestation_status": gate.state,
            "dataset_hash": att.get("dataset_hash", ""),
            "train_manifest_hashes": [splits["train"]] if "train" in splits else []}
    if "dev" in splits:
        data["dev_manifest_hashes"] = [splits["dev"]]
    doc = {"schema_version": MANIFEST_SCHEMA, "contract_version": contracts.CONTRACT_VERSION,
           "contracts_dependency": contracts.CONTRACTS_DEPENDENCY, "contracts_sha256": contracts_sha256 or "",
           "run_id": f"{run_name}-{config_sha256[:12]}", "created_at": created_at or now_iso(),
           "model": {"family": family, "revision": revision or "", "nemo_sha256": nemo_sha256,
                     "tokenizer_hash": tokenizer_hash, "prompt_schema_hash": prompt_schema_hash},
           "runtime": runtime, "data": data, "regime": regime, "recipe_status": "starting_default",
           "output_modes": output_modes, "flex_modes_unverified": flex_modes_unverified,
           "resolved_config_sha256": config_sha256}
    if checkpoints:
        doc["checkpoints"] = checkpoints
    return doc


def write_manifest(run_dir: str | Path, doc: dict) -> list[str]:
    """Write run_manifest.json (global rank zero only); return contract problems (also recorded in run_state.json)."""
    problems = contracts.validate_run_manifest(doc)
    if not is_rank_zero():      # see update()
        return problems
    write_json_atomic(Path(run_dir) / FILES["manifest"], doc)
    update(run_dir, contract_valid=not problems, contract_problems=problems)
    return problems
