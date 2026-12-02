"""Guarded FP32 top-k checkpoint averaging (D-17 merge-back, default k=5).

Refuses to average checkpoints whose architecture or tokenizer differ: identical parameter names, shapes,
dtype families, ``tokenizer_hash`` and ``prompt_schema_hash`` are required. Optimiser/scheduler state and
``num_batches_tracked`` buffers are excluded. Accumulation is FP32 (inputs are upcast); the result keeps
FP32 and records the source checkpoint hashes. No SLERP and no EMA in v1.

State dicts are duck-typed: anything with ``shape``, ``dtype``, ``float()``, ``+`` and ``/`` (torch
tensors; the CPU tests use a pure-Python fake). Loading ``.ckpt`` files imports torch lazily and uses
``weights_only=True`` with the OmegaConf containers of NeMo checkpoints allow-listed (no arbitrary unpickling).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import ItfError
from ..models.loader import sha256_file

EXCLUDE_SUBSTR = ("num_batches_tracked",)


class AveragingError(ItfError):
    pass


@dataclass
class Candidate:
    path: str
    step: int
    score: float                  # lower is better (selection score)
    state: dict = field(repr=False, default_factory=dict)
    tokenizer_hash: str = ""
    prompt_schema_hash: str = ""
    sha256: str = ""


def select_top_k(cands: list[Candidate], k: int = 5, min_step_separation: int = 200) -> list[Candidate]:
    """Best ``k`` by score (finite only), greedily enforcing a minimum step separation (D-17 / design 3.4)."""
    chosen: list[Candidate] = []
    for c in sorted((c for c in cands if c.score == c.score and c.score != float("inf")), key=lambda c: c.score):
        if all(abs(c.step - o.step) >= min_step_separation for o in chosen):
            chosen.append(c)
        if len(chosen) == k:
            break
    if not chosen:
        raise AveragingError("no finite-score checkpoints to average (every candidate tripped the guard?)")
    return chosen


def _dtype_family(dt) -> str:
    s = str(dt)
    return "float" if ("float" in s or "bfloat" in s or "half" in s) else s


def check_compatible(cands: list[Candidate]) -> None:
    if len(cands) < 2:
        raise AveragingError("need at least 2 checkpoints to average")
    a = cands[0]
    for c in cands[1:]:
        if c.tokenizer_hash != a.tokenizer_hash:
            raise AveragingError(f"tokenizer hash mismatch: {c.path} vs {a.path}; refusing to average")
        if c.prompt_schema_hash != a.prompt_schema_hash:
            raise AveragingError(f"prompt schema hash mismatch: {c.path} vs {a.path}; refusing to average")
        ka = {k for k in a.state if not any(x in k for x in EXCLUDE_SUBSTR)}
        kc = {k for k in c.state if not any(x in k for x in EXCLUDE_SUBSTR)}
        if ka != kc:
            diff = sorted(ka ^ kc)[:5]
            raise AveragingError(f"parameter names differ ({len(ka ^ kc)} keys, e.g. {diff}): architectures differ")
        for k in ka:
            if tuple(a.state[k].shape) != tuple(c.state[k].shape):
                raise AveragingError(f"shape mismatch for {k}: {tuple(a.state[k].shape)} vs {tuple(c.state[k].shape)}")
            if _dtype_family(a.state[k].dtype) != _dtype_family(c.state[k].dtype):
                raise AveragingError(f"dtype family mismatch for {k}")


def average_states(cands: list[Candidate]) -> dict:
    """Uniform FP32 mean of float tensors; non-float tensors (ints, e.g. counters) are taken from the best one."""
    check_compatible(cands)
    out = {}
    n = len(cands)
    for k in cands[0].state:
        if any(x in k for x in EXCLUDE_SUBSTR):
            continue
        v0 = cands[0].state[k]
        if _dtype_family(v0.dtype) != "float":
            out[k] = v0
            continue
        acc = v0.float()
        for c in cands[1:]:
            acc = acc + c.state[k].float()
        out[k] = acc / n
    return out


def load_ckpt_state(path: str | Path) -> dict:
    """State dict of a Lightning checkpoint, through the same safe loader as export and parity (NeMo checkpoints
    carry OmegaConf hyper-parameters, which a bare ``weights_only=True`` load refuses)."""
    from ..export.nemo_export import load_checkpoint_state
    return load_checkpoint_state(path)


def read_step(path: str | Path) -> int:
    """Optimizer step of a checkpoint: from ``step=N`` in its name, else the ``global_step`` stored in the file
    (checkpoints written before the name carried the step are called ``...-epoch=N.ckpt``)."""
    from .. import run_manifest as rm
    name = Path(path).name
    if "step=" in name:
        return rm.checkpoint_step(name)
    from ..export.nemo_export import load_checkpoint_state
    _, meta = load_checkpoint_state(path, with_meta=True)
    if "global_step" not in meta:
        raise AveragingError(f"{name}: no step in the file name and no global_step in the checkpoint; cannot enforce "
                             "the minimum step separation (pass --min-step-separation 0 to average it anyway)")
    return int(meta["global_step"])


def _signature(state: dict) -> dict:
    return {k: (tuple(v.shape), _dtype_family(v.dtype)) for k, v in state.items() if not any(x in k for x in EXCLUDE_SUBSTR)}


def average_run(run_dir: str | Path, scores: dict[str, float], out_path: str | Path, *, k: int = 5,
                min_step_separation: int = 200, tokenizer_hash: str, prompt_schema_hash: str,
                loader=load_ckpt_state, saver=None, step_reader=read_step) -> dict:
    """Average the top-k checkpoints of a run directory. ``scores``: checkpoint filename -> selection score.

    Selection happens before any weights are kept in memory, and the mean is accumulated one checkpoint at a time
    (a checkpoint of this model is about 5 GB), with the same refusals as :func:`check_compatible`."""
    from .. import run_manifest as rm
    d = Path(run_dir) / rm.FILES["checkpoints"]
    cands = []
    for name, score in scores.items():
        if Path(name).name != name:
            raise AveragingError(f"scores must name checkpoint files of {d} by file name only, got {name!r}")
        p = d / name
        if not p.is_file():
            have = sorted(x.name for x in d.glob("*.ckpt") if not x.name.endswith("-last.ckpt"))
            raise AveragingError(f"checkpoint {name} not found in {d}; checkpoints there: {have}")
        step = 0 if min_step_separation <= 0 else step_reader(p)
        cands.append(Candidate(str(p), step, score, {}, tokenizer_hash, prompt_schema_hash))
    top = select_top_k(cands, k, min_step_separation)
    if len(top) < 2:
        raise AveragingError(
            f"need at least 2 checkpoints to average; {len(cands)} scored, {len(top)} left after dropping non-finite "
            f"scores and enforcing {min_step_separation} steps between sources (steps: "
            f"{sorted(c.step for c in cands)}). Lower --min-step-separation or score more checkpoints.")
    acc, ref, ref_name = None, None, None
    for c in top:
        state = loader(Path(c.path))
        c.sha256 = sha256_file(c.path)
        sig = _signature(state)
        if ref is None:
            ref, ref_name = sig, c.path
            acc = {k_: (state[k_].float() if sig[k_][1] == "float" else state[k_]) for k_ in sig}
        else:
            if set(sig) != set(ref):
                diff = sorted(set(sig) ^ set(ref))
                raise AveragingError(f"parameter names differ ({len(diff)} keys, e.g. {diff[:5]}): architectures differ")
            for k_ in ref:
                if sig[k_][0] != ref[k_][0]:
                    raise AveragingError(f"shape mismatch for {k_}: {ref[k_][0]} vs {sig[k_][0]} ({ref_name} vs {c.path})")
                if sig[k_][1] != ref[k_][1]:
                    raise AveragingError(f"dtype family mismatch for {k_}")
                if ref[k_][1] == "float":
                    acc[k_] = acc[k_] + state[k_].float()
        del state
    avg = {k_: (v / len(top) if ref[k_][1] == "float" else v) for k_, v in acc.items()}
    if saver is None:
        def saver(sd, path):
            import torch
            torch.save({"state_dict": sd}, str(path))
    saver(avg, out_path)
    try:
        st = rm.read(run_dir)
    except (FileNotFoundError, ValueError):
        st = {}
    meta = {"schema": "itf.average/v1", "run_name": st.get("run_name"), "run_id": st.get("run_id"),
            "sha256": sha256_file(out_path) if Path(out_path).is_file() else None, "k": len(top), "precision": "fp32", "min_step_separation": min_step_separation,
            "sources": [{"name": Path(c.path).name, "step": c.step, "score": c.score, "sha256": c.sha256} for c in top],
            "tokenizer_hash": tokenizer_hash, "prompt_schema_hash": prompt_schema_hash}
    Path(str(out_path) + ".average.json").write_text(json.dumps(meta, indent=2))
    return meta


#: directory of a run's averaged weights (next to ``checkpoints/``; never read as a resume point)
AVERAGED_DIR = "averaged"


def checkpoint_scores(run_dir: str | Path, monitor: str = "val_wer_avg") -> dict[str, float]:
    """Selection score of every checkpoint of a run, read from the file names the trainer wrote
    (``<run>--val_wer_avg=0.2983-epoch=3-step=1200.ckpt``). ``*-last.ckpt`` carries no selection and is skipped, as in NeMo's
    ``checkpoint_averaging.py``, which parses ``val_wer`` from the names the same way. A score that is not a finite number
    (a guard-tripped or diverged checkpoint) is returned as ``inf`` and never selected."""
    from .. import run_manifest as rm
    d = Path(run_dir) / rm.FILES["checkpoints"]
    pat = re.compile(rf"(?:^|-){re.escape(monitor)}=(nan|inf|[0-9][0-9.]*(?:e[+-]?[0-9]+)?)(?=-|\.ckpt)", re.I)
    out = {}
    for f in sorted(d.glob("*.ckpt")):
        if f.name.endswith("-last.ckpt") or f.name == "last.ckpt":
            continue
        m = pat.search(f.name)
        if not m:
            continue
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        out[f.name] = v if math.isfinite(v) else float("inf")
    if not out:
        raise AveragingError(f"no checkpoint in {d} has {monitor}=<number> in its name (checkpoints there: "
                             f"{sorted(x.name for x in d.glob('*.ckpt'))}); averaging needs the monitored scores")
    return out


def average_top_k(run_dir: str | Path, *, k: int = 5, monitor: str = "val_wer_avg", tokenizer_hash: str,
                  prompt_schema_hash: str, min_step_separation: int = 0, **kw) -> tuple[Path, dict]:
    """The release practice: the plain mean of the ``k`` checkpoints with the lowest monitored score (default 5), written to
    ``<run>/averaged/top<k>.ckpt`` with its ``.average.json``. No minimum step separation by default (NeMo's script has none)."""
    if k < 2:
        raise AveragingError(f"averaging needs k >= 2, got {k}")
    scores = checkpoint_scores(run_dir, monitor)
    out = Path(run_dir) / AVERAGED_DIR / f"top{k}.ckpt"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = average_run(run_dir, scores, out, k=k, min_step_separation=min_step_separation, tokenizer_hash=tokenizer_hash,
                       prompt_schema_hash=prompt_schema_hash, **kw)
    meta["monitor"] = monitor
    Path(str(out) + ".average.json").write_text(json.dumps(meta, indent=2))
    return out, meta
