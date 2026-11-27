"""Deterministic SDP-style stage runner: content-addressed stage keys, `_SUCCESS.json` commit markers, chunk-level
checkpoints (kill/resume), `--from/--to` ranges, quarantine of rejects, optional process pool.

Determinism contract: final bytes depend only on (recipe, input content, code revision, dependency versions). Item
order (listing order), worker count, worker arrival order and kill/resume points do not matter, because every stage
sorts by `item_id` before writing and every per-item computation is a pure function of the item.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from ..config import Recipe, resolve_processor
from ..util import atomic_write_text, canonical_json, sha256_file, sha256_json
from . import pq
from .revision import code_revision, dependency_fingerprints
from .base import HardFailError, Processor, ProcessResult, Reject

STAGE_FORMAT = "itdb.stage/v1"


@dataclass
class StageInfo:
    index: int
    id: str
    dir: Path
    key: str
    reused: bool
    n_records: int
    n_rejects: int


@dataclass
class RunResult:
    run_dir: Path
    stages: list[StageInfo] = field(default_factory=list)
    status: str = "OK"
    extra: dict = field(default_factory=dict)   # reduce-stage metrics by stage id (e.g. the back half's attestation summary)
    hard_fails: dict = field(default_factory=dict)   # stage id -> {reason code: items} for hard-fail rejects (policy: continue)


def _dep_versions() -> dict:
    return {"python": platform.python_version(), **dependency_fingerprints()}


# ------------------------------------------------------------------------ worker side
_PROC: Processor | None = None


def _init_worker(target: str, stage_id: str, params: dict, recipe_json: str, run_dir: str) -> None:
    global _PROC
    recipe = Recipe.model_validate_json(recipe_json)
    _PROC = resolve_processor(target)(stage_id, params, recipe, Path(run_dir))
    _PROC.setup_worker()


def _run_chunk(arg):
    idx, items = arg
    out = _run_chunk_items(idx, items)
    if mp.current_process().name != "MainProcess":   # pool worker: no later moment exists to end its helper programs
        _PROC.teardown_worker()
    return out


def _run_chunk_items(idx, items):
    recs, rejs = [], []
    for it in items:
        res: ProcessResult = _PROC.process(it)
        if res.record is not None:
            recs.append(res.record)
        recs.extend(res.records)
        rejs.extend(r.to_dict() for r in res.rejects)
    return idx, {"records": recs, "rejects": rejs}


# ------------------------------------------------------------------------ helpers
def _public(item: dict) -> dict:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def _digest_outputs(d: Path, names: list[str]) -> dict[str, str]:
    return {n: sha256_file(d / n) for n in sorted(names)}


def _success_valid(d: Path, key: str) -> dict | None:
    p = d / "_SUCCESS.json"
    if not p.exists():
        return None
    try:
        s = json.loads(p.read_text())
    except ValueError:
        return None
    if s.get("stage_key") != key:
        return None
    for n, h in s.get("outputs", {}).items():
        f = d / n
        if not f.exists() or sha256_file(f) != h:
            return None
    return s


def _load_stage_records(d: Path) -> list[dict]:
    out: list[dict] = []
    for p in sorted(d.glob("part-*.parquet")):
        out.extend(pq.read_records(p))
    return out


def _load_stage_rejects(d: Path) -> list[dict]:
    p = d / "rejects.parquet"
    return pq.read_rows(p) if p.exists() else []


def _output_digest(success: dict) -> str:
    return sha256_json(success["outputs"])


class StageStale(RuntimeError):
    pass


class StageSelectionError(ValueError):
    """``--from`` / ``--to`` (or ``processors_to_run``) name an unknown stage or are in the wrong order."""


def run_pipeline(recipe: Recipe, run_dir: str | Path, *, from_stage: str | None = None, to_stage: str | None = None,
                 workers: int = 1, keep_work: bool = False, verify_sources: bool | None = None, log=None) -> RunResult:
    log = log or (lambda msg: print(msg, file=sys.stderr))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = [p.id for p in recipe.processors]
    first, last = (recipe.processors_to_run or [ids[0], ids[-1]])
    if from_stage:
        first = from_stage
    if to_stage:
        last = to_stage
    for s in (first, last):
        if s not in ids:
            raise StageSelectionError(f"unknown stage {s!r}; the stages of this recipe are, in order: {', '.join(ids)}")
    i_first, i_last = ids.index(first), ids.index(last)
    if i_first > i_last:
        raise StageSelectionError(f"--from {first} comes after --to {last}; the stages of this recipe are, in order: {', '.join(ids)}")

    from indic_transcribe_contracts.tokenizer_lock import verify_tokenizer_dir
    probs = verify_tokenizer_dir(recipe.models.tokenizer.path, recipe.models.tokenizer.model)
    if probs:   # D-19 / zero-<unk> contract: a tokenizer that differs from the locked release is never usable
        raise HardFailError("tokenizer_mismatch: tokenizer does not match the locked release: " + "; ".join(probs)[:300])
    atomic_write_text(run_dir / "run.snapshot.yaml", _to_yaml(recipe.canonical()))
    atomic_write_text(run_dir / "recipe.hash", recipe.recipe_hash() + "\n")
    deps = _dep_versions()
    result = RunResult(run_dir)
    prev_digest = ""
    hard_failed: list[str] = []

    for idx, spec in enumerate(recipe.processors):
        if idx > i_last:
            break
        cls = resolve_processor(spec.target)
        proc: Processor = cls(spec.id, spec.params, recipe, run_dir)
        code_rev = code_revision(recipe, cls)
        d = run_dir / (cls.output_dir or f"stages/{idx + 1:02d}_{spec.id}")
        must_reuse = idx < i_first

        # ---- inputs
        src_rejects: list[Reject] = []
        if proc.kind == "source":
            items, src_rejects = proc.source_items()
            items.sort(key=lambda it: it["item_id"])
            in_digest = sha256_json([_public(i) for i in items] + [r.to_dict() for r in sorted(src_rejects, key=lambda r: (r.item_id, r.reason_code))])
        else:
            in_digest = prev_digest
            items = None
        sections = {s: getattr(recipe, s).model_dump(mode="json") for s in proc.config_sections}
        key = sha256_json({"format": STAGE_FORMAT, "stage": spec.id, "target": spec.target, "version": proc.version,
                           "params": proc.params.model_dump(mode="json"), "sections": sections,
                           "seed": recipe.run.seed, "input": in_digest, "code": code_rev,
                           "assets": proc.asset_digests(), "deps": deps})

        # `verify_sources` is accepted for backwards compatibility only: source audio digests are part of the ingest key
        # (full sha256 by default; the opt-out is `run.verify_sources: false` in the recipe), so a stale cache cannot be reused.
        ok = _success_valid(d, key)
        if ok is not None:
            log(f"[{spec.id}] reuse {key[:12]}")
            result.stages.append(StageInfo(idx, spec.id, d, key, True, ok["counts"]["records"], ok["counts"]["rejects"]))
            prev_digest = _output_digest(ok)
            try:   # a reused stage re-reports its status (e.g. a cached BackHalf: FAIL / UNVERIFIED) from its committed metrics
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                m = {}
            if proc.kind == "reduce":
                if m.get("status", "OK") != "OK":
                    result.status = m["status"]
                result.extra[spec.id] = m
            else:
                from indic_transcribe_contracts.reason_codes import REASON_CODES
                hard = {k: v for k, v in (m.get("rejects_by_reason") or {}).items()
                        if REASON_CODES.get(k, {}).get("severity") == "hard_fail"}
                if hard:
                    result.hard_fails[spec.id] = hard
            continue
        if must_reuse:
            raise StageStale(f"stage {spec.id!r} is not up to date for the current recipe/inputs; run from an earlier stage")

        # ---- compute
        if proc.kind == "map":
            items = sorted(_load_stage_records(run_dir / _stage_dir_name(recipe, idx - 1)), key=lambda r: r["item_id"]) if idx else []
        t0 = time.time()
        if d.exists() and (d / "_SUCCESS.json").exists():
            (d / "_SUCCESS.json").unlink()
        d.mkdir(parents=True, exist_ok=True)

        if proc.kind == "reduce":
            recs = _load_stage_records(run_dir / _stage_dir_name(recipe, idx - 1))
            rej_by_stage = {}
            for j in range(idx):
                rd = run_dir / _stage_dir_name(recipe, j)
                if (rd / "rejects.parquet").exists():
                    rej_by_stage[recipe.processors[j].id] = _load_stage_rejects(rd)
            for stale in list(d.glob("part-*.parquet")) + [d / "rejects.parquet"]:
                if stale.exists():
                    stale.unlink()
            metrics = proc.reduce(recs, rej_by_stage, d)
            outputs_list = sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.startswith((".", "_"))
                                  and p.name not in ("stage.provenance.json",))
            n_rec, n_rej = len(recs), sum(len(v) for v in rej_by_stage.values())
            if "status" in metrics and metrics["status"] != "OK":
                result.status = metrics["status"]
            result.extra[spec.id] = metrics
        else:
            chunk_size = recipe.run.chunk_size
            chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
            work = d / ".work" / key[:16]
            work.mkdir(parents=True, exist_ok=True)
            cdig = [sha256_json([_public(i) for i in c])[:16] for c in chunks]
            todo = []
            for i, c in enumerate(chunks):
                f = work / f"chunk-{i:06d}-{cdig[i]}.json"
                if not f.exists():
                    todo.append((i, c))
            log(f"[{spec.id}] {len(items)} items, {len(chunks)} chunks, {len(todo)} to run")
            _execute(proc, spec, recipe, run_dir, todo, work, cdig, workers)
            recs, rejs = [], []
            for i in range(len(chunks)):
                data = json.loads((work / f"chunk-{i:06d}-{cdig[i]}.json").read_text())
                recs.extend(data["records"])
                rejs.extend(Reject(**{k: v for k, v in r.items() if k != "severity"}) for r in data["rejects"])
            rejs.extend(src_rejects)
            recs, rejs = proc.finalize(recs, rejs)
            recs.sort(key=lambda r: r["item_id"])
            rejs.sort(key=lambda r: (r.item_id, r.reason_code, r.detail))
            for stale in list(d.glob("part-*.parquet")):
                stale.unlink()
            pr = recipe.run.part_rows
            for pi in range(max(1, (len(recs) + pr - 1) // pr)):
                pq.write_records(recs[pi * pr:(pi + 1) * pr], d / f"part-{pi:05d}.parquet")
            pq.write_rows([r.to_dict() for r in rejs], pq.REJECT_SCHEMA, d / "rejects.parquet")
            by_reason: dict[str, int] = {}
            for r in rejs:
                by_reason[r.reason_code] = by_reason.get(r.reason_code, 0) + 1
            metrics = {"items_in": len(items), "records_out": len(recs), "rejects": len(rejs),
                       "rejects_by_reason": dict(sorted(by_reason.items())), **proc.metrics(recs, rejs)}
            hf = [r for r in rejs if r.severity == "hard_fail"]
            if hf and recipe.run.hard_fail_policy == "abort":
                atomic_write_text(d / "metrics.json", canonical_json(metrics))
                lines = "; ".join(f"{r.reason_code}[{r.item_id}] {r.detail}"[:160] for r in hf[:5])
                per: dict[str, int] = {}
                for r in hf:
                    per[r.reason_code] = per.get(r.reason_code, 0) + 1
                summary = ", ".join(f"{k} x{v}" for k, v in sorted(per.items(), key=lambda kv: (-kv[1], kv[0])))
                raise HardFailError(f"stage {spec.id!r}: {len(hf)} hard-fail item(s) by reason: {summary} "
                                    f"(details in {d.name}/rejects.parquet). First items: {lines}")
            if hf:
                result.hard_fails[spec.id] = {k: sum(1 for r in hf if r.reason_code == k) for k in sorted({r.reason_code for r in hf})}
                hard_failed.append(spec.id)
                result.status = "HAS_HARD_FAILS"
            outputs_list = sorted(p.name for p in d.iterdir() if p.is_file() and p.name.startswith(("part-", "rejects")))
            n_rec, n_rej = len(recs), len(rejs)

        # ---- commit
        atomic_write_text(d / "metrics.json", canonical_json(metrics))
        atomic_write_text(d / "stage.provenance.json", json.dumps({
            "format": STAGE_FORMAT, "stage": spec.id, "target": spec.target, "stage_key": key, "code_revision": code_rev,
            "recipe_hash": recipe.recipe_hash(), "input_digest": in_digest, "dependencies": deps,
            "params": proc.params.model_dump(mode="json")}, sort_keys=True, indent=1))
        outputs = _digest_outputs(d, outputs_list + ["metrics.json"])
        atomic_write_text(d / "_SUCCESS.json", json.dumps({
            "format": STAGE_FORMAT, "stage_key": key, "outputs": outputs,
            "counts": {"records": n_rec, "rejects": n_rej}}, sort_keys=True, indent=1))
        if not keep_work and (d / ".work").exists():
            shutil.rmtree(d / ".work", ignore_errors=True)
        log(f"[{spec.id}] done {n_rec} records, {n_rej} rejects in {time.time() - t0:.1f}s")
        result.stages.append(StageInfo(idx, spec.id, d, key, False, n_rec, n_rej))
        prev_digest = _output_digest({"outputs": outputs})
    return result


def _stage_dir_name(recipe: Recipe, idx: int) -> str:
    cls = resolve_processor(recipe.processors[idx].target)
    return cls.output_dir or f"stages/{idx + 1:02d}_{recipe.processors[idx].id}"


def _execute(proc, spec, recipe, run_dir, todo, work: Path, cdig, workers: int) -> None:
    if not todo:
        return
    kill_after = None
    env = os.environ.get("ITDB_TEST_KILL_AFTER_CHUNKS", "")  # "<stage_id>:<n>" -- fault injection for kill/resume tests
    if env.startswith(spec.id + ":"):
        kill_after = int(env.split(":")[1])
    done = 0

    def commit(idx, data):
        nonlocal done
        atomic_write_text(work / f"chunk-{idx:06d}-{cdig[idx]}.json", canonical_json(data))
        done += 1
        if kill_after is not None and done >= kill_after:
            os._exit(137)

    if workers <= 1 or len(todo) == 1:
        global _PROC
        _PROC = proc
        proc.setup_worker()
        for arg in todo:
            commit(*_run_chunk(arg))
        proc.teardown_worker()
    else:
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(spec.target, spec.id, spec.params, recipe.model_dump_json(), str(run_dir))) as pool:
            for idx, data in pool.imap_unordered(_run_chunk, todo):
                commit(idx, data)


def _to_yaml(obj) -> str:
    import yaml
    return yaml.safe_dump(obj, sort_keys=True, allow_unicode=True)
