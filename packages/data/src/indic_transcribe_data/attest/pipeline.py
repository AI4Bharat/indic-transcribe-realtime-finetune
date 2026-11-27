"""End-to-end back half: ``final/`` of a front-half run -> dedup -> split -> leakage -> mix -> pack ->
read-back -> report -> attestation. Each step is also usable on its own (see the package modules).

Wiring into WP2's runner: this function is a plain processor ``run_dir -> out_dir``; register
``itdb.processors.BackHalf`` against :func:`run_backhalf` when the stage registry is open.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..dedup import DedupConfig, run_dedup
from ..mix import MixConfig, build_mix, emit_input_cfg, simulate
from ..mix.input_cfg import FORMATS as INPUT_CFG_FORMATS, input_cfg_metadata, write_absolute_input_cfgs, write_input_cfg
from ..pack.build import PackConfig, pack_dataset
from ..pack.common import (is_training_eligible, partition_rows, read_canonical_parquet, read_sidecars, sha256_text,
                           write_canonical_parquet)
from ..pack.readback import readback
from ..report import build_report
from ..split import SplitConfig, SplitRegistry, assign_splits, check_leakage, eval_adequacy
from ..split.assign import SplitConfigChanged, check_split_settings
from .export import check_public_export
from .final import BackHalfRefused, load_verified_final
from .gate import build_attestation, write_attestation


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


# written by an earlier run: removed first so that a refused or failed run never leaves an old PASS beside new outputs
_STALE = ("gate_attestation.json", "attestation_evidence.json", "input_cfg.shar.yaml", "input_cfg.nemo_tar.yaml",
          "input_cfg.shar.abs.yaml", "input_cfg.nemo_tar.abs.yaml",
          "readback.json", "readback_lhotse.json", "readback_nemo.json", "refused.json")


def _reason_summary(rows, top=5) -> str:
    """'code x n' for the reason codes that keep rows out of training, most frequent first."""
    from indic_transcribe_contracts.reason_codes import REASON_CODES
    c = Counter(code for r in rows if not is_training_eligible(r) for code in r["quality"]["reason_codes"]
                if REASON_CODES.get(code, {}).get("severity") != "warn")
    return "; ".join(f"{k} x{v}: {REASON_CODES.get(k, {}).get('description', '').rstrip('.')}"
                     for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top]) or "no reason code recorded"


def _refuse(out: Path, run_dir: Path, message: str, *, rows, sidecars, rejects, detail=None):
    """Write the QA report (what was rejected and why) and ``refused.json``, then raise :class:`BackHalfRefused`."""
    report = out / "report" / "index.html"
    build_report(report, rows, sidecars=sidecars, rejects=rejects, audio_root=run_dir)
    _dump(out / "refused.json", {"schema": "itdb.backhalf-refused/v1", "message": message, "report": "report/index.html",
                                 **(detail or {})})
    raise BackHalfRefused(f"{message} QA report: {report}")


def run_backhalf(run_dir, out_dir, *, model=None, registry_path=None, tokenizer_dir=None,
                 dedup_cfg: DedupConfig | None = None, split_cfg: SplitConfig | None = None,
                 mix_cfg: MixConfig | None = None, pack_cfg: PackConfig | None = None, near_dedup=True,
                 formats=None, lhotse_readback=False, created_at=None,
                 export_profile="internal", license_registry=None, budgets=None, nemo_python=None,
                 resplit=False) -> dict:
    """``model=None`` -> taken from FINAL.json (a contradicting explicit model is an error). The split registry is only
    committed when the attestation is PASS (otherwise ``split_registry.candidate.json`` stays beside the outputs).

    The registry records the split settings (ratios, salt). Asking for other settings while it holds frozen segments is
    refused (:class:`BackHalfRefused`) unless ``resplit=True``: the frozen assignments are then discarded, every row is
    split again, and on PASS the previous registry is kept beside the new one as ``<registry>.replaced``. That refusal
    comes before anything is deleted or recomputed, so the previous pack and its attestation stay valid.

    Raises :class:`BackHalfRefused` (after writing the QA report and ``refused.json``) when no row is eligible for
    training or when ``train`` or ``dev`` would be empty."""
    run_dir, out = Path(run_dir), Path(out_dir)
    vf = load_verified_final(run_dir, model)
    model = vf["model"]
    if formats is None:
        formats = ("flat", "nemo_tar") if model == "realtime" else ("flat", "nemo_tar", "shar")
    final = run_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    reg_path = Path(registry_path) if registry_path else out / "split_registry.json"
    split_cfg = split_cfg or SplitConfig()
    registry = SplitRegistry.load(reg_path)
    try:     # before anything is deleted or recomputed: a refused run leaves the previous pack and attestation as they were
        check_split_settings(registry, split_cfg, resplit=resplit)
    except SplitConfigChanged as e:
        _dump(out / "refused.json", {"schema": "itdb.backhalf-refused/v1", "message": str(e), "registry": str(reg_path)})
        raise BackHalfRefused(f"{e} Registry: {reg_path}. Nothing was changed: the previous pack and its attestation "
                              "are as they were.") from None
    for name in _STALE:
        (out / name).unlink(missing_ok=True)
    rows = read_canonical_parquet(final / "canonical.parquet")
    quarantine_in = read_canonical_parquet(final / "quarantine.parquet") if (final / "quarantine.parquet").exists() else []
    sidecars = read_sidecars(final / "qa_sidecar.parquet") if (final / "qa_sidecar.parquet").exists() else None
    rejects = None
    if (final / "rejects.parquet").exists():
        import pyarrow.parquet as pq
        rejects = pq.read_table(str(final / "rejects.parquet")).to_pylist()

    n_in = len(rows) + len(quarantine_in)
    if not any(is_training_eligible(r) for r in rows):
        _refuse(out, run_dir, f"0 of {n_in} rows are eligible for training: every row was quarantined or failed in the "
                f"front half ({_reason_summary(rows + quarantine_in)}). Nothing was packed and no attestation was written. "
                "Fix the data or the recipe policy that rejects it, then run again.",
                rows=rows + quarantine_in, sidecars=sidecars, rejects=rejects, detail={"rows": n_in, "eligible": 0})

    predither = {}
    try:
        import pyarrow.parquet as _pq
        t = _pq.read_table(str(final / "canonical.parquet"), columns=["segment_id", "predither_pcm_sha256"]).to_pylist()
        predither = {r["segment_id"]: r["predither_pcm_sha256"] for r in t if r["predither_pcm_sha256"]}
    except Exception:   # older front halves have no such column
        pass
    dd = run_dedup(rows, run_dir, dedup_cfg, enable_near=near_dedup, predither=predither)
    _dump(out / "dedup.json", dd.to_json())
    sp = assign_splits(dd.rows, registry, split_cfg, clusters=dd.clusters, resplit=resplit)
    cand_path = out / "split_registry.candidate.json"
    sp.registry.save(cand_path)
    _dump(out / "split_report.json", sp.report)
    keep, dropped = partition_rows(sp.rows)
    write_canonical_parquet(out / "canonical.parquet", keep)
    write_canonical_parquet(out / "quarantine.parquet", quarantine_in + dropped)
    leak = check_leakage(keep, dd.edges)
    _dump(out / "leakage.json", leak.to_json())
    _dump(out / "eval_adequacy.json", eval_adequacy(keep))
    required = split_cfg.required_splits()
    per_split = Counter(r["grouping"]["split"] for r in keep if is_training_eligible(r))
    empty = [s for s in required if not per_split.get(s)]
    if empty:
        counts = ", ".join(f"{s}: {per_split.get(s, 0)}" for s in ("train", "dev", "test"))
        if not per_split:
            why = (f"0 of {n_in} rows are eligible for training after dedup and split "
                   f"({_reason_summary(sp.rows + quarantine_in)}).")
        else:
            g = sp.report["groups_per_language"]
            single = all(v["groups"] < 2 for v in g.values())
            why = (f"the {' and '.join(empty)} split is empty (eligible rows: {counts}). A split is made of whole groups: "
                   "a recording, a speaker, a document or a duplicate cluster never crosses splits. This dataset has "
                   + ", ".join(f"{v['groups']} group(s) for {l!r}" for l, v in sorted(g.items()))
                   + (", so no language has two groups to separate. " if single else
                      ", and no group could be moved (frozen by the split registry, not usable in an evaluation split, "
                      "or holding another language that the move would leave with more audio in dev than in train). ")
                   + "".join(w + ". " for w in sp.report["warnings"])
                   + "".join(f"{n['lang']}: {n['reason']}. " for n in sp.report["not_rebalanced"])
                   + "Add data from more speakers or recordings; or, if the speaker_id or document_id column holds a "
                   "placeholder shared by unrelated recordings, remove it from the manifest so that every recording is "
                   "its own group. Details: split_report.json.")
        _refuse(out, run_dir, why + " Nothing was packed and no attestation was written.", rows=sp.rows + quarantine_in,
                sidecars=sidecars, rejects=rejects, detail={"eligible_rows_per_split": dict(per_split), "empty_required_splits": empty})

    mc = mix_cfg or MixConfig(model=model)
    mix = build_mix(keep, mc)
    _dump(out / "mix.json", mix)
    if mix["buckets"]:
        _dump(out / "mix_simulation.json", simulate(mix))

    pc = pack_cfg or PackConfig(model=model, formats=tuple(formats))
    pack_dir = out / "packed"

    def emit_input_cfgs(index):
        """One file per packed training format, beside the pack; its hash goes into the index the attestation binds."""
        index["input_cfg"] = {}
        for fmt in INPUT_CFG_FORMATS:
            if fmt in pc.formats and mix["buckets"]:
                name = f"input_cfg.{fmt}.yaml"
                text = write_input_cfg(emit_input_cfg(mix, index, fmt, root_prefix=pack_dir.name), out / name, fmt=fmt,
                                       metadata=input_cfg_metadata(mix, index))
                index["input_cfg"][fmt] = {"file": name, "location": "parent directory of the pack", "split": "train",
                                           "sha256": sha256_text(text)}

    idx = pack_dataset(keep, run_dir, pack_dir, pc, finalize=emit_input_cfgs)
    write_absolute_input_cfgs(out)
    rb = readback(pack_dir)
    _dump(out / "readback.json", rb.to_json())
    if lhotse_readback and "shar" in pc.formats:
        from ..pack.readback import readback_lhotse
        lr = readback_lhotse(pack_dir)
        _dump(out / "readback_lhotse.json", lr.to_json())
        rb.errors += lr.errors
    nemo_status = None
    if "nemo_tar" in pc.formats:
        from ..pack.readback import readback_nemo
        icfgs = [p for p in (out / f"input_cfg.{fmt}{kind}.yaml" for fmt in INPUT_CFG_FORMATS for kind in ("", ".abs"))
                 if p.exists()]
        nr, nemo_status = readback_nemo(pack_dir, nemo_python, input_cfg=icfgs)
        _dump(out / "readback_nemo.json", {"status": nemo_status, **nr.to_json()})
        rb.errors += nr.errors

    all_rows = keep + quarantine_in + [r for r in dropped]
    build_report(out / "report" / "index.html", all_rows, sidecars=sidecars, rejects=rejects, mix=mix, leakage=leak,
                 readback=rb, audio_root=run_dir, dataset_hash=idx["dataset_hash"], final_json=vf["final"])
    att, ev = build_attestation(keep, pack_dir, model=model, readback=rb, leakage=leak, sidecars=sidecars,
                                tokenizer_dir=tokenizer_dir, created_at=created_at, budgets=budgets,
                                final_json=vf["final"], final_json_sha256=vf["final_json_sha256"],
                                export_profile=export_profile, nemo_status=nemo_status, formats=pc.formats,
                                required_splits=required,
                                export_check=check_public_export(keep, license_registry) if export_profile == "public" else None)
    write_attestation(out, att, ev)
    if att["status"] == "PASS":   # commit the split registry only for a released dataset
        import shutil
        Path(reg_path).parent.mkdir(parents=True, exist_ok=True)   # `registry: work/x.json` need not exist yet
        if resplit and Path(reg_path).exists() and (sp.report.get("registry_note") or "").startswith("resplit"):
            shutil.copyfile(str(reg_path), str(reg_path) + ".replaced")   # the splits that were published before
        shutil.move(str(cand_path), str(reg_path))
    import sys
    for msg in ev.get("survival_failures", []):
        print(f"SURVIVAL GATE: {msg}", file=sys.stderr)
    for msg in ev.get("survival_unjudged", []):
        print(f"SURVIVAL GATE (unverified): {msg}", file=sys.stderr)
    return {"status": att["status"], "dataset_hash": att["dataset_hash"], "readback_ok": rb.ok,
            "rows_per_split": {s: per_split.get(s, 0) for s in ("train", "dev", "test")},
            "dedup_warnings": dd.stats.get("near_index_warnings", []),
            "split_notes": [n for n in [sp.report.get("registry_note"), *sp.report["warnings"]] if n]
            + [f"moved group {m['group']} ({m['segments']} segment(s), {m['lang']}) from {m['from']} to {m['to']}: {m['reason']}"
               for m in sp.report["rebalanced"]]
            + [f"no {n['to']} rows for {n['lang']!r}: {n['reason']}" for n in sp.report["not_rebalanced"]]
            + ([f"no dev rows for language(s) {single}: each has a single split group"]
               if (single := [l for l in sp.report["languages_without_dev"]
                              if l not in {n["lang"] for n in sp.report["not_rebalanced"]}]) else []),
            "survival_failures": ev.get("survival_failures", []),
            "leakage_hard": len(leak.hard), "rows_packed": idx["totals"]["examples"],
            "unverified": ev["unverified"], "false": ev["false"]}
