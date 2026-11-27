"""Final stage: assemble the `final/` interface (docs/data/interfaces.md): canonical rows, quarantine, rejects, QA sidecars,
edit traces, FINAL.json with warning budgets. Every row is validated against the contract before it is written."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow as pa

from indic_transcribe_contracts import validate_qa_sidecar
from indic_transcribe_contracts.reason_codes import REASON_CODES
from indic_transcribe_contracts.tokenizer_lock import tokenizer_hash
from indic_transcribe_contracts.validators import validate_canonical_row

from .. import __version__
from ..records import decision_from
from ..runner import pq
from ..runner import revision as _rev
from ..runner.revision import code_revision
from ..runner.base import NoParams, Processor
from ..util import atomic_write_text, canonical_json, sha256_file, sha256_json, sha256_text
from .checks import CODE_BUCKET, PROPOSED_CODES

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,255}$")

ROW_SCHEMA = pa.schema([
    ("example_id", pa.string()), ("segment_id", pa.string()), ("recording_id", pa.string()), ("output_mode", pa.string()),
    ("lang", pa.string()), ("script", pa.string()), ("duration", pa.float64()), ("decision", pa.string()),
    ("reason_codes", pa.list_(pa.string())), ("source_id", pa.string()), ("speaker_id", pa.string()),
    ("document_id", pa.string()), ("canonical_pcm_sha256", pa.string()), ("segment_pcm_sha256", pa.string()),
    ("predither_pcm_sha256", pa.string()),
    ("audio_uri", pa.string()), ("start_sample", pa.int64()), ("num_samples", pa.int64()), ("text", pa.string()),
    ("row_json", pa.string())])
SIDECAR_SCHEMA = pa.schema([
    ("segment_id", pa.string()), ("example_id", pa.string()), ("decision", pa.string()), ("health_score", pa.float64()),
    ("sidecar_json", pa.string()), ("rms_dbfs", pa.float64()), ("peak_dbfs", pa.float64()), ("lufs", pa.float64()),
    ("dc_offset", pa.float64()), ("clip_fraction_hard", pa.float64()), ("clip_fraction_near", pa.float64()),
    ("snr_wada_db", pa.float64()), ("speech_ratio", pa.float64()), ("leading_silence_sec", pa.float64()),
    ("trailing_silence_sec", pa.float64()), ("bandwidth_hz", pa.float64()), ("chars_per_sec", pa.float64()),
    ("words_per_sec", pa.float64()), ("tokens_per_sec", pa.float64()), ("script_purity", pa.float64()),
    ("n_unk", pa.int64()), ("n_tokens", pa.int64()), ("advisory_flags", pa.list_(pa.string())), ("stratum", pa.string())])
TRACE_SCHEMA = pa.schema([("edit_trace_ref", pa.string()), ("example_id", pa.string()), ("profile", pa.string()),
                          ("normalizer_revision", pa.string()), ("ops_json", pa.string())])


def contract_errors(row: dict, model: str) -> list[str]:
    return validate_canonical_row(row, model=model)


def _safe_id(v, prefix):
    if v is None:
        return None
    return v if _ID_RE.match(v) else f"{prefix}-{sha256_text(v)[:16]}"


def build_row(rec: dict, stage_fp: str, fingerprint_extra: str = "") -> dict:
    row = {
        "schema_version": "itdb.canonical/v1.0", "contract_version": "itcontracts/1.0",
        "segment_id": rec["segment_id"], "recording_id": rec["recording_id"], "example_id": rec["example_id"],
        "source": {"source_id": rec["source_id"], "license_id": rec["license_id"],
                   "redistribution_allowed": bool(rec["redistribution_allowed"]),
                   "source_record_id": "srec-" + sha256_text(f"{rec['source_id']}:{rec['source_record_id']}")[:20]},
        "audio": rec["audio"], "language": rec["language"], "text": rec["text"], "task": "asr", "output_mode": rec["mode"],
        "label": {"kind": "human", "reviewed": False},
        "quality": {"decision": rec["quality"]["decision"], "reason_codes": rec["quality"]["reason_codes"]},
        "grouping": {"duplicate_cluster_id": "dup-" + rec["segment_id"][4:], "split_group_id": "grp-" + rec["recording_id"][4:],
                     "split": "train"},
    }
    for k, pre in (("speaker_id", "spk"), ("document_id", "doc")):
        v = _safe_id(rec.get(k), pre)
        if v:
            row["source"][k] = v
    row["text"] = dict(rec["text"])
    tgt = row["text"]["targets"][rec["mode"]]
    tgt["quality"] = "review" if row["quality"]["decision"] == "review" else (
        "unverified" if row["quality"]["decision"] in ("quarantine", "fail") else "verified")
    if rec.get("alignment"):   # long-form segments carry the aligner's confidence and coverage (schema fields)
        row["quality"].update(rec["alignment"])
    body_hash = sha256_json(row)
    row["provenance"] = {"provenance_ref": "prov-" + rec["example_id"][4:24], "stage_fingerprint": stage_fp,
                         "final_fingerprint": sha256_json({"stage": stage_fp, "row": body_hash}),
                         "created_by": f"indic-transcribe-data/{__version__}", "contract_version": "itcontracts/1.0",
                         "minimum_finetune_version": "1.0.0"}
    return row


def build_sidecar(rec: dict, row: dict, qa_config_hash: str, code_commit: str) -> dict:
    checks = rec["qa"]["checks"]
    codes = sorted(set(row["quality"]["reason_codes"]) | {c["reason_code"] for c in checks if "reason_code" in c})
    return {"schema_version": "itdb.qa/v1.0", "contract_version": "itcontracts/1.0", "segment_id": rec["segment_id"],
            "qa_config_hash": qa_config_hash, "qa_code_commit": code_commit, "checks": checks,
            "decision": row["quality"]["decision"], "reason_codes": codes,
            "health_score": {"advisory_only": True, "value": rec["qa"]["health_score"]},
            "learned_metrics": {"calibrated": False, "metrics": {}}}


def _bucket_flags(rec: dict) -> set[str]:
    out = set()
    for c in rec["quality"]["reason_codes"]:
        if c in CODE_BUCKET:
            out.add(CODE_BUCKET[c])
    for f in rec["qa"]["advisory_flags"]:
        out.add(PROPOSED_CODES[f][1])
    if out & {"clipping", "audio_quality_any"}:
        out.add("audio_quality_any")
    return out


def _survival_entry(rows: int, quarantined: int, codes: dict, sv) -> dict:
    """`within` is the plain comparison with the threshold; `judged` says whether there were enough rows for it to FAIL the
    build. Unjudged and not within -> the attestation is UNVERIFIED (attest/gate.py)."""
    rate = quarantined / rows if rows else 0.0
    top = sorted(codes.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return {"rows": rows, "quarantined": quarantined, "rate": rate, "judged": rows >= sv.min_rows,
            "within": rate <= sv.max_quarantine_fraction, "top_reasons": [{"code": c, "rows": n} for c, n in top]}


def text_gate_summary(records, recipe) -> dict:
    """Realtime: per-language <unk> rates of the text gate (measured after normalisation on every row that reached the text
    stage), the survival table (share of each language's rows that ended in quarantine, with the top reason codes) and the
    number of packed-eligible rows whose target is a user-supplied transliteration."""
    sv = recipe.text.survival
    per: dict[str, dict] = {}
    translit = zw_deleted = ctc_warned = 0
    for rec in records:
        zw_deleted += 1 if any(o.get("rule") == "zwnj_deleted" for o in (rec.get("edit_trace") or {}).get("ops", [])) else 0
        ctc_warned += 1 if "ctc_infeasible_warn" in rec["quality"]["reason_codes"] else 0
        p = per.setdefault(rec["lang"], {"rows": 0, "rows_with_unk": 0, "tokens": 0, "unk_tokens": 0, "quarantined": 0, "codes": {}})
        tm = rec.get("text_metrics", {})
        p["rows"] += 1
        p["rows_with_unk"] += 1 if tm.get("n_unk", 0) else 0
        p["tokens"] += tm.get("n_tokens", 0)
        p["unk_tokens"] += tm.get("n_unk", 0)
        dec = rec["quality"]["decision"]
        translit += 1 if rec.get("text_origin") and dec in ("pass", "warn") else 0
        if dec in ("quarantine", "fail"):
            p["quarantined"] += 1
            for c in rec["quality"]["reason_codes"]:
                if REASON_CODES[c]["severity"] in ("quarantine", "hard_fail"):
                    p["codes"][c] = p["codes"].get(c, 0) + 1
    unk, langs = {}, {}
    for lang in sorted(per):
        p = per[lang]
        unk[lang] = {"rows": p["rows"], "rows_with_unk": p["rows_with_unk"], "row_rate": round(p["rows_with_unk"] / p["rows"], 6),
                     "tokens": p["tokens"], "unk_tokens": p["unk_tokens"],
                     "token_rate": round(p["unk_tokens"] / p["tokens"], 6) if p["tokens"] else 0.0}
        langs[lang] = _survival_entry(p["rows"], p["quarantined"], p["codes"], sv)
    pooled_codes: dict[str, int] = {}
    for p in per.values():
        for c, n in p["codes"].items():
            pooled_codes[c] = pooled_codes.get(c, 0) + n
    pooled = _survival_entry(sum(p["rows"] for p in per.values()), sum(p["quarantined"] for p in per.values()), pooled_codes, sv)
    from ..text.realtime import REALTIME_NORMALIZER_REVISION
    from ..text.translit import command_provenance_digest
    cmd = recipe.text.transliteration.command
    return {"unk_rates": unk, "transliterated_rows": translit, "normalizer_revision": REALTIME_NORMALIZER_REVISION,
            "transliteration_version": recipe.text.transliteration.version or "",
            "transliteration_provenance_sha256": command_provenance_digest(cmd) if cmd else "",
            "text_policy": {"zwnj": recipe.text.zwnj, "ctc_infeasible": recipe.text.ctc_infeasible,
                            "zwnj_deleted_rows": zw_deleted, "ctc_infeasible_warned_rows": ctc_warned},
            "survival": {"max_quarantine_fraction": sv.max_quarantine_fraction, "min_rows": sv.min_rows, "languages": langs,
                         "pooled": pooled}}


class Finalize(Processor):
    name = "itdb.processors.Finalize"
    kind = "reduce"
    version = "2"   # 2: predither_pcm_sha256 column; budget_exceeded fields; code revision from build
    Params = NoParams
    config_sections = ("qa", "text")   # text.survival / text.max_tokens are written into FINAL.json
    output_dir = "final"

    def asset_digests(self):
        return {"tokenizer_hash": tokenizer_hash(self.recipe.models.tokenizer.model)}

    def reduce(self, records, rejects_by_stage, out_dir):
        recipe, out_dir = self.recipe, Path(out_dir)
        model = recipe.models.tokenizer.model
        idx = [p.id for p in recipe.processors].index(self.stage_id)
        prev = recipe.processors[idx - 1]
        from ..config import resolve_processor
        prev_cls = resolve_processor(prev.target)
        prev_dir = Path(self.run_dir) / (prev_cls.output_dir or f"stages/{idx:02d}_{prev.id}")
        stage_fp = json.loads((prev_dir / "_SUCCESS.json").read_text())["stage_key"]
        qa_hash = sha256_json({"qa": recipe.qa.model_dump(mode="json"), "audio": recipe.audio.model_dump(mode="json")})
        code_rev = code_revision(recipe, type(self))
        commit = sha256_text(code_rev)[:40]
        canon, quar, sides, traces = [], [], [], []
        strata: dict[str, dict] = {}
        for rec in sorted(records, key=lambda r: r["example_id"]):
            row = build_row(rec, stage_fp)
            errs = contract_errors(row, model)
            if errs:
                raise AssertionError(f"{rec['example_id']}: canonical row violates contract: {errs[:3]}")
            side = build_sidecar(rec, row, qa_hash, commit)
            serr = validate_qa_sidecar(side)
            if serr:
                raise AssertionError(f"{rec['example_id']}: QA sidecar violates contract: {serr[:3]}")
            dec = row["quality"]["decision"]
            tgt = row["text"]["targets"][rec["mode"]]["text"]
            flat = {"example_id": rec["example_id"], "segment_id": rec["segment_id"], "recording_id": rec["recording_id"],
                    "output_mode": rec["mode"], "lang": rec["lang"], "script": row["language"]["script"],
                    "duration": row["audio"]["duration"], "decision": dec, "reason_codes": row["quality"]["reason_codes"],
                    "source_id": rec["source_id"], "speaker_id": row["source"].get("speaker_id"),
                    "document_id": row["source"].get("document_id"),
                    "canonical_pcm_sha256": row["audio"]["canonical_pcm_sha256"],
                    "segment_pcm_sha256": row["audio"]["segment_pcm_sha256"],
                    "predither_pcm_sha256": (rec.get("audio_extra") or {}).get("predither_pcm_sha256"), "audio_uri": row["audio"]["uri"],
                    "start_sample": row["audio"]["start_sample"], "num_samples": row["audio"]["num_samples"],
                    "text": tgt, "row_json": canonical_json(row)}
            (canon if dec in ("pass", "warn", "review") else quar).append(flat)
            m = rec["qa"]["metrics"]
            stratum = f"{rec['lang']}|{rec['mode']}|{rec['source_id']}"
            sides.append({"segment_id": rec["segment_id"], "example_id": rec["example_id"], "decision": dec,
                          "health_score": rec["qa"]["health_score"], "sidecar_json": canonical_json(side),
                          "rms_dbfs": m.get("active_rms_dbfs"), "peak_dbfs": m.get("peak_dbfs"), "lufs": m.get("lufs"),
                          "dc_offset": m.get("dc_offset"), "clip_fraction_hard": m.get("hard_clip_fraction"),
                          "clip_fraction_near": m.get("near_clip_fraction"), "snr_wada_db": m.get("snr_wada_db"),
                          "speech_ratio": m.get("speech_ratio"), "leading_silence_sec": m.get("leading_silence_sec"),
                          "trailing_silence_sec": m.get("trailing_silence_sec"), "bandwidth_hz": m.get("bandwidth_hz"),
                          "chars_per_sec": m.get("chars_per_sec"), "words_per_sec": m.get("words_per_sec"),
                          "tokens_per_sec": m.get("tokens_per_sec"), "script_purity": m.get("script_purity"),
                          "n_unk": m.get("n_unk"), "n_tokens": m.get("n_tokens"),
                          "advisory_flags": rec["qa"]["advisory_flags"], "stratum": stratum})
            et = rec["edit_trace"]
            traces.append({"edit_trace_ref": et["ref"], "example_id": rec["example_id"], "profile": et["profile"],
                           "normalizer_revision": rec["text"]["normalizer_revision"], "ops_json": canonical_json(et["ops"])})
            s = strata.setdefault(stratum, {"rows": 0, "hits": {}, "health": 0.0})
            s["rows"] += 1
            s["health"] += rec["qa"]["health_score"]
            # realtime: a quarantined row is out of the dataset and is governed by the survival gate (text.survival); counting its
            # script-purity flag against a warning budget too would fail a corpus with a few percent of Latin rows twice over
            for b in (() if model == "realtime" and dec in ("quarantine", "fail") else _bucket_flags(rec)):
                s["hits"][b] = s["hits"].get(b, 0) + 1
        rejects = [r for st in sorted(rejects_by_stage) for r in rejects_by_stage[st]]
        rejects.sort(key=lambda r: (r["item_id"], r["stage"], r["reason_code"], r["detail"]))
        pq.write_rows(canon, ROW_SCHEMA, out_dir / "canonical.parquet")
        pq.write_rows(quar, ROW_SCHEMA, out_dir / "quarantine.parquet")
        pq.write_rows(rejects, pq.REJECT_SCHEMA, out_dir / "rejects.parquet")
        pq.write_rows(sides, SIDECAR_SCHEMA, out_dir / "qa_sidecar.parquet")
        pq.write_rows(traces, TRACE_SCHEMA, out_dir / "edit_traces.parquet")
        budgets, exceedances = {}, []
        for k in sorted(strata):
            s = strata[k]
            entry = {"rows": s["rows"]}
            for b, bud in sorted(recipe.qa.effective_warning_budgets().items()):
                n = s["hits"].get(b, 0)
                entry[b] = {"flagged": n, "fraction": n / s["rows"], "budget": bud, "exceeded": n / s["rows"] > bud}
            budgets[k] = entry
            for b in sorted(recipe.qa.effective_warning_budgets()):
                if entry[b]["exceeded"]:
                    exceedances.append({"stratum": k, "check": b, "rows": s["rows"], "flagged": entry[b]["flagged"],
                                        "fraction": entry[b]["fraction"], "budget": entry[b]["budget"]})
        text_gate = text_gate_summary(records, recipe) if model == "realtime" else {}
        hard = [r for r in rejects if r["severity"] == "hard_fail"]
        qcodes: dict[str, int] = {}
        for r in quar:
            for c in r["reason_codes"]:
                qcodes[c] = qcodes.get(c, 0) + 1
        n_all = len(canon) + len(quar)
        final = {"schema_version": "itdb.rundir/v1", "contract_version": "itcontracts/1.0",
                 "status": "HAS_HARD_FAILS" if hard else "OK",
                 "counts": {"canonical": len(canon), "quarantine": len(quar), "rejects": len(rejects),
                            "hard_fail_rejects": len(hard)},
                 "files": {n: sha256_file(out_dir / n) for n in ("canonical.parquet", "quarantine.parquet", "rejects.parquet",
                                                                 "qa_sidecar.parquet", "edit_traces.parquet")},
                 "tokenizer": {"model": model, "tokenizer_hash": tokenizer_hash(model)},
                 "qa_config_hash": qa_hash, "recipe_hash": recipe.recipe_hash(),
                 "code_revision": code_rev, "contracts_lock_sha256": _rev.contracts_lock_sha256(), "git_commit": _rev.git_commit(),
                 # front-half warning budgets: ANY exceedance means the back-half gate must FAIL (docs/data/interfaces.md)
                 "max_tokens": recipe.text.max_tokens, "max_tokens_unset": recipe.text.max_tokens is None,
                 "budget_exceeded": bool(exceedances), "budget_exceedances": exceedances,
                 "stage_fingerprint": stage_fp, "quarantine_reason_counts": dict(sorted(qcodes.items())),
                 "warning_budgets": budgets, **text_gate,
                 "health": {"mean": round(sum(s["health"] for s in strata.values()) / n_all, 2) if n_all else None,
                            "advisory_only": True, "display_reference": recipe.qa.health_display_reference}}
        atomic_write_text(out_dir / "FINAL.json", json.dumps(final, sort_keys=True, indent=1, ensure_ascii=False))
        return {"status": final["status"], "budget_exceeded": bool(exceedances), "canonical": len(canon), "quarantine": len(quar), "rejects": len(rejects)}
