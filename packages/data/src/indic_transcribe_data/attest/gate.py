"""Gate attestation (``itdb.attestation/v1.0``): explicit invariants plus warning budgets, never a score.

Status semantics (contracts schema: PASS | FAIL | UNVERIFIED):
  FAIL        any invariant is False, or a warning budget is exceeded
  UNVERIFIED  no invariant is False but at least one could not be evidenced (this is the
              INSUFFICIENT_EVIDENCE state of the design docs; for example no tokenizer directory was given)
  PASS        every invariant true and every warning budget met
The health score is display-only (D-15) and plays no part. Per-invariant evidence is written beside the
attestation as ``attestation_evidence.json`` (the contract schema has no free-text field).
"""
from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from pathlib import Path

from indic_transcribe_contracts import (CONTRACTS_DEPENDENCY, check_target_text, prompt_schema_hash, validate,
                                        validate_canonical_row, validate_qa_sidecar)
from indic_transcribe_contracts import policy
from indic_transcribe_contracts.lockgen import lock_path
from indic_transcribe_contracts.modes import MODEL_MODES
from indic_transcribe_contracts.reason_codes import REASON_CODES
from indic_transcribe_contracts.schema_defs import INVARIANTS
from indic_transcribe_contracts.tokenizer_lock import tokenizer_hash, verify_tokenizer_dir

from ..pack.common import canonical_json, read_jsonl, sha256_file, sha256_text

# Default (verified-on-real-data) budgets; the strict profile (qa.budgets.profile: strict) tightens hard_clipping_warn to 0.01.
# Provisional budgets: fraction of training rows that may carry each warn-severity code (D-3/D-5 are
# provisional until calibrated). Unlisted warn codes use ``default``.
# Source-condition warnings (rate, telephony, bandwidth, levels) describe the corpus rather than defects, so their budgets are loose.
DEFAULT_BUDGETS = {"default": 0.10, "hard_clipping_warn": 0.05, "script_purity_warn": 0.05,
                   "duration_below_soft_min": 0.10, "duration_outside_ideal": 1.0, "rate_warn": 0.10,
                   "source_rate_warn": 0.50, "upsampled_telephony_warn": 0.50, "bandwidth_narrow_warn": 0.50,
                   "bit_depth_warn": 0.25, "snr_low_warn": 0.30, "audio_level_warn": 0.30, "audio_peak_warn": 0.25,
                   "dc_offset_warn": 0.10, "speech_ratio_low_warn": 0.15, "boundary_silence_warn": 0.30,
                   "text_join_control_removed": 0.25}


def _created_by() -> str:
    try:
        from importlib.metadata import version
        return f"indic-transcribe-data/{version('indic-transcribe-data')}"
    except Exception:  # noqa: BLE001
        return "indic-transcribe-data/1.0.0"


def _ev(value, detail=""):
    return {"value": value, "detail": detail}


def _errs_with(errors, *needles):
    return [e for e in errors if any(n in e for n in needles)]


def evaluate_invariants(rows, *, model, pack_index=None, readback=None, leakage=None, sidecars=None,
                        tokenizer_dir=None, nemo_rows=None, required_splits=("train", "dev")) -> dict:
    """invariant name -> {value: True|False|None, detail}. None = not evidenced."""
    train = [r for r in rows if r["quality"]["decision"] in ("pass", "warn")]
    ev: dict = {}

    bad = []
    for r in train:
        e = validate_canonical_row(r, model=model)
        if e:
            bad.append(f"{r.get('example_id')}: {e[0]}")
    sc_bad = [] if not sidecars else [s["example_id"] for s in sidecars
                                        if s.get("sidecar") and validate_qa_sidecar(s["sidecar"])]
    ev["schema_valid"] = _ev(not bad and not sc_bad, f"{len(bad)} invalid rows, {len(sc_bad)} invalid sidecars"
                             + (f"; first: {bad[0]}" if bad else ""))
    ids = Counter(r["example_id"] for r in rows)
    dup = [k for k, v in ids.items() if v > 1]
    ev["no_duplicate_ids"] = _ev(not dup, f"{len(dup)} duplicated example_id")

    if readback is None:
        for k in ("audio_present_and_decodable", "audio_finite_nonzero", "audio_16k_mono", "shard_counts_match"):
            ev[k] = _ev(None, "no read-back report supplied")
    else:
        errs = readback.errors
        ev["audio_present_and_decodable"] = _ev(not _errs_with(errs, "decode failure", "audio file missing", "unsafe"),
                                                 "full read-back decoded every member")
        ev["audio_finite_nonzero"] = _ev(not _errs_with(errs, "all-zero"), "int16 PCM is finite by construction; zero audio checked")
        ev["audio_16k_mono"] = _ev(not _errs_with(errs, "16 kHz mono"), "")
        counts = readback.counts
        n_train = len(train)
        counts_ok = all(v == n_train for k, v in counts.items() if k in ("flat", "nemo_tar", "shar", "oracle"))
        ev["shard_counts_match"] = _ev(readback.ok and counts_ok,
                                       f"counts {counts}, eligible rows {n_train}; read-back errors {len(errs)}")

    lo, hi = policy.DURATION["structural_min_sec"], policy.DURATION["hard_max_sec"]
    out = [r["example_id"] for r in train if not (lo <= r["audio"]["duration"] <= hi)]
    ev["duration_within_hard_bounds"] = _ev(not out, f"{len(out)} outside [{lo}, {hi}] s")

    tb, dg, sm, mt = [], [], [], []
    for r in train:
        if r["output_mode"] not in MODEL_MODES[model]:
            mt.append(r["example_id"])
        for mode, tgt in r["text"]["targets"].items():
            reasons = check_target_text(tgt["text"], r["language"]["target_lang"], mode,
                                        code_switch_allowed=True).reasons
            if model == "realtime":
                from indic_transcribe_contracts.realtime import check_realtime_text
                extra = check_realtime_text(tgt["text"], r["language"]["target_lang"]).reasons
                if set(extra) & {"latin_in_native_target", "symbol_needs_verbalisation", "annotation_markup",
                                 "punctuation_in_realtime_target", "unexpected_script_run"}:
                    sm.append(r["example_id"])
            if set(reasons) & {"empty_target", "banned_token", "unexpected_control_chars", "not_nfc"}:
                tb.append(r["example_id"])
            if "native_residual_digit" in reasons:
                dg.append(r["example_id"])
            if "script_purity_quarantine" in reasons:
                sm.append(r["example_id"])
        if validate("canonical_manifest_row", r, model=model) and any("script" in e for e in validate("canonical_manifest_row", r, model=model)):
            sm.append(r["example_id"])
    ev["targets_nonempty_no_banned_tokens"] = _ev(not tb, f"{len(set(tb))} rows")
    ev["native_digits_clean"] = _ev(not dg, f"{len(set(dg))} rows")
    ev["script_mode_consistent"] = _ev(not sm, f"{len(set(sm))} rows")
    nemo_bad = 0
    if nemo_rows is not None:
        from indic_transcribe_contracts import validate_nemo_row
        nemo_bad = sum(1 for n in nemo_rows if validate_nemo_row(n, model=model))
    ev["mode_tuples_valid"] = _ev(not mt and not nemo_bad, f"{len(mt)} rows with a mode unsupported by {model}; {nemo_bad} invalid NeMo rows")

    if tokenizer_dir is None:
        ev["tokenizer_fingerprint_matches"] = _ev(None, "no tokenizer directory supplied")
        ev["tokenizer_zero_unk"] = _ev(None, "no tokenizer directory supplied")
    else:
        probs = verify_tokenizer_dir(tokenizer_dir, model)
        ev["tokenizer_fingerprint_matches"] = _ev(not probs, "; ".join(probs[:3]))
        if probs:
            ev["tokenizer_zero_unk"] = _ev(None, "tokenizer files do not match the lock; encoding not attempted")
        else:
            if model == "realtime":
                from indic_transcribe_contracts import RealtimeTokenizerGate
                gate = RealtimeTokenizerGate(tokenizer_dir, model)
            else:
                from indic_transcribe_contracts import TokenizerGate
                gate = TokenizerGate(tokenizer_dir, model)
            fails = []
            for r in train:
                for mode, tgt in r["text"]["targets"].items():
                    res = gate.check(tgt["text"], r["language"]["target_lang"], mode)
                    if not res.ok:
                        fails.append(r["example_id"])
            ev["tokenizer_zero_unk"] = _ev(not fails, f"{len(set(fails))} rows fail encode/round-trip/unk")

    if leakage is None:
        ev["exact_dedup_cross_split"] = _ev(None, "no leakage report supplied")
        ev["no_split_leakage"] = _ev(None, "no leakage report supplied")
    else:
        ev["exact_dedup_cross_split"] = _ev(not leakage.exact_cross_split, f"{len(leakage.exact_cross_split)} exact cross-split matches")
        other = [v for v in leakage.hard if v["code"] != "exact_cross_split_duplicate"]
        ev["no_split_leakage"] = _ev(not other, f"{len(other)} hard leakage violations; "
                                     f"{len(leakage.violations) - len(leakage.hard)} review-level")
    incomplete = [r["example_id"] for r in train
                  if r["grouping"].get("split") not in ("train", "dev", "test")
                  or not r["grouping"].get("split_group_id") or not r["grouping"].get("duplicate_cluster_id")]
    per_split = Counter(r["grouping"].get("split") for r in train)
    empty = [s for s in required_splits if not per_split.get(s)]   # a dataset without train or dev rows cannot be trained on
    ev["split_metadata_complete"] = _ev(not incomplete and not empty, f"{len(incomplete)} rows without split/group/cluster; "
                                        + (f"required split(s) without rows: {empty}; " if empty else "")
                                        + "rows per split: " + ", ".join(f"{s} {per_split.get(s, 0)}" for s in ("train", "dev", "test")))
    ev["attestation_fresh"] = _ev(True, "hashes computed from the dataset on disk at creation time")
    missing = set(INVARIANTS) - set(ev)
    assert not missing, missing
    return ev


def warning_budgets(rows, budgets=None) -> dict:
    b = {**DEFAULT_BUDGETS, **(budgets or {})}
    train = [r for r in rows if r["quality"]["decision"] in ("pass", "warn")]
    n = max(len(train), 1)
    counts = Counter(c for r in train for c in r["quality"]["reason_codes"]
                     if REASON_CODES.get(c, {}).get("severity") == "warn")
    out = {}
    for code, c in sorted(counts.items()):
        budget = float(b.get(code, b["default"]))
        obs = c / n
        out[code] = {"budget": budget, "observed": round(obs, 6), "within": obs <= budget}
    return out


def _unique(values, what):
    vs = sorted({v for v in values if v})
    if not vs:
        raise ValueError(f"cannot attest without {what} (supply sidecars or pass it explicitly)")
    if len(vs) > 1:
        raise ValueError(f"inconsistent {what} across sidecars: {vs[:3]}")
    return vs[0]


def split_hashes(pack_dir, pack_index=None):
    pack_dir = Path(pack_dir)
    idx = pack_index or json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
    if idx.get("flat"):
        return {sp: v["sha256"] for sp, v in sorted(idx["flat"].items())}, "flat manifest file sha256"
    oracle = read_jsonl(pack_dir / "examples.jsonl")
    out = {}
    for sp in sorted({o["split"] for o in oracle}):
        out[sp] = sha256_text(canonical_json(sorted((o["example_id"], o["text"], o["pcm_sha256"]) for o in oracle if o["split"] == sp)))
    return out, "derived from examples.jsonl"


def artifact_closure(pack_dir) -> str:
    """SHA-256 over (relative path, size, sha256) of EVERY file under the pack directory (tars, SHAR, flat FLAC, manifests, index)."""
    pack_dir = Path(pack_dir)
    lines = []
    for p in sorted(pack_dir.rglob("*")):
        if p.is_file():
            lines.append(f"{p.relative_to(pack_dir).as_posix()}\t{p.stat().st_size}\t{sha256_file(p)}")
    return sha256_text("\n".join(lines))


def listed_files(pack_dir, idx=None) -> set[str]:
    """Relative paths of every file the pack index names: the two index files, flat manifests and the audio files their
    rows point at, NeMo-tar tars and manifests, SHAR cuts and recordings."""
    pack_dir = Path(pack_dir)
    idx = idx or json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
    out = {"pack_index.json", "examples.jsonl"}
    for v in idx.get("flat", {}).values():
        out.add(v["manifest"])
        if (pack_dir / v["manifest"]).is_file():
            out |= {f"flat/{r['audio_filepath']}" for r in read_jsonl(pack_dir / v["manifest"])}
    for fam in idx.get("families", {}).values():
        if "nemo_tar" in fam:
            d = fam["nemo_tar"]["dir"]
            shards = fam["nemo_tar"].get("shards")
            if shards is None and (pack_dir / d / "shards.json").is_file():      # index written before it repeated the shard table
                shards = json.loads((pack_dir / d / "shards.json").read_text(encoding="utf-8"))["shards"]
            out |= {f"{d}/{fam['nemo_tar']['manifest']}", f"{d}/{fam['nemo_tar']['shards_json']}"}
            for sh in shards or []:
                out |= {f"{d}/{sh['file']}", f"{d}/{sh['manifest']}"}
        if "shar" in fam:
            d = fam["shar"]["dir"]
            for sh in fam["shar"]["shards"]:
                out |= {f"{d}/{sh['cuts']}", f"{d}/{sh['recording']}"}
    return out


def unlisted_files(pack_dir, idx=None) -> list[str]:
    """Files under the pack directory that the pack index does not name (for example shards left by an earlier build).
    Anyone who globs the directory would train on them, so a pack that holds any is not the attested dataset."""
    pack_dir = Path(pack_dir)
    listed = listed_files(pack_dir, idx)
    return sorted(q for q in (p.relative_to(pack_dir).as_posix() for p in pack_dir.rglob("*") if p.is_file()) if q not in listed)


MIN_STRATUM_ROWS = 20   # below this a budget exceedance is insufficient evidence (recorded, not a FAIL)


def front_budget_entries(final_json: dict, min_rows: int = MIN_STRATUM_ROWS) -> tuple[dict, list]:
    """FINAL.json per-stratum budget evidence as attestation warning-budget entries (an exceedance in a stratum of at least
    ``min_rows`` rows fails the gate). Returns (entries, insufficient-evidence list)."""
    out, thin = {}, []
    for stratum, entry in sorted((final_json or {}).get("warning_budgets", {}).items()):
        rows = entry.get("rows", 0)
        for bucket, v in sorted(entry.items()):
            if isinstance(v, dict) and "budget" in v:
                exceeded = bool(v["exceeded"])
                if exceeded and rows < min_rows:
                    thin.append(f"{stratum}:{bucket} ({rows} rows)")   # recorded in the evidence file, not a budget entry
                    continue
                out[f"front:{stratum}:{bucket}"] = {"budget": float(v["budget"]), "observed": round(float(v["fraction"]), 6),
                                                    "within": not exceeded}
    return out, thin


TRANSLITERATION_DOC = "docs/data/realtime_text.md (section 'Latin words: supply a transliteration')"


def survival_messages(survival, judged: bool = True) -> list[str]:
    """One message per language (and one for all rows pooled) that lost more than the allowed share of its rows to
    quarantine. ``judged=True``: entries with enough rows to judge (the build FAILS). ``judged=False``: entries with
    fewer than ``min_rows`` rows (the attestation is UNVERIFIED: too few rows to call it either way)."""
    out = []
    if not survival:
        return out
    entries = sorted(survival["languages"].items()) + [("all languages pooled", survival["pooled"])]
    for name, e in entries:
        if not e["within"] and e["judged"] == judged:
            top = ", ".join(f"{t['code']} ({t['rows']} rows)" for t in e["top_reasons"][:3]) or "no reason codes recorded"
            few = "" if judged else f" This is fewer than {survival['min_rows']} rows (text.survival.min_rows), so the build is UNVERIFIED rather than failed."
            out.append(f"{name}: {e['quarantined']} of {e['rows']} rows ({e['rate']:.0%}) were quarantined, above the limit of "
                       f"{survival['max_quarantine_fraction']:.0%} (text.survival.max_quarantine_fraction).{few} Top reasons: {top}. "
                       f"The rows that are left are not representative of this corpus. Fix the transcripts (write numbers in "
                       f"words) or supply native-script text for the Latin words: see {TRANSLITERATION_DOC}.")
    return out


def audio_content_root(pack_dir) -> str:
    seen = {}
    for o in read_jsonl(Path(pack_dir) / "examples.jsonl"):
        seen[o["segment_id"]] = o["pcm_sha256"]
    return sha256_text("".join(f"{k}:{v}\n" for k, v in sorted(seen.items())))


def build_attestation(rows, pack_dir, *, model="flex", readback=None, leakage=None, sidecars=None,
                      tokenizer_dir=None, budgets=None, qa_config_hash=None, qa_code_commit=None,
                      created_at=None, feature_model_hashes=None, final_json=None, final_json_sha256=None,
                      export_profile="internal", export_check=None, nemo_status=None, formats=(),
                      required_splits=("train", "dev")) -> tuple[dict, dict]:
    pack_dir = Path(pack_dir)
    idx = json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
    sc_docs = [s["sidecar"] for s in (sidecars or []) if s.get("sidecar")]
    qa_hash = qa_config_hash or _unique([d["qa_config_hash"] for d in sc_docs], "qa_config_hash")
    qa_commit = qa_code_commit or _unique([d["qa_code_commit"] for d in sc_docs], "qa_code_commit")
    nemo_rows = []
    for v in idx.get("flat", {}).values():
        nemo_rows += read_jsonl(pack_dir / v["manifest"])
    ev = evaluate_invariants(rows, model=model, pack_index=idx, readback=readback, leakage=leakage, sidecars=sidecars,
                             tokenizer_dir=tokenizer_dir, nemo_rows=nemo_rows or None, required_splits=required_splits)
    if "nemo_tar" in formats:   # packed NeMo tars count as verified only after NeMo's own reader has read them
        c = ev["shard_counts_match"]
        if nemo_status != "passed":
            ev["shard_counts_match"] = _ev(False if nemo_status == "failed" else None,
                                           f"{c['detail']}; NeMo dataloader read-back: {nemo_status or 'not run'}")
        else:
            c["detail"] += "; NeMo dataloader read-back passed"
    extra = unlisted_files(pack_dir, idx)
    if extra:      # never attest a directory that holds more than the dataset
        ev["shard_counts_match"] = _ev(False, f"{ev['shard_counts_match']['detail']}; {len(extra)} file(s) in the pack "
                                       f"directory are not named by the pack index: {extra[:5]}")
    inv = {k: (v["value"] is True) for k, v in ev.items()}
    fb, thin_budgets = front_budget_entries(final_json)
    wb = {**warning_budgets(rows, budgets), **fb}
    false = [k for k, v in ev.items() if v["value"] is False]
    unknown = [k for k, v in ev.items() if v["value"] is None]
    over = [k for k, v in wb.items() if not v["within"]]
    max_tokens_unset = bool((final_json or {}).get("max_tokens_unset"))
    if max_tokens_unset:
        false.append("max_tokens_unset")
    export_bad = export_profile == "public" and not (export_check or {}).get("ok", False)
    survival = (final_json or {}).get("survival") if model == "realtime" else None
    survival_failures = survival_messages(survival)
    if model == "realtime" and (final_json or {}).get("normalizer_revision") is None:
        unknown.append("normalizer_revision")
    if model == "realtime" and survival is None:
        unknown.append("survival")   # a realtime front half always records it: without it the gate cannot pass
    survival_unjudged = survival_messages(survival, judged=False)
    if survival_failures:
        false.append("survival_below_threshold")
    elif survival_unjudged:
        unknown.append("survival_too_few_rows_to_judge")
    status = "FAIL" if (false or over or export_bad) else ("UNVERIFIED" if unknown else "PASS")
    sh, sh_how = split_hashes(pack_dir, idx)
    hs = [s["health_score"] for s in (sidecars or []) if s.get("health_score") is not None]
    att = {
        "schema_version": "itdb.attestation/v1.0", "contract_version": "itcontracts/1.0", "status": status,
        "model_family": model, "dataset_hash": idx["dataset_hash"], "split_manifest_hashes": sh,
        "audio_content_root": audio_content_root(pack_dir), "tokenizer_hash": tokenizer_hash(model),
        "model_prompt_schema_hash": prompt_schema_hash(model), "qa_config_hash": qa_hash, "qa_code_commit": qa_commit,
        "feature_model_hashes": feature_model_hashes or {}, "invariants": inv, "warning_budgets": wb,
        "created_at": created_at or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "created_by": _created_by(), "minimum_finetune_version": "0.1.0",
        "contracts_dependency": CONTRACTS_DEPENDENCY, "contracts_sha256": sha256_file(lock_path()),
    }
    att["pack_index_sha256"] = sha256_file(pack_dir / "pack_index.json")
    att["artifact_closure_sha256"] = artifact_closure(pack_dir)
    att["export_profile"] = export_profile
    if final_json_sha256:
        att["final_json_sha256"] = final_json_sha256
    if hs:
        att["health_score"] = {"value": round(sum(hs) / len(hs), 3), "advisory_only": True}
    if model == "realtime":
        if survival is not None:
            att["survival"] = survival
        for k in ("unk_rates", "transliterated_rows", "text_policy", "normalizer_revision", "transliteration_version",
                  "transliteration_provenance_sha256"):
            if (final_json or {}).get(k) is not None:
                att[k] = final_json[k]
    errs = validate("gate_attestation", att)
    if errs:
        raise ValueError(f"attestation does not validate: {errs[:3]}")
    evidence = {"schema": "itdb.attestation-evidence/v1", "status": status, "false": false, "unverified": unknown,
                "budgets_exceeded": over, "budgets_insufficient_evidence": thin_budgets, "max_tokens": (final_json or {}).get("max_tokens"), "export": {"profile": export_profile, **(export_check or {})},
                "nemo_readback": nemo_status or "not_run", "invariants": ev, "survival_failures": survival_failures, "survival_unjudged": survival_unjudged, "split_hash_basis": sh_how,
                "note": "UNVERIFIED = insufficient evidence; the data gate does not pass on it"}
    return att, evidence


def attested_input_cfgs(pack_dir) -> list[str]:
    """Names of the ``input_cfg`` files beside ``pack_dir`` that the pack index records (and :func:`verify_attestation` checks)."""
    pack_dir = Path(pack_dir)
    idx = json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
    return [i["file"] for _, i in sorted((idx.get("input_cfg") or {}).items()) if (pack_dir.parent / i["file"]).is_file()]


def write_attestation(out_dir, att, evidence) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(att, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out / "gate_attestation.json").write_text(text, encoding="utf-8")
    (out / "attestation_evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(out / "gate_attestation.json")


def verify_attestation(att: dict, pack_dir) -> list[str]:
    """Reason codes/messages if the attestation is not valid for ``pack_dir`` ([] = fresh and consistent)."""
    pack_dir = Path(pack_dir)
    errs = [f"schema: {e}" for e in validate("gate_attestation", att)]
    try:
        idx = json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
        if sha256_file(pack_dir / "examples.jsonl") != idx["examples_sha256"]:
            errs.append("attestation_stale: examples.jsonl changed")
        if att["dataset_hash"] != idx["dataset_hash"]:
            errs.append("attestation_stale: dataset_hash differs")
        sh, _ = split_hashes(pack_dir, idx)
        for sp, h in att["split_manifest_hashes"].items():
            if sh.get(sp) != h:
                errs.append(f"attestation_stale: split manifest {sp} differs")
        for sp, v in idx.get("flat", {}).items():
            if sha256_file(pack_dir / v["manifest"]) != v["sha256"]:
                errs.append(f"attestation_stale: flat/{sp} manifest bytes changed")
        if att.get("pack_index_sha256") and att["pack_index_sha256"] != sha256_file(pack_dir / "pack_index.json"):
            errs.append("attestation_stale: pack_index.json changed")
        if att.get("artifact_closure_sha256") and att["artifact_closure_sha256"] != artifact_closure(pack_dir):
            errs.append("attestation_stale: a packed artifact (tar/SHAR/FLAC/manifest) changed or was added/removed")
        if att["audio_content_root"] != audio_content_root(pack_dir):
            errs.append("attestation_stale: audio_content_root differs")
        extra = unlisted_files(pack_dir, idx)
        if extra:
            errs.append(f"unlisted_files: {len(extra)} file(s) under the pack directory are not named by pack_index.json "
                        f"(left by an earlier build, or added by hand): {extra[:5]}")
        # the input_cfg files live beside the pack; the index (bound above through pack_index_sha256) records their hashes.
        # An absent file is not an error (a pack may be copied without them); a different one is
        for fmt, info in sorted((idx.get("input_cfg") or {}).items()):
            p = pack_dir.parent / info["file"]
            if p.is_file() and sha256_file(p) != info["sha256"]:
                errs.append(f"attestation_stale: {info['file']} changed (its paths or sampling weights are not the attested ones)")
    except FileNotFoundError as exc:
        errs.append(f"attestation_stale: {exc.filename} missing")
    return errs
