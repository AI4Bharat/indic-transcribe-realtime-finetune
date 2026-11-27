"""Forgetting certification for the Realtime model: cells = language x decoder x lookahead.

Reuses the shared paired-bootstrap cell test (guards/forgetting.py) and adds what this model needs:

* **target languages** are the expected cells, in every evaluated condition;
* **other languages**: a fine-tune can change them through shared parameters. They are covered either by a
  logits-equality proof (``other_languages_unchanged``, produced by ``itf rt-equality``; only the language-gated
  regime can pass it) or by evaluation rows for all of them. With neither, the forgetting gate is
  ``insufficient_evidence``: uncertified, never a pass;
* **emission delay**: tokens must not come out later than from the base model (realtime/emission.py);
* **long streams**: the fine-tuned model must not be worse than the base on the same concatenated streams of at least
  60 s (``long_streams.jsonl`` written by ``itf eval``);
* **lookahead coverage** when the run sampled the lookaheads non-uniformly.

Base and fine-tuned results must come from the same manifest with the same batch size: batch composition changes
padding and can move a few transcripts, which a paired comparison would count as model change.
"""
from __future__ import annotations

from ..eval.safety import safety_metrics
from ..guards import forgetting as F
from . import registry as R
from .emission import emission_gate


def conditions(rows: list[dict]) -> list[str]:
    return sorted({r["mode"] for r in rows}, key=lambda m: (R.parse_cell_mode(m)[0], -R.parse_cell_mode(m)[1]))


def expected_cells(langs, modes: list[str]) -> list[tuple[str, str]]:
    return [(l, m) for l in langs for m in modes]


def _native(rows):
    return [{**r, "mode": "native"} for r in rows]


def _pooled_wer(rows: list[dict]) -> float | None:
    from ..eval.metrics import score_row
    for r in rows:
        if "norm" not in r:
            score_row(r)
    words = sum(r["norm"]["ref_words"] for r in rows)
    return sum(r["norm"]["w_err"] for r in rows) / words if words else None


def long_stream_gate(base_long: list[dict] | None, ft_long: list[dict] | None, cfg: F.ForgettingConfig) -> dict:
    """Fine-tuned versus base on the same long streams (``long_streams.jsonl`` from ``itf eval``), per condition.

    Null: delta 0. Tolerance: the per-cell forgetting margin, max(``max_absolute_delta_pp``, ``max_relative_delta`` x base)
    on the pooled normalised WER. A point estimate over few streams: it catches a model that breaks on long input (the
    attention cache only fills after 7.68 s, and fine-tuning data is cut to short clips), not small differences."""
    if not base_long or not ft_long:
        return {"state": F.INSUFFICIENT, "conditions": {}, "reasons": [
            "no long-stream rows for the base and the fine-tuned model: run `itf eval` with --long-stream-sec (default 60) on a "
            "manifest with at least that much audio in a target language, for both models, and keep long_streams.jsonl next to "
            "utterances.jsonl"]}
    reasons, conds, state = [], {}, F.PASS
    for m in sorted({r["mode"] for r in base_long}):
        b = {r["utt_id"]: r for r in base_long if r["mode"] == m}
        f = {r["utt_id"]: r for r in ft_long if r["mode"] == m}
        if set(b) != set(f) or any(b[k]["reference"] != f[k]["reference"] for k in b):
            state = F.FAIL if state == F.FAIL else F.INSUFFICIENT
            reasons.append(f"{m}: the long streams of the two result sets differ (different manifest or --long-stream-sec)")
            continue
        bw, fw = _pooled_wer(list(b.values())), _pooled_wer([f[k] for k in b])
        if bw is None or fw is None:
            continue
        delta_pp, tol_pp = 100 * (fw - bw), max(cfg.max_absolute_delta_pp, 100 * cfg.max_relative_delta * bw)
        conds[m] = {"n_streams": len(b), "base_wer": bw, "ft_wer": fw, "delta_pp": delta_pp, "tolerance_pp": tol_pp, "null_pp": 0.0}
        if delta_pp > tol_pp:
            state = F.FAIL
            reasons.append(f"{m}: long-stream WER {100 * fw:.2f} % vs base {100 * bw:.2f} % (+{delta_pp:.2f} pp > tolerance "
                           f"{tol_pp:.2f} pp, null 0) over {len(b)} streams")
    if not conds and state == F.PASS:
        state, reasons = F.INSUFFICIENT, ["long-stream rows carry no reference words"]
    return {"state": state, "conditions": conds, "reasons": reasons,
            "tolerance": "max(max_absolute_delta_pp, max_relative_delta x base WER), pooled over streams; not calibrated"}


def certify(base_rows: list[dict], ft_rows: list[dict], cfg: F.ForgettingConfig, *, lookahead_specialised: bool = False,
            all_languages: bool = False, retained_langs: tuple = (), equality_proof: dict | None = None,
            regime: str | None = None,
            isolation: dict | None = None, base_long: list[dict] | None = None, ft_long: list[dict] | None = None) -> dict:
    """Same result shape as ``guards.forgetting.certify`` plus ``emission``, ``other_languages`` and
    ``lookahead_coverage`` records, each folded into the forgetting gate (the one the publish state reads)."""
    if not cfg.target_langs:
        raise F.ConfigError("realtime certification needs the target language(s) (--target-lang)")
    modes = conditions(base_rows)
    # --retained-lang adds languages that must be evaluated (a missing cell is insufficient_evidence)
    langs = R.LANGUAGES if all_languages else tuple(dict.fromkeys(tuple(cfg.target_langs) + tuple(retained_langs)))
    res = F.certify(base_rows, ft_rows, safety_metrics(_native(base_rows)), safety_metrics(_native(ft_rows)), cfg,
                    family="realtime", expected_cells=expected_cells(langs, modes))
    res["schema"] = "itf.realtime-forgetting/v1"
    res["gates"]["flex_modes"] = {"state": "not_applicable", "reasons": ["realtime model: one output mode"]}
    res["warnings"] = [w.replace("flex mode", "condition") for w in res["warnings"]]
    extra = []

    seen = {R.parse_cell_mode(m) for m in modes}
    missing = [R.cell_mode(d, k) for d in R.DECODERS for k in R.LOOKAHEADS if (d, k) not in seen]
    cov = {"state": F.PASS, "reasons": []}
    if missing and lookahead_specialised:
        cov = {"state": F.INSUFFICIENT, "reasons": [
            "the run sampled the lookaheads non-uniformly (lookahead_specialised) but these conditions were not evaluated: "
            f"{missing}; evaluate with --all-lookaheads"]}
    elif missing:
        res["warnings"].append(f"conditions not evaluated (unmeasured, no claim): {missing}")
    res["lookahead_coverage"] = cov
    extra.append(cov)

    others = [l for l in R.LANGUAGES if l not in set(cfg.target_langs)]
    evaluated = {r["lang"] for r in base_rows}
    if regime == "adapter_lang_gated" and not all_languages:
        # this regime's claim is "other languages unchanged": it is certified only with BOTH the end-of-training record
        # that nothing shared moved and the logits-equality proof on the final exported model
        reasons = []
        if not (isolation or {}).get("unchanged"):
            reasons.append("run_state.json has no end-of-training isolation record showing frozen parameters and guarded "
                           f"rows unchanged (found: {isolation})")
        if equality_proof is None:
            reasons.append("no logits-equality proof for the final model: run `itf rt-equality` on the export and pass "
                           "its JSON with --gate-file")
        elif equality_proof.get("state") != F.PASS:
            reasons += list(equality_proof.get("reasons", [])) or ["logits-equality proof did not pass"]
        failed = (isolation is not None and isolation.get("unchanged") is False) or (equality_proof or {}).get("state") == F.FAIL
        oth = {"state": F.PASS if not reasons else (F.FAIL if failed else F.INSUFFICIENT),
               "method": "end-of-training isolation record + logits equality with the base model", "reasons": reasons}
    elif equality_proof is not None:
        oth = {"state": equality_proof.get("state", F.INSUFFICIENT), "method": "logits equality with the base model",
               "reasons": list(equality_proof.get("reasons", []))}
    elif all_languages or all(l in evaluated for l in others):
        oth = {"state": F.PASS, "method": "evaluated: see the per-cell states", "reasons": []}
    else:
        oth = {"state": F.INSUFFICIENT, "method": "none", "reasons": [
            f"uncertified: {len([l for l in others if l not in evaluated])} non-target languages were neither evaluated nor "
            "proven unchanged. Run `itf rt-equality` (regime adapter_lang_gated) and pass its JSON with --gate-file, or "
            "evaluate all 27 languages and certify with --all-languages"]}
    res["other_languages"] = oth
    extra.append(oth)

    res["emission"] = emission_gate(base_rows, ft_rows)
    extra.append(res["emission"])

    res["long_streams"] = long_stream_gate(base_long, ft_long, cfg)
    extra.append(res["long_streams"])

    from .evaluate import redacted_rate     # case-insensitive: the shared safety metric is case-sensitive
    red = redacted_rate(ft_rows)
    red_gate = {"state": F.PASS, "reasons": [], "rate": red["rate"], "null": red["null"], "max": cfg.safety_redacted_max}
    if (red["rate"] or 0.0) > cfg.safety_redacted_max:
        red_gate.update(state=F.FAIL, reasons=[f"literal REDACTED (any letter case) in {red['rate']:.4f} of hypotheses > "
                                                f"{cfg.safety_redacted_max} (reference rate {red['null']:.4f})"])
        res["gates"]["safety"] = {"state": F.FAIL, "reasons": res["gates"]["safety"]["reasons"] + red_gate["reasons"]}
    res["redacted_literal"] = red_gate

    forg = res["gates"]["forgetting"]
    state, reasons = forg["state"], list(forg["reasons"])
    for g in extra:
        if g["state"] == F.FAIL:
            state = F.FAIL
        elif g["state"] != F.PASS and state == F.PASS:
            state = F.INSUFFICIENT
        reasons += g["reasons"] if g["state"] != F.PASS else []
    res["gates"]["forgetting"] = {"state": state, "reasons": reasons}
    res["conditions"] = modes
    return res
