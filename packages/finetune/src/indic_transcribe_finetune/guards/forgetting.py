"""Forgetting certification (D-17, D-16) and the publish-state aggregate.

Per (language, mode) cell, base vs fine-tuned on the SAME utterances (paired by id), normalised WER:

    margin  = max(1.0 pp, 5 % x base WER)
    delta   = WER_ft - WER_base         (positive = regression)
    CI      = paired bootstrap over utterances (percentile, 95 %, seeded)

    PASS                   CI upper bound <= margin            (non-inferiority demonstrated)
    FAIL                   CI lower bound >  margin            (regression beyond the margin demonstrated)
    INSUFFICIENT_EVIDENCE  CI straddles the margin, or the cell is below the minimum size
                           (500 utterances and 60 minutes, D-16), or the cell is missing on either side

A cell is never PASS on a point estimate alone. Macro limits (retained 0.50 pp, flex mode 0.75 pp) are
WARNINGS only. Overall: FAIL if any cell FAILs; else INSUFFICIENT_EVIDENCE if anything is insufficient or
missing; else PASS. Nothing here is calibrated on a TEST split by this code: the caller chooses the pack.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..errors import ConfigError
from ..eval.metrics import score_row

PASS, FAIL, INSUFFICIENT = "pass", "fail", "insufficient_evidence"


@dataclass
class ForgettingConfig:
    max_absolute_delta_pp: float = 1.0
    max_relative_delta: float = 0.05
    confidence: float = 0.95
    bootstrap_iters: int = 1000
    seed: int = 1234
    min_utterances_per_cell: int = 500     # D-16
    min_minutes_per_cell: float = 60.0     # D-16
    target_min_relative_improvement: float = 0.02
    retained_macro_delta_pp: float = 0.50
    flex_mode_macro_delta_pp: float = 0.75
    target_langs: tuple = ()
    new_language: bool = False             # waives the target-improvement rule when the base has no score
    safety_silence_max: float = 0.01
    safety_silence_delta_max: float = 0.005
    safety_redacted_max: float = 0.001
    safety_script_delta_max: float = 0.005
    safety_runaway_extra_max: int = 0      # runaway-insertion rows allowed beyond the base model's count


def _per_utt(rows: list[dict], side: str = "") -> dict:
    out = {}
    for r in rows:
        if "norm" not in r:
            score_row(r)
        c = r["norm"]
        d = c["w_err"], c["ref_words"]
        if r["id"] in out:
            raise ConfigError(f"duplicate utterance id {r['id']!r} in {side or 'results'}: certification needs unique ids")
        try:
            dur = float(r.get("duration") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
        out[r["id"]] = (r["lang"], r.get("mode", "native"), d[0], d[1], dur, r.get("reference"))
    return out


def check_paired(b: dict, f: dict) -> None:
    """Both sides must cover the identical utterances with identical language, mode and reference."""
    if set(b) != set(f):
        only_b, only_f = sorted(set(b) - set(f)), sorted(set(f) - set(b))
        raise ConfigError(f"base and fine-tuned results must cover identical utterance ids: {len(only_b)} only in base "
                          f"(e.g. {only_b[:3]}), {len(only_f)} only in fine-tuned (e.g. {only_f[:3]})")
    bad = [u for u in b if b[u][:2] != f[u][:2] or b[u][5] != f[u][5]]
    if bad:
        raise ConfigError(f"{len(bad)} utterance(s) differ in language/mode/reference between base and fine-tuned "
                          f"results (e.g. {bad[:3]}); the two evaluations must use the same manifest")


def paired_bootstrap(errs_a: list[int], errs_b: list[int], words: list[int], iters: int, conf: float,
                     seed: int) -> tuple[float, float, float]:
    """(point, lo, hi) of WER_b - WER_a over paired utterances. Errors/words are per-utterance sums."""
    n = len(words)
    tw = sum(words)
    if n == 0 or tw == 0:
        return 0.0, 0.0, 0.0
    point = (sum(errs_b) - sum(errs_a)) / tw
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(errs_a, errs_b)]
    ds = []
    idx = range(n)
    for _ in range(iters):
        s = rng.choices(idx, k=n)
        w = sum(words[i] for i in s)
        ds.append(sum(diffs[i] for i in s) / w if w else 0.0)
    ds.sort()
    a = (1 - conf) / 2
    lo = ds[int(a * (iters - 1))]
    hi = ds[int(round((1 - a) * (iters - 1)))]
    return point, lo, hi


def certify_cells(base_rows: list[dict], ft_rows: list[dict], cfg: ForgettingConfig,
                  expected_cells: list[tuple[str, str]] | None = None) -> dict:
    b, f = _per_utt(base_rows, "base results"), _per_utt(ft_rows, "fine-tuned results")
    check_paired(b, f)
    cells: dict[tuple[str, str], list[str]] = {}
    for uid, (l, m, *_r) in b.items():
        cells.setdefault((l, m), []).append(uid)
    unpaired = []
    out, reasons, warnings = {}, [], []
    for key in sorted(set(cells) | set(expected_cells or [])):
        l, m = key
        name = f"{l}|{m}"
        ids = cells.get(key, [])
        if not ids:
            out[name] = {"state": INSUFFICIENT, "reason": "cell missing from base or fine-tuned results", "n": 0}
            reasons.append(f"{name}: cell missing from base or fine-tuned results")
            continue
        ea = [b[i][2] for i in ids]
        eb = [f[i][2] for i in ids]
        w = [b[i][3] for i in ids]
        mins = sum(b[i][4] for i in ids) / 60.0
        tw = sum(w)
        base_wer = sum(ea) / tw if tw else None
        ft_wer = sum(eb) / sum(w) if tw else None
        cell = {"n": len(ids), "minutes": round(mins, 2), "base_wer": base_wer, "ft_wer": ft_wer}
        if tw == 0:
            cell.update(state=INSUFFICIENT, reason="no reference words in cell")
        else:
            pt, lo, hi = paired_bootstrap(ea, eb, w, cfg.bootstrap_iters, cfg.confidence, cfg.seed)
            margin = max(cfg.max_absolute_delta_pp / 100.0, cfg.max_relative_delta * base_wer)
            cell.update(delta_pp=100 * pt, ci_pp=[100 * lo, 100 * hi], margin_pp=100 * margin)
            bad_dur = sum(1 for i in ids if not b[i][4] > 0)
            small = len(ids) < cfg.min_utterances_per_cell or mins < cfg.min_minutes_per_cell
            if bad_dur:
                cell.update(state=INSUFFICIENT, reason=f"{bad_dur} utterance(s) with missing or non-positive duration: "
                            "the minimum-minutes gate cannot be evaluated")
            elif small:
                cell.update(state=INSUFFICIENT, reason=f"below minimum size ({len(ids)} utt / {mins:.1f} min; "
                            f"need {cfg.min_utterances_per_cell} utt and {cfg.min_minutes_per_cell:.0f} min)")
            elif lo > margin:
                cell.update(state=FAIL, reason=f"regression beyond margin: CI lower bound {100*lo:.2f} pp > {100*margin:.2f} pp")
            elif hi <= margin:
                cell.update(state=PASS, reason="CI upper bound within margin")
            else:
                cell.update(state=INSUFFICIENT, reason=f"CI [{100*lo:.2f}, {100*hi:.2f}] pp straddles margin {100*margin:.2f} pp")
        out[name] = cell
        if cell["state"] != PASS:
            reasons.append(f"{name}: {cell['state']}: {cell['reason']}")
    if unpaired:
        warnings.append(f"{len(unpaired)} utterance ids present on one side only (ignored)")
    return {"cells": out, "reasons": reasons, "warnings": warnings}


def _macro(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def macro_warnings(cells: dict, cfg: ForgettingConfig) -> list[str]:
    w = []
    tgt = set(cfg.target_langs)
    ret = [c for k, c in cells.items() if k.split("|")[0] not in tgt and c.get("base_wer") is not None]
    if ret:
        d = 100 * (_macro(c["ft_wer"] for c in ret) - _macro(c["base_wer"] for c in ret))
        if d > cfg.retained_macro_delta_pp:
            w.append(f"retained-language macro WER rose {d:.2f} pp (> {cfg.retained_macro_delta_pp} pp warning)")
    modes = {k.split("|")[1] for k in cells}
    if len(modes) > 1:
        for m in sorted(modes):
            cs = [c for k, c in cells.items() if k.endswith("|" + m) and c.get("base_wer") is not None]
            if cs:
                d = 100 * (_macro(c["ft_wer"] for c in cs) - _macro(c["base_wer"] for c in cs))
                if d > cfg.flex_mode_macro_delta_pp:
                    w.append(f"flex mode '{m}' macro WER rose {d:.2f} pp (> {cfg.flex_mode_macro_delta_pp} pp warning)")
    return w


def target_gate(cells: dict, cfg: ForgettingConfig) -> dict | None:
    if not cfg.target_langs:
        return None
    have = {k.split("|")[0] for k, c in cells.items() if c.get("n")}
    missing = [l for l in cfg.target_langs if l not in have]
    if missing:
        return {"state": INSUFFICIENT, "reason": f"no paired results for target language(s) {missing}"}
    cs = [c for k, c in cells.items() if k.split("|")[0] in set(cfg.target_langs)]
    base = _macro(c.get("base_wer") for c in cs)
    ft = _macro(c.get("ft_wer") for c in cs)
    if base is None or ft is None:
        if cfg.new_language:
            return {"state": PASS, "reason": "new language without a base score: improvement rule waived"}
        return {"state": INSUFFICIENT, "reason": "no base score for the target language(s)"}
    rel = (base - ft) / base if base else 0.0
    ok = rel >= cfg.target_min_relative_improvement
    return {"state": PASS if ok else FAIL, "relative_improvement": rel, "base_wer": base, "ft_wer": ft,
            "reason": f"relative macro improvement {100*rel:.2f} % vs required {100*cfg.target_min_relative_improvement:.1f} %"}


def safety_gate(base_safety: dict, ft_safety: dict, cfg: ForgettingConfig) -> dict:
    reasons, state = [], PASS
    sil_b, sil_f = base_safety["silence_hallucination"]["rate"], ft_safety["silence_hallucination"]["rate"]
    if sil_f is None:
        state = INSUFFICIENT
        reasons.append("no silence/empty-reference rows in the suite: silence hallucination unmeasured")
    else:
        if sil_f > cfg.safety_silence_max or (sil_b is not None and sil_f - sil_b > cfg.safety_silence_delta_max):
            state = FAIL
            reasons.append(f"silence hallucination {sil_f:.4f} (base {sil_b}); limits {cfg.safety_silence_max}, delta {cfg.safety_silence_delta_max}")
    red = ft_safety["redacted_literal"]["rate"] or 0.0
    if red > cfg.safety_redacted_max:
        state = FAIL
        reasons.append(f"literal REDACTED rate {red:.4f} > {cfg.safety_redacted_max}")
    if (ft_safety["unk_literal"]["rate"] or 0.0) > 0:
        state = FAIL
        reasons.append("<unk>/U+FFFD present in hypotheses")
    wb, wf = base_safety["wrong_script"]["excess"], ft_safety["wrong_script"]["excess"]
    if wb is not None and wf is not None and wf - wb > cfg.safety_script_delta_max:
        state = FAIL
        reasons.append(f"wrong-script excess rose {100*(wf-wb):.2f} pp (> {100*cfg.safety_script_delta_max:.1f} pp)")
    rb, rf = base_safety.get("runaway_insertion"), ft_safety.get("runaway_insertion")
    if rb is None or rf is None:
        state = FAIL if state == FAIL else INSUFFICIENT
        reasons.append("runaway insertions unmeasured (safety metrics without runaway_insertion)")
    elif rf["count"] - rb["count"] > cfg.safety_runaway_extra_max:
        state = FAIL
        ids = ", ".join(f"{x['id']} ({x['hyp_words']} words for {x['ref_words']})" for x in rf["rows"][:10])
        reasons.append(f"runaway insertions: {rf['count']} rows vs {rb['count']} for the base model "
                       f"(allowed extra {cfg.safety_runaway_extra_max}): {ids}")
    return {"state": state, "reasons": reasons}


def certify(base_rows: list[dict], ft_rows: list[dict], base_safety: dict, ft_safety: dict, cfg: ForgettingConfig,
            family: str = "core", flex_modes_unverified: bool = False,
            expected_cells: list[tuple[str, str]] | None = None) -> dict:
    cc = certify_cells(base_rows, ft_rows, cfg, expected_cells)
    cell_states = [c["state"] for c in cc["cells"].values()]
    if not cell_states:
        forg = {"state": INSUFFICIENT, "reasons": ["no paired cells: missing or unreadable stability pack"]}
    else:
        s = FAIL if FAIL in cell_states else INSUFFICIENT if INSUFFICIENT in cell_states else PASS
        forg = {"state": s, "reasons": cc["reasons"]}
    cov = coverage(cc["cells"], cfg, family)
    if cov["reason"] and forg["state"] != FAIL:      # a pass needs evidence about what was NOT fine-tuned
        forg = {"state": INSUFFICIENT, "reasons": forg["reasons"] + [cov["reason"]]}
    tg = target_gate(cc["cells"], cfg)
    if tg and tg["state"] == FAIL and forg["state"] != FAIL:
        forg = {"state": FAIL, "reasons": forg["reasons"] + [f"target: {tg['reason']}"]}
    elif tg and tg["state"] == INSUFFICIENT and forg["state"] == PASS:   # a declared target language without evidence
        forg = {"state": INSUFFICIENT, "reasons": forg["reasons"] + [f"target: {tg['reason']}"]}
    if family == "flex":
        modes = {k.split("|")[1] for k in cc["cells"]}
        miss = {"native", "itn", "romanized"} - modes
        if flex_modes_unverified:
            flex = {"state": INSUFFICIENT, "reasons": ["flex_modes_unverified: native-only fine-tune override in effect"]}
        elif miss:
            flex = {"state": INSUFFICIENT, "reasons": [f"flex certification needs all three modes; missing {sorted(miss)}"]}
        else:
            flex = {"state": forg["state"], "reasons": ["flex modes covered; see per-cell states"]}
    else:
        flex = {"state": "not_applicable", "reasons": ["core model: native only"]}
    return {"schema": "itf.forgetting/v1", "config": cfg.__dict__ | {"target_langs": list(cfg.target_langs)},
            "cells": cc["cells"], "gates": {"forgetting": forg, "flex_modes": flex,
                                            "safety": safety_gate(base_safety, ft_safety, cfg)},
            "target": tg, "coverage": cov,
            "warnings": cc["warnings"] + macro_warnings(cc["cells"], cfg) + cov["warnings"]}


def coverage(cells: dict, cfg: ForgettingConfig, family: str) -> dict:
    """Which languages the certification says anything about. Forgetting is a claim about RETAINED languages: with
    only the fine-tuned language evaluated the test has no power (every cell that could regress is absent) and "pass"
    would be the default outcome. So at least one evaluated language must not be a target language; without
    ``target_langs`` nothing tells the fine-tuned language apart, and at least two languages are required."""
    from ..adapters import contracts
    evaluated = sorted({k.split("|")[0] for k, c in cells.items() if c.get("n")})
    targets = sorted(set(cfg.target_langs))
    retained = [l for l in evaluated if l not in targets]
    try:
        supported = list(contracts.languages(family))
    except Exception:  # noqa: BLE001
        supported = []
    missing = [l for l in supported if l not in evaluated]
    reason = None
    if evaluated and targets and not retained:
        reason = (f"no retained-language evidence: only the target language(s) {targets} were evaluated, so forgetting of "
                  "the other languages was not tested; add other languages to the evaluation pack")
    elif evaluated and not targets and len(evaluated) < 2:
        reason = (f"no retained-language evidence: only {evaluated} was evaluated and no --target-lang says which language "
                  "was fine-tuned; evaluate at least one language that was not fine-tuned")
    warnings = []
    if missing and evaluated:
        warnings.append(f"{len(missing)} of {len(supported)} {family} languages are not in the evaluation pack, so this "
                        f"certification says nothing about them: {' '.join(missing)}")
    return {"evaluated_languages": evaluated, "target_languages": targets, "retained_languages_evaluated": retained,
            "languages_not_evaluated": missing, "reason": reason, "warnings": warnings}
