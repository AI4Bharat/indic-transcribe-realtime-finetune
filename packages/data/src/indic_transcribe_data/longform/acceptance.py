"""Turn segment metrics into a decision. v1 NEVER returns pass/warn for aligned long-form
segments: the best outcome is ``review`` (human audit), because bands are provisional and the
aligner's score calibration is unverified (D-6, calibration ruling)."""
from __future__ import annotations

from indic_transcribe_contracts import policy
from indic_transcribe_contracts.reason_codes import severity

from .boundary import Segment
from .types import LongformConfig

_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}
_SEV_DECISION = {"warn": "warn", "review": "review", "quarantine": "quarantine", "hard_fail": "fail"}


def worst_decision(decisions) -> str:
    return max(decisions, key=_RANK.__getitem__)


def decision_for_codes(codes, floor: str = "review") -> str:
    return worst_decision([floor] + [_SEV_DECISION[severity(c)] for c in codes])


def assess_segment(seg: Segment, cfg: LongformConfig, *, scored: bool = True, recording_gate: bool = False) -> tuple[str, list[str]]:
    """Return (decision, reason_codes) from alignment metrics only (text checks are added by the caller)."""
    codes: list[str] = []
    q_conf = False

    def add(c):
        if c not in codes:
            codes.append(c)

    if not scored or recording_gate or seg.conf < cfg.conf_quarantine:
        add("alignment_low_confidence")
        q_conf = True
    elif seg.conf < cfg.conf_review:
        add("alignment_low_confidence")
    if seg.bad_frac > cfg.bad_frac_review:
        add("alignment_low_confidence")
    if seg.coverage < cfg.coverage_review:
        add("alignment_low_coverage")
    if seg.unexplained_sec > cfg.unexplained_review_sec:
        add("alignment_low_coverage")
    if max(seg.prefix_unaligned_sec, seg.suffix_unaligned_sec) > cfg.edge_review_sec:
        add("alignment_low_coverage")
    d = seg.n_samples / policy.SAMPLE_RATE
    if d > policy.DURATION["hard_max_sec"]:
        add("duration_above_hard_max")
    if d < policy.DURATION["soft_min_sec"]:
        add("duration_below_soft_min")
    elif not (policy.DURATION["ideal_range_sec"][0] <= d <= policy.DURATION["ideal_range_sec"][1]):
        add("duration_outside_ideal")
    decision = decision_for_codes(codes)
    quarantine = (q_conf or seg.bad_frac > cfg.bad_frac_quarantine or seg.coverage < cfg.coverage_quarantine or
                  max(seg.prefix_unaligned_sec, seg.suffix_unaligned_sec) > cfg.edge_quarantine_sec or
                  seg.unexplained_sec > cfg.unexplained_quarantine_sec)
    if quarantine:
        decision = worst_decision([decision, "quarantine"])
    return decision, codes
