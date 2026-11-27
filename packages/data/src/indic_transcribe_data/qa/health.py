"""Advisory data-health score (D-15): display only; never used for PASS/FAIL. Per-row version of DESIGN 2.5 over the
domains that exist at T0/T1 (alignment/LID and dedup/leakage are corpus- or T2-level and absent in the front half)."""
from __future__ import annotations

import math

WEIGHTS = {"integrity": 20, "signal": 20, "speech": 15, "text": 20}
_DOMAIN = (("audio.decode", "integrity"), ("audio.nonfinite", "integrity"), ("audio.sample_rate", "integrity"),
           ("audio.channels", "integrity"), ("audio.duration", "integrity"), ("manifest.", "integrity"),
           ("audio.clipping", "signal"), ("signal.", "signal"), ("audio.bit_depth", "signal"), ("audio.bandwidth", "signal"),
           ("audio.source_sample_rate", "signal"), ("quality.", "signal"),
           ("speech.", "speech"), ("rate.", "speech"), ("text.", "text"), ("tokenizer.", "text"))


def _domain(cid: str) -> str | None:
    for pre, d in _DOMAIN:
        if cid.startswith(pre):
            return d
    return None


def _value(c: dict) -> float | None:
    s = c["status"]
    if s == "skip":
        return None
    if s == "pass":
        return 0.5 if str(c.get("detail", "")).startswith("ADVISORY") else 1.0
    return {"warn": 0.5, "review": 0.25, "fail": 0.0}[s]


def health_score(checks: list[dict]) -> float:
    by: dict[str, list[float]] = {}
    for c in checks:
        d, v = _domain(c["check_id"]), _value(c)
        if d is not None and v is not None:
            by.setdefault(d, []).append(v)
    num = den = 0.0
    for d, vals in by.items():
        score = math.exp(sum(math.log(max(v, 0.01)) for v in vals) / len(vals))
        num += WEIGHTS[d] * score
        den += WEIGHTS[d]
    h = 100.0 * num / den if den else 0.0
    if any(c["status"] == "fail" for c in checks):
        h = min(h, 49.0)
    elif any(c["status"] == "review" for c in checks):
        h = min(h, 84.0)
    return round(h, 2)
