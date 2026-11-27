"""Helpers for the record dicts that flow between stages."""
from __future__ import annotations

from indic_transcribe_contracts.reason_codes import severity

_RANK = {"warn": 1, "review": 2, "quarantine": 3, "hard_fail": 4}
_DECISION = {"warn": "warn", "review": "review", "quarantine": "quarantine", "hard_fail": "fail"}


def new_quality() -> dict:
    return {"decision": "pass", "reason_codes": []}


def add_reason(rec: dict, code: str, detail: str = "") -> None:
    q = rec.setdefault("quality", new_quality())
    if code not in q["reason_codes"]:
        q["reason_codes"].append(code)
        q["reason_codes"].sort()
    if detail:
        rec.setdefault("notes", {})[code] = detail
    q["decision"] = _at_least(decision_from(q["reason_codes"]), rec.get("decision_floor"))


_ORDER = ("pass", "warn", "review", "quarantine", "fail")


def _at_least(decision: str, floor) -> str:
    """Long-form segments never go below `review` (v1 has no auto-accept): the floor is set by LongformExpand."""
    return decision if not floor or _ORDER.index(decision) >= _ORDER.index(floor) else floor


def decision_from(codes) -> str:
    worst = 0
    for c in codes:
        worst = max(worst, _RANK[severity(c)])
    return "pass" if worst == 0 else _DECISION[{v: k for k, v in _RANK.items()}[worst]]


def rec_id(sha256_hex: str) -> str:
    return "rec-" + sha256_hex[:24]
