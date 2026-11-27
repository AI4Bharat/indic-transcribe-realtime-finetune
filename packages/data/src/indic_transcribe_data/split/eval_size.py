"""D-26 evaluation-size adequacy per language x mode cell (dev and test)."""
from __future__ import annotations

from collections import defaultdict

TARGETS = {"target_utterances": 500, "target_hours": 3.0, "warn_below_utterances": 500, "warn_below_hours": 1.0,
           "claim_min_utterances": 100, "claim_min_minutes": 10.0}


def eval_adequacy(rows: list[dict], targets: dict | None = None) -> dict:
    t = {**TARGETS, **(targets or {})}
    cells: dict = defaultdict(lambda: {"utterances": 0, "hours": 0.0})
    for r in rows:
        if r["quality"]["decision"] not in ("pass", "warn"):
            continue
        sp = r["grouping"]["split"]
        if sp in ("dev", "test"):
            c = cells[(sp, r["language"]["target_lang"], r["output_mode"])]
            c["utterances"] += 1
            c["hours"] += r["audio"]["duration"] / 3600.0
    out = {}
    for (sp, lang, mode), c in sorted(cells.items()):
        if c["utterances"] < t["claim_min_utterances"] or c["hours"] * 60 < t["claim_min_minutes"]:
            status = "insufficient_evidence"
        elif c["utterances"] < t["warn_below_utterances"] or c["hours"] < t["warn_below_hours"]:
            status = "warn"
        else:
            status = "ok"
        out[f"{sp}|{lang}|{mode}"] = {**c, "hours": round(c["hours"], 6), "status": status}
    return {"schema": "itdb.eval-adequacy/v1", "targets": t, "cells": out}
