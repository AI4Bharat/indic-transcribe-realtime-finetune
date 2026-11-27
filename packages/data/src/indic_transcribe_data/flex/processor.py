"""Flex validation processor: canonical rows in, canonical rows out with merged quality (no new formats).

Protocol (until WP2 publishes docs/data/interfaces.md): ``name`` + ``process(rows) -> Iterator[dict]``. Rows that fail
the canonical JSON Schema are not emitted; they are collected in ``rejects`` with the errors (hard fail, D-10).
"""
from __future__ import annotations

import json
from typing import Iterable, Iterator, Optional

from indic_transcribe_contracts.reason_codes import severity
from indic_transcribe_contracts.validators import schema_errors

from .validate import FlexReport, validate_targets

_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}
_SEV = {"warn": "warn", "review": "review", "quarantine": "quarantine", "hard_fail": "fail"}


class FlexValidationProcessor:
    name = "itdb.processors.flex.validate_targets"

    def __init__(self, model: str = "flex", verbalizer=None):
        self.model, self.verbalizer = model, verbalizer
        self.reports: dict[str, FlexReport] = {}
        self.rejects: list[tuple[dict, list]] = []

    def process(self, rows: Iterable[dict]) -> Iterator[dict]:
        for row in rows:
            out = self.validate_row(row)
            if out is not None:
                yield out

    def validate_row(self, row: dict) -> Optional[dict]:
        errs = schema_errors("canonical_manifest_row", row)
        if errs:
            self.rejects.append((row, errs))
            return None
        lang = row["language"]["target_lang"]
        rep = validate_targets(lang, row["text"]["targets"], model=self.model, verbalizer=self.verbalizer,
                               code_switch_allowed=False)
        self.reports[row["example_id"]] = rep
        out = json.loads(json.dumps(row))
        q = out["quality"]
        codes = sorted(set(q["reason_codes"]) | set(rep.codes))
        decision = q["decision"]
        for c in rep.codes:
            d = _SEV[severity(c)]
            if _RANK[d] > _RANK[decision]:
                decision = d
        if codes and decision == "pass":
            decision = "warn"
        q["reason_codes"], q["decision"] = codes, decision
        return out

