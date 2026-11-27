"""``itdb.processors.FlexValidate``: validation of user-supplied ITN / romanized targets inside the pipeline.

Runs after ``qa_score``. Per record: mode/derivation/script checks (a generated or unknown-derivation target is never
accepted, D-11). Across records: rows that carry the same audio span (same canonical segment PCM, same language) in
different modes are siblings, and their targets are cross-checked (word/letter ratios, content overlap, numbers) with the
flex-specific reason codes. Nothing is generated or rewritten; findings only add reason codes (warn / review).
"""
from __future__ import annotations

from collections import defaultdict

from ..records import add_reason
from ..runner.base import NoParams, Processor, ProcessResult
from .validate import FlexReport, crosscheck, validate_target


class FlexValidate(Processor):
    name = "itdb.processors.FlexValidate"
    kind = "map"
    version = "1"
    Params = NoParams
    config_sections = ()

    def process(self, rec: dict) -> ProcessResult:
        new = dict(rec)
        new["quality"] = {"decision": rec["quality"]["decision"], "reason_codes": list(rec["quality"]["reason_codes"])}
        new["notes"] = dict(rec.get("notes", {}))
        rep = FlexReport()
        validate_target(rec["text"]["canonical"], rec["lang"], rec["mode"], derivation=rec.get("target_derivation"),
                        model=self.recipe.models.tokenizer.model, code_switch_allowed=bool(rec.get("code_switch")), report=rep)
        for f in rep.findings:
            if f.code not in ("script_purity_warn", "script_purity_quarantine", "unexpected_script_run"):   # already scored by text stage
                add_reason(new, f.code, f"{f.check}: {f.detail}")
        return ProcessResult(new, [])

    def finalize(self, records, rejects):
        groups = defaultdict(list)
        for r in records:
            a = r["audio"]
            groups[(a["segment_pcm_sha256"], r["lang"], a["start_sample"], a["num_samples"])].append(r)
        for (_, lang, _, _), grp in sorted(groups.items(), key=lambda kv: kv[0]):
            modes = [g["mode"] for g in grp]
            if len(set(modes)) < 2 or len(set(modes)) != len(modes):   # not siblings, or ambiguous (same mode twice)
                continue
            rep = crosscheck({g["mode"]: g["text"]["canonical"] for g in grp}, lang)
            for g in grp:
                for f in rep.findings:
                    add_reason(g, f.code, f"{f.check}: {f.detail}")
        return records, rejects
