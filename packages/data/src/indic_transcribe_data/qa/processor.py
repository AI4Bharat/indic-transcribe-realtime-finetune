"""Stage 4: QualityGate. T0/T1 deterministic QA on the canonical FLAC the row actually points to."""
from __future__ import annotations

from pathlib import Path

import soundfile as sf

from ..records import add_reason
from ..runner.base import NoParams, Processor, ProcessResult, Reject
from .checks import CODE_BUCKET, run_qa
from .health import health_score


class QualityGate(Processor):
    name = "itdb.processors.QualityGate"
    kind = "map"
    version = "2"   # 2: decision flags opt-in (qa.decisions.enabled)
    Params = NoParams
    config_sections = ("qa", "audio")

    def asset_digests(self):
        return {"vad": f"{self.recipe.models.vad.backend}:{self.recipe.models.vad.aggressiveness}"}

    def process(self, rec: dict) -> ProcessResult:
        path = Path(self.run_dir) / rec["audio"]["uri"]
        a = rec["audio"]
        try:   # a row may be a segment (start_sample, num_samples) of a longer canonical FLAC
            pcm, sr = sf.read(str(path), dtype="int16", start=int(a["start_sample"]), frames=int(a["num_samples"]))
        except Exception as e:
            return ProcessResult(None, [Reject(rec["item_id"], self.stage_id, "audio_decode_failure",
                                               f"canonical audio unreadable: {str(e)[:80]}", rec["lang"], rec["source_id"],
                                               rec["source_record_id"])])
        if sr != 16000 or pcm.ndim != 1:
            code = "audio_wrong_sample_rate" if sr != 16000 else "audio_not_mono"
            return ProcessResult(None, [Reject(rec["item_id"], self.stage_id, code, "canonical audio violates 16 kHz mono",
                                               rec["lang"], rec["source_id"], rec["source_record_id"])])
        vad = self.recipe.models.vad
        out = run_qa(rec, pcm, self.recipe.qa, vad.backend, vad.aggressiveness)
        new = dict(rec)
        new["quality"] = {"decision": rec["quality"]["decision"], "reason_codes": list(rec["quality"]["reason_codes"])}
        new["notes"] = dict(rec.get("notes", {}))
        for code, detail in out["codes"].items():
            add_reason(new, code, detail)
        new["qa"] = {"checks": out["checks"], "metrics": out["metrics"],
                     "advisory_flags": out["advisory"], "health_score": health_score(out["checks"])}
        return ProcessResult(new, [])
