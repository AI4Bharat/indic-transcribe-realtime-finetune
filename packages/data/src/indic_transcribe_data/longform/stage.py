"""``itdb.processors.LongformExpand``: the 1 -> N stage that turns one canonical long recording plus its full transcript
into aligned segment records, inside the normal ``itdb run`` pipeline.

Sits after ``audio_canonicalize`` and before ``text_normalize`` for sources with ``input_type: long_form``. Short
records pass through untouched. Aligners are never bundled (D-6): register one with :func:`register_aligner` (Python)
or the ``itdb.aligners`` entry-point group (a zero-argument callable returning an aligner or a list of them); the
recipe names it by ``aligner_id``. An unregistered aligner is a hard-fail reject (``alignment_unregistered_aligner``).
Segments are never auto-accepted: the decision floor is ``review`` (``quarantine`` when the alignment is poor).
"""
from __future__ import annotations

import statistics
import unicodedata
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict

from indic_transcribe_contracts import policy

from ..records import add_reason
from ..runner.base import Processor, ProcessResult, Reject
from ..util import sha256_bytes, sha256_text
from .acceptance import assess_segment
from .aligners import AlignerRegistry
from .boundary import Unsegmentable, build_segments, optimise_cuts
from .ctc import AlignmentInfeasible
from .transcript import Transcript
from .types import LongformConfig, LongformError, UnregisteredAlignerError

REGISTRY = AlignerRegistry()
_EP_LOADED = False


def register_aligner(aligner):
    """Register an aligner for recipe use (needs aligner_id, model_digest, license_id, score_calibration_id, languages)."""
    return REGISTRY.register(aligner)


def _load_entry_points() -> None:
    global _EP_LOADED
    if _EP_LOADED:
        return
    _EP_LOADED = True
    for ep in entry_points(group="itdb.aligners"):
        got = ep.load()()
        for a in (got if isinstance(got, (list, tuple)) else [got]):
            if a.info.aligner_id not in REGISTRY.ids():
                REGISTRY.register(a)


class LongformParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    aligner_id: str
    config: dict[str, Any] = {}    # LongformConfig field overrides (never automatic_acceptance)


class LongformExpand(Processor):
    name = "itdb.processors.LongformExpand"
    kind = "map"
    version = "1"
    Params = LongformParams
    config_sections = ()

    def setup_worker(self):
        _load_entry_points()
        self.cfg = LongformConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in self.params.config.items()})

    def asset_digests(self):
        _load_entry_points()
        out = {"config": sha256_text(repr(sorted(self.params.config.items())))}
        for lang in {s.language for s in self.recipe.sources if s.input_type == "long_form"}:
            try:
                i = REGISTRY.get(self.params.aligner_id, lang).info
                out[f"aligner:{lang}"] = f"{i.aligner_id}:{i.model_digest}:{i.score_calibration_id}"
            except UnregisteredAlignerError:
                out[f"aligner:{lang}"] = "unregistered"
        return out

    def _is_long(self, rec) -> bool:
        return next(s for s in self.recipe.sources if s.id == rec["source_id"]).input_type == "long_form"

    def process(self, rec: dict) -> ProcessResult:
        if not self._is_long(rec):
            return ProcessResult(rec, [])
        if not hasattr(self, "cfg"):
            self.setup_worker()
        lang = rec["lang"]
        rej = lambda code, detail="": ProcessResult(None, [Reject(rec["item_id"], self.stage_id, code, detail, lang,
                                                                  rec["source_id"], rec["source_record_id"])])
        try:
            aligner = REGISTRY.get(self.params.aligner_id, lang)
        except UnregisteredAlignerError as e:
            return rej("alignment_unregistered_aligner", str(e)[:120])
        a = rec["audio"]
        pcm, sr = sf.read(str(Path(self.run_dir) / a["uri"]), dtype="int16")
        audio = pcm.astype(np.float32) / 32768.0
        tr = Transcript.from_text(unicodedata.normalize("NFC", rec["text_raw"]))
        try:
            res = aligner.align(audio, sr, tr, lang)
            cuts = optimise_cuts(res, tr, self.cfg, None)
        except (AlignmentInfeasible, Unsegmentable, LongformError) as e:
            return rej("alignment_low_confidence", f"alignment failed: {str(e)[:100]}")
        segs = build_segments(res, tr, cuts, self.cfg, sr, len(pcm), None)
        med = statistics.median(w.conf for w in res.words)
        gate = (med < self.cfg.recording_median_conf_floor) or not res.scored
        info = aligner.info
        out = []
        for k, seg in enumerate(segs):
            dec, codes = assess_segment(seg, self.cfg, scored=res.scored, recording_gate=gate)
            new = dict(rec)
            seg_pcm = pcm[seg.start_sample:seg.end_sample]
            segid = "seg-" + sha256_text(f"{rec['source_object_sha256']}:{seg.start_sample}:{seg.n_samples}:{rec['source_id']}:{rec['source_record_id']}")[:24]
            new["item_id"] = f"{rec['item_id']}-s{k:05d}"
            new["segment_id"], new["example_id"] = segid, f"{segid}.{rec['mode']}"
            new["text_raw"] = unicodedata.normalize("NFC", seg.text)
            new["audio"] = {**a, "start_sample": int(seg.start_sample), "num_samples": int(seg.n_samples),
                            "duration": seg.n_samples / sr, "segment_pcm_sha256": sha256_bytes(seg_pcm.astype("<i2").tobytes())}
            new["decision_floor"] = dec if dec in ("review", "quarantine") else "review"
            new["quality"] = {"decision": new["decision_floor"], "reason_codes": []}
            new["alignment"] = {"alignment_confidence": round(float(seg.conf), 6), "alignment_coverage": round(float(seg.coverage), 6)}
            new["longform"] = {"aligner_id": info.aligner_id, "model_digest": info.model_digest, "recording_median_conf": float(med),
                               "recording_gate": bool(gate), "segment_index": k}
            for c in codes:
                add_reason(new, c)
            out.append(new)
        return ProcessResult(None, [], out)
