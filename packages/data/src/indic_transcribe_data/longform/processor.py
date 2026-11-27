"""Long-form processor: long audio + full transcript -> canonical rows (review-only).

Processor protocol used here (until WP2 publishes docs/data/interfaces.md): an object with ``name`` and
``process(records) -> Iterator[dict]``. Input records are plain dicts (see ``LongformProcessor.process``);
output rows validate against the ``canonical_manifest_row`` contract. Per-recording ``reports`` and
per-segment ``sidecars`` (aligner identity, spans, word-confidence summary) are collected on the processor
because the canonical schema has no room for them.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import unicodedata
from typing import Iterable, Iterator, Optional

import numpy as np

from indic_transcribe_contracts import get_mode, policy
from indic_transcribe_contracts.languages import get_language
from indic_transcribe_contracts.text_checks import check_target_text
from indic_transcribe_contracts.version import CANONICAL_SCHEMA_VERSION, CONTRACT_VERSION

from .acceptance import assess_segment, decision_for_codes, worst_decision
from .aligners import AlignerRegistry
from .boundary import Unsegmentable, build_segments, optimise_cuts
from .ctc import AlignmentInfeasible
from .transcript import Transcript
from .types import LongformConfig, LongformError, UnregisteredAlignerError

_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,200}$")
CREATED_BY = "indic-transcribe-data/longform"


def _pcm16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.int16:
        return x
    return np.clip(np.round(x.astype(np.float64) * 32767.0), -32768, 32767).astype("<i2")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class LongformProcessor:
    name = "itdb.processors.longform.align_segment"

    def __init__(self, registry: AlignerRegistry, aligner_id: str, config: Optional[LongformConfig] = None):
        self.registry, self.aligner_id = registry, aligner_id
        self.cfg = config or LongformConfig()
        self.reports: list[dict] = []
        self.sidecars: list[dict] = []

    def process(self, records: Iterable[dict]) -> Iterator[dict]:
        """Each record: recording_id, language, transcript (NFC canonical text), audio (mono ndarray at
        ``sample_rate``, default 16000), source {source_id, license_id, redistribution_allowed, ...},
        optional: mode (default native), audio_uri, source_object_sha256, split, speakers (per transcript word),
        original_codec/original_sample_rate."""
        for rec in records:
            yield from self._one(rec)

    # ------------------------------------------------------------------
    def _report(self, rec, status, codes, **extra):
        r = {"recording_id": rec.get("recording_id"), "status": status, "reason_codes": codes,
             "aligner_id": self.aligner_id, "n_segments": 0, **extra}
        self.reports.append(r)

    def _one(self, rec: dict) -> Iterator[dict]:
        rid, lang = rec["recording_id"], rec["language"]
        mode = rec.get("mode", "native")
        get_mode(mode)  # invalid_mode -> ValueError (hard fail)
        sr = int(rec.get("sample_rate", 16000))
        if sr != policy.SAMPLE_RATE:
            self._report(rec, "fail", ["audio_wrong_sample_rate"])
            return
        if not _ID_OK.match(rid):
            raise LongformError(f"recording_id {rid!r} is not a legal id")
        try:
            aligner = self.registry.get(self.aligner_id, lang)
        except UnregisteredAlignerError:
            self._report(rec, "fail", ["alignment_unregistered_aligner"])
            return
        audio = np.asarray(rec["audio"])
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio.astype(np.float64)).all():
            self._report(rec, "fail", ["audio_decode_failure"])
            return
        tr = Transcript.from_text(rec["transcript"])
        speakers = rec.get("speakers")
        if speakers is not None and len(speakers) != len(tr.words):
            raise LongformError("speakers must have one label per transcript word")
        try:
            res = aligner.align(audio, sr, tr, lang)
            cuts = optimise_cuts(res, tr, self.cfg, speakers)
        except (AlignmentInfeasible, Unsegmentable, LongformError) as e:
            self._report(rec, "quarantine", ["alignment_low_confidence"], error=str(e))
            return
        segs = build_segments(res, tr, cuts, self.cfg, sr, len(audio), speakers)
        med = statistics.median(w.conf for w in res.words)
        gate = (med < self.cfg.recording_median_conf_floor) or not res.scored
        pcm = _pcm16(audio)
        canon_sha = rec.get("canonical_pcm_sha256") or _sha(pcm.tobytes())
        info = aligner.info
        fp_stage = _sha(json.dumps([self.name, info.aligner_id, info.model_digest, info.score_calibration_id,
                                    canon_sha, rid, json.dumps(self.cfg.__dict__, sort_keys=True, default=str)]).encode())
        decisions = []
        for seg in segs:
            dec, codes = assess_segment(seg, self.cfg, scored=res.scored, recording_gate=gate)
            text = unicodedata.normalize("NFC", seg.text)
            tc = check_target_text(text, lang, mode, code_switch_allowed=bool(rec.get("code_switch_allowed")))
            for c in tc.reasons:
                if c not in codes:
                    codes.append(c)
            dec = worst_decision([dec, decision_for_codes(codes)])
            row = self._row(rec, seg, text, mode, lang, sr, pcm, canon_sha, fp_stage, dec, codes, tr)
            decisions.append(dec)
            self.sidecars.append({
                "segment_id": row["segment_id"], "recording_id": rid, "aligner_id": info.aligner_id,
                "aligner_backend": info.backend, "model_digest": info.model_digest, "license_id": info.license_id,
                "score_calibration_id": info.score_calibration_id, "char_start": seg.char_start,
                "char_end": seg.char_end, "first_word": seg.first, "last_word_excl": seg.last_excl,
                "min_word_conf": seg.min_word_conf, "prefix_unaligned_sec": seg.prefix_unaligned_sec,
                "suffix_unaligned_sec": seg.suffix_unaligned_sec, "unexplained_sec": seg.unexplained_sec,
                "recording_median_conf": med, "recording_gate": gate, "auto_accept": False})
            yield row
        self._report(rec, "quarantine" if "quarantine" in decisions or "fail" in decisions else "review",
                     [], n_segments=len(segs), median_word_conf=med,
                     transcript_reconstructs=_reconstructs(tr, cuts))

    def _row(self, rec, seg, text, mode, lang, sr, pcm, canon_sha, fp_stage, decision, codes, tr) -> dict:
        L = get_language(lang)
        script = "Latn" if mode == "romanized" else L.primary_script
        src_sha = rec.get("source_object_sha256", canon_sha)
        rid = "rec-" + src_sha[:24]  # docs/data/interfaces.md: content-derived ids, never from paths
        sid = "seg-" + _sha(f"{src_sha}:{seg.start_sample}:{seg.n_samples}".encode())[:24]
        src = dict(rec["source"])
        src.setdefault("source_record_id", rec["recording_id"])
        seg_pcm = pcm[seg.start_sample:seg.end_sample]
        row = {
            "schema_version": CANONICAL_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION,
            "segment_id": sid, "recording_id": rid, "example_id": f"{sid}.{mode}",
            "source": src,
            "audio": {
                "uri": rec.get("audio_uri", f"audio/{src_sha[:2]}/{rid}.flac"), "start_sample": seg.start_sample,
                "num_samples": seg.n_samples, "sample_rate": sr, "duration": seg.n_samples / sr, "channel": 0,
                "channel_policy": "mono_passthrough",
                "source_object_sha256": src_sha, "canonical_pcm_sha256": canon_sha,
                "segment_pcm_sha256": _sha(seg_pcm.tobytes()), "original_codec": rec.get("original_codec", "wav"),
                "original_sample_rate": int(rec.get("original_sample_rate", sr)),
            },
            "language": {"source_lang": lang, "target_lang": lang, "script": script, "bcp47": f"{lang}-{script}"},
            "text": {"raw": text, "canonical": text, "normalizer_revision": rec.get("normalizer_revision", "nfc-v1"),
                     "edit_trace_ref": f"trace-{sid}",
                     "targets": {mode: {"text": text, "quality": "unverified", "derivation": "human"}}},
            "task": "asr", "output_mode": mode,
            "label": {"kind": "human", "reviewed": False},
            "quality": {"decision": decision, "reason_codes": sorted(codes), "alignment_confidence": round(seg.conf, 6),
                        "alignment_coverage": round(seg.coverage, 6)},
            "grouping": {"duplicate_cluster_id": f"dup-{sid}", "split_group_id": f"grp-{rid}",
                         "split": rec.get("split", "train")},
            "provenance": {"provenance_ref": f"prov-{sid}", "stage_fingerprint": fp_stage,
                           "final_fingerprint": _sha((fp_stage + sid + text).encode()), "created_by": CREATED_BY,
                           "contract_version": CONTRACT_VERSION, "minimum_finetune_version": "1.0.0"},
        }
        return row


def _reconstructs(tr: Transcript, cuts) -> bool:
    """Segments tile the word sequence exactly and their texts in order cover every non-space transcript char."""
    pos = 0
    for i, j in cuts:
        if i != pos:
            return False
        pos = j
    if pos != len(tr.words):
        return False
    joined = "".join("".join(tr.slice(i, j).split()) for i, j in cuts)
    return joined == "".join(tr.text.split())
