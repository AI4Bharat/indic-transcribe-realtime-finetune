"""Shared long-form data types and configuration (D-5 durations, D-6 acceptance bands)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from indic_transcribe_contracts import policy


class LongformError(ValueError):
    pass


class UnregisteredAlignerError(LongformError):
    """Aligner is not in the external registry or lacks digest/licence/calibration (D-6)."""


@dataclass(frozen=True)
class AlignerInfo:
    aligner_id: str
    backend: str  # ctc_segmentation | nemo_forced_aligner | user_ctc | other
    model_digest: str
    license_id: str
    score_calibration_id: str
    languages: Optional[frozenset] = None  # None = any language the registrant binds explicitly
    sample_rate: int = 16000


@dataclass(frozen=True)
class WordTiming:
    index: int
    start: float  # seconds
    end: float
    conf: float  # raw (uncalibrated) posterior in [0,1]
    n_chars: int  # comparison characters in the word
    covered_chars: int  # of which the aligner vocabulary covered
    nonblank_before: Optional[float] = None  # seconds of non-blank emission in the gap before this word
    speaker: Optional[str] = None


@dataclass
class AlignmentResult:
    words: list[WordTiming]
    duration_sec: float
    nonblank_after: Optional[float] = None  # non-blank seconds after the last word
    notes: list[str] = field(default_factory=list)
    scored: bool = True  # False when the backend gave no confidences (NFA ctm)


@dataclass(frozen=True)
class LongformConfig:
    # D-5
    target_sec: float = policy.DURATION["target_sec"]
    ideal_range_sec: tuple = policy.DURATION["ideal_range_sec"]
    soft_min_sec: float = policy.DURATION["soft_min_sec"]
    hard_max_sec: float = policy.DURATION["hard_max_sec"]
    structural_min_sec: float = policy.DURATION["structural_min_sec"]
    pad_sec: float = 0.2
    pause_ref_sec: float = 0.3
    # DP cost weights (DESIGN 1.5.3)
    w_duration: float = 4.0
    w_low_conf: float = 3.0
    w_inside_word: float = 2.0
    w_no_pause: float = 1.5
    w_target: float = 1.0
    w_speaker: float = 1.0
    # provisional acceptance bands (DECISIONS: record, but never accept)
    conf_review: float = 0.80
    conf_quarantine: float = 0.65
    coverage_review: float = 0.97
    coverage_quarantine: float = 0.85
    edge_review_sec: float = 0.5
    edge_quarantine_sec: float = 1.5
    word_conf_floor: float = 0.20  # a word below this does not count as covered
    recording_median_conf_floor: float = 0.50
    low_word_conf: float = 0.50  # words below this count as 'bad' for the segment bad-fraction rule
    bad_frac_review: float = 0.0  # any word below low_word_conf is worth a human look
    bad_frac_quarantine: float = 0.20
    unexplained_review_sec: float = 0.3
    unexplained_quarantine_sec: float = 1.0
    automatic_acceptance: bool = False  # D-6 / calibration ruling: v1 never auto-accepts

    def __post_init__(self):
        if self.automatic_acceptance:
            raise LongformError("automatic_acceptance must be false in v1 (D-6)")
        if self.hard_max_sec > policy.DURATION["hard_max_sec"]:
            raise LongformError("hard_max_sec above the D-5 default; overflow is not enabled in v1")


SENTENCE_END = ".?!।॥۔؟"


def comparison_view(s: str) -> str:
    """Alignment view of a token: NFC, lower-cased, punctuation/symbols/marks-of-format dropped."""
    s = unicodedata.normalize("NFC", s).lower()
    return "".join(c for c in s if unicodedata.category(c)[0] in "LMN")
