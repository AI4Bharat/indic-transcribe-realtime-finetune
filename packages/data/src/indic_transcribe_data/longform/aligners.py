"""Aligner plugin interface, registry and adapters (D-6: none bundled).

An *aligner* maps (audio, transcript) to per-word timings and raw confidences.
Raw scores are not comparable across models; a ``score_calibration_id`` names the
calibration the registrant claims for them. v1 stores confidences but never uses
them to auto-accept.
"""
from __future__ import annotations

from typing import Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from . import ctc
from .transcript import Transcript
from .types import AlignerInfo, AlignmentResult, LongformError, UnregisteredAlignerError, WordTiming


@runtime_checkable
class Aligner(Protocol):
    info: AlignerInfo

    def align(self, audio: np.ndarray, sample_rate: int, transcript: Transcript, language: str) -> AlignmentResult: ...


class AlignerRegistry:
    """Explicit registry. Nothing is registered by default."""

    def __init__(self):
        self._items: dict[str, Aligner] = {}

    def register(self, aligner: Aligner) -> Aligner:
        info = aligner.info
        for f in ("aligner_id", "model_digest", "license_id", "score_calibration_id"):
            if not getattr(info, f):
                raise UnregisteredAlignerError(f"aligner.{f} is required (D-6)")
        if info.aligner_id in self._items:
            raise UnregisteredAlignerError(f"duplicate aligner {info.aligner_id!r}")
        self._items[info.aligner_id] = aligner
        return aligner

    def get(self, aligner_id: str, language: str) -> Aligner:
        try:
            al = self._items[aligner_id]
        except KeyError:
            raise UnregisteredAlignerError(f"aligner {aligner_id!r} is not registered") from None
        langs = al.info.languages
        if langs is None or language not in langs:
            raise UnregisteredAlignerError(f"aligner {aligner_id!r} is not bound to language {language!r}")
        return al

    def ids(self) -> list[str]:
        return sorted(self._items)


# ---------------------------------------------------------------- CTC adapters
EmissionFn = Callable[[np.ndarray, int], np.ndarray]
EncodeFn = Callable[[str], "tuple[list[int], int]"]  # word comparison text -> (token ids, covered chars)


def char_encoder(vocab: dict[str, int]) -> EncodeFn:
    """Character-level encoder; characters missing from ``vocab`` are dropped (and counted as uncovered)."""
    def enc(word: str):
        ids = [vocab[c] for c in word if c in vocab]
        return ids, len(ids)
    return enc


class CTCSegmentationAligner:
    """Reference aligner: forced CTC Viterbi over any emission matrix.

    ``emission_fn(audio, sr) -> (T, V)`` supplies log-probabilities (or logits).
    ``encode`` maps a word's comparison text to token ids (default: characters of
    ``vocab``). Works with character, BPE or phoneme CTC models alike.
    """

    def __init__(self, info: AlignerInfo, emission_fn: EmissionFn, *, vocab: Optional[dict] = None,
                 encode: Optional[EncodeFn] = None, frame_sec: float = 0.04, blank: int = 0,
                 band: Optional[int] = None, max_cells: int = 300_000_000, nonblank_prob: float = 0.5):
        if (vocab is None) == (encode is None):
            raise LongformError("give exactly one of vocab= or encode=")
        self.info = info
        self.emission_fn = emission_fn
        self.encode = encode or char_encoder(vocab)
        self.frame_sec, self.blank, self.band, self.max_cells = frame_sec, blank, band, max_cells
        self.nonblank_prob = nonblank_prob

    def align(self, audio, sample_rate, transcript: Transcript, language: str) -> AlignmentResult:
        lp = ctc.log_normalise(self.emission_fn(audio, sample_rate))
        T = lp.shape[0]
        dur = len(audio) / sample_rate
        if abs(T * self.frame_sec - dur) > max(0.5, 0.02 * dur):
            raise LongformError(f"emission length {T * self.frame_sec:.2f}s disagrees with audio {dur:.2f}s")
        enc = [self.encode(w.cmp) for w in transcript.words]
        flat: list[int] = []
        owner: list[int] = []
        for wi, (ids, _) in enumerate(enc):
            flat.extend(ids)
            owner.extend([wi] * len(ids))
        spans = ctc.forced_align(lp, flat, self.blank, self.band, self.max_cells)
        nonblank = (np.exp(lp[:, self.blank]) < self.nonblank_prob).astype(np.int64)
        cum = np.concatenate([[0], np.cumsum(nonblank)])

        def nb(a: int, b: int) -> float:
            return float(cum[max(b, a)] - cum[a]) * self.frame_sec

        per_word: dict[int, list] = {}
        for sp, wi in zip(spans, owner):
            per_word.setdefault(wi, []).append(sp)
        words: list[WordTiming] = []
        prev_end_frame = 0
        prev_end_sec = 0.0
        for wi, tw in enumerate(transcript.words):
            sps = per_word.get(wi)
            n_chars, covered = len(tw.cmp), enc[wi][1]
            if not sps:  # nothing the vocabulary can say: zero-width, zero-confidence placeholder
                words.append(WordTiming(wi, prev_end_sec, prev_end_sec, 0.0, n_chars, 0, 0.0))
                continue
            sf, ef = sps[0].start_frame, sps[-1].end_frame
            conf = float(np.mean([s.score for s in sps]))
            words.append(WordTiming(wi, sf * self.frame_sec, ef * self.frame_sec, conf, n_chars, covered,
                                    nb(prev_end_frame, sf)))
            prev_end_frame, prev_end_sec = ef, ef * self.frame_sec
        return AlignmentResult(words, dur, nonblank_after=nb(prev_end_frame, T))


class UserCTCModelAligner(CTCSegmentationAligner):
    """Adapter for a user-provided CTC model: wrap the model as ``emission_fn`` (it owns feature
    extraction, batching, device) and its tokenizer as ``encode``. Registered under backend ``user_ctc``."""

    def __init__(self, info: AlignerInfo, model_fn: EmissionFn, tokenizer_encode: EncodeFn, **kw):
        if info.backend != "user_ctc":
            raise LongformError("UserCTCModelAligner requires info.backend == 'user_ctc'")
        super().__init__(info, model_fn, encode=tokenizer_encode, **kw)


class NFAAligner:
    """NeMo Forced Aligner adapter. NeMo is NOT imported: ``run_nfa(audio, sr, words) -> ctm_text``
    is a user callable that runs NFA (CLI or API) and returns its word-level CTM
    (``<utt> 1 <start> <dur> <word> [conf]`` per line). NFA's word CTM carries no confidence, so unless the
    caller supplies a sixth column every word gets ``default_conf`` (0.0): output is quarantine-only."""

    def __init__(self, info: AlignerInfo, run_nfa: Callable[[np.ndarray, int, Sequence[str]], str], default_conf: float = 0.0):
        if info.backend != "nemo_forced_aligner":
            raise LongformError("NFAAligner requires info.backend == 'nemo_forced_aligner'")
        self.info, self.run_nfa, self.default_conf = info, run_nfa, default_conf

    def align(self, audio, sample_rate, transcript: Transcript, language: str) -> AlignmentResult:
        surfaces = [w.surface for w in transcript.words]
        lines = [ln.split() for ln in self.run_nfa(audio, sample_rate, surfaces).splitlines() if ln.strip()]
        lines = [p for p in lines if p[4] != "<space>"]
        if len(lines) != len(surfaces):
            raise LongformError(f"NFA returned {len(lines)} words for {len(surfaces)} transcript words")
        words, scored = [], False
        for i, (p, w) in enumerate(zip(lines, transcript.words)):
            start, dur = float(p[2]), float(p[3])
            if len(p) > 5:
                conf, scored = float(p[5]), True
            else:
                conf = self.default_conf
            if not (0 <= conf <= 1) or dur < 0 or start < 0:
                raise LongformError("NFA ctm line out of range")
            words.append(WordTiming(i, start, start + dur, conf, len(w.cmp), len(w.cmp)))
        for a, b in zip(words, words[1:]):
            if b.start < a.start:
                raise LongformError("NFA words are not monotonic")
        return AlignmentResult(words, len(audio) / sample_rate, scored=scored,
                               notes=[] if scored else ["nfa_unscored"])
