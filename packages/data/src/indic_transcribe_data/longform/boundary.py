"""Boundary optimiser: DP over word-boundary cuts (DESIGN 1.5.3, D-5).

cost(segment) = 4.0*duration_violation + 3.0*low_alignment_confidence + 2.0*cut_inside_word
              + 1.5*cut_without_pause + 1.0*distance_from_target + 1.0*speaker_overlap
Cuts are only ever placed in the gap between two aligned words, so ``cut_inside_word`` is
structurally zero; a word that cannot fit under the hard maximum makes the recording
unsegmentable (reported, never guessed). Segments never exceed ``hard_max_sec``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .transcript import Transcript
from .types import SENTENCE_END, AlignmentResult, LongformConfig, LongformError


class Unsegmentable(LongformError):
    pass


@dataclass(frozen=True)
class Segment:
    index: int
    first: int  # first word index
    last_excl: int
    start_sample: int
    end_sample: int
    char_start: int
    char_end: int
    text: str
    conf: float
    min_word_conf: float
    coverage: float
    prefix_unaligned_sec: float
    suffix_unaligned_sec: float
    unexplained_sec: float
    bad_frac: float
    speakers: tuple

    @property
    def n_samples(self) -> int:
        return self.end_sample - self.start_sample


def _pause_score(gap: float, last_surface: str, cfg: LongformConfig) -> float:
    """0 = ideal cut (long pause or sentence end), 1 = worst (no pause)."""
    p = min(max(gap, 0.0) / cfg.pause_ref_sec, 1.0)
    if last_surface and last_surface[-1] in SENTENCE_END:
        p = max(p, 0.7)
    return 1.0 - p


def optimise_cuts(res: AlignmentResult, tr: Transcript, cfg: LongformConfig,
                  speakers: Optional[Sequence] = None) -> list[tuple[int, int]]:
    W = res.words
    n = len(W)
    pad = cfg.pad_sec
    lo_i, hi_i = cfg.ideal_range_sec
    wsum = [0.0]
    for w in W:
        wsum.append(wsum[-1] + w.conf * w.n_chars)
    csum = [0]
    for w in W:
        csum.append(csum[-1] + w.n_chars)
    INF = float("inf")
    best = [INF] * (n + 1)
    arg = [-1] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == INF:
            continue
        for j in range(i + 1, n + 1):
            dur = W[j - 1].end - W[i].start + 2 * pad
            if dur > cfg.hard_max_sec:
                break
            if dur < cfg.structural_min_sec:
                continue
            if dur < lo_i:
                viol = (lo_i - dur) / lo_i
            elif dur > hi_i:
                viol = (dur - hi_i) / (cfg.hard_max_sec - hi_i)
            else:
                viol = 0.0
            if dur < cfg.soft_min_sec:
                viol += 1.0
            conf = wsum[j] - wsum[i]
            conf = conf / max(csum[j] - csum[i], 1)
            c = cfg.w_duration * viol + cfg.w_low_conf * (1.0 - conf) + cfg.w_target * abs(dur - cfg.target_sec) / cfg.target_sec
            if j < n:
                c += cfg.w_no_pause * _pause_score(W[j].start - W[j - 1].end, tr.words[j - 1].surface, cfg)
            if speakers is not None:
                c += cfg.w_speaker * (len(set(speakers[i:j])) > 1)
            if best[i] + c < best[j]:
                best[j], arg[j] = best[i] + c, i
    if best[n] == INF:
        raise Unsegmentable("no cut sequence keeps every segment within the hard maximum and above the structural minimum")
    cuts, j = [], n
    while j > 0:
        i = arg[j]
        cuts.append((i, j))
        j = i
    return cuts[::-1]


def build_segments(res: AlignmentResult, tr: Transcript, cuts: list[tuple[int, int]], cfg: LongformConfig,
                   sample_rate: int, total_samples: int, speakers: Optional[Sequence] = None) -> list[Segment]:
    W = res.words
    pad = int(round(cfg.pad_sec * sample_rate))
    sec = lambda x: int(round(x * sample_rate))
    out: list[Segment] = []
    for k, (i, j) in enumerate(cuts):
        s = sec(W[i].start)
        e = sec(W[j - 1].end)
        if k == 0:
            start = max(0, s - pad)
        else:
            gap_s, gap_e = sec(W[i - 1].end), s
            half = max(gap_e - gap_s, 0) // 2
            start = max(gap_e - min(pad, half), 0) if gap_e >= gap_s else (gap_s + gap_e) // 2
        if k == len(cuts) - 1:
            end = min(total_samples, e + pad)
        else:
            gap_s, gap_e = e, sec(W[j].start)
            half = max(gap_e - gap_s, 0) // 2
            end = gap_s + min(pad, half) if gap_e >= gap_s else (gap_s + gap_e) // 2
        end = max(end, start + 1)
        tot = sum(w.n_chars for w in W[i:j])
        conf = sum(w.conf * w.n_chars for w in W[i:j]) / max(tot, 1)
        cov = sum(w.covered_chars for w in W[i:j] if w.conf >= cfg.word_conf_floor) / max(tot, 1)
        unexpl = sum((w.nonblank_before or 0.0) for w in W[i + 1:j])
        # speech the transcript does not explain right outside either cut also taints the segment edge
        if i > 0:
            unexpl += W[i].nonblank_before or 0.0
        if j < len(W):
            unexpl += W[j].nonblank_before or 0.0
        bad = sum(w.n_chars for w in W[i:j] if w.conf < cfg.low_word_conf) / max(tot, 1)
        prefix = suffix = 0.0
        if k == 0:
            prefix = W[0].nonblank_before if W[0].nonblank_before is not None else W[0].start
        if k == len(cuts) - 1:
            suffix = res.nonblank_after if res.nonblank_after is not None else max(res.duration_sec - W[-1].end, 0.0)
        out.append(Segment(k, i, j, start, end, tr.words[i].char_start, tr.words[j - 1].char_end, tr.slice(i, j),
                           conf, min(w.conf for w in W[i:j]), cov, prefix, suffix, unexpl, bad,
                           tuple(sorted({str(x) for x in speakers[i:j]})) if speakers is not None else ()))
    return out
