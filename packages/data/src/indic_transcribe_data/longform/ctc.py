"""Pure-numpy CTC forced alignment (Viterbi). No model, no torch.

Given a (T, V) matrix of log-probabilities and a token sequence, find the
most likely monotonic alignment and report, per token, its frame span and the
mean-log-probability posterior ``exp(mean log p)`` over its frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

NEG = np.float32(-1e30)


class AlignmentInfeasible(ValueError):
    """The token sequence cannot be aligned to the emission matrix (too long, band too narrow)."""


class AlignmentTooLarge(AlignmentInfeasible):
    """T x band exceeds ``max_cells``; use ``band`` or align shorter chunks."""


@dataclass(frozen=True)
class TokenSpan:
    start_frame: int  # inclusive
    end_frame: int  # exclusive
    score: float  # exp(mean log p) over the token's frames, in (0, 1]


def log_normalise(emissions: np.ndarray) -> np.ndarray:
    """Return float32 log-probabilities. Rows that do not already sum to 1 in
    probability space are treated as logits and passed through log-softmax."""
    e = np.asarray(emissions, dtype=np.float64)
    if e.ndim != 2 or e.shape[0] == 0:
        raise ValueError("emissions must be a non-empty (T, V) matrix")
    if not np.isfinite(e).all():
        raise ValueError("emissions contain NaN or Inf")
    m = e.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(e - m).sum(axis=1))
    if np.abs(lse).max() > 1e-3:
        e = e - lse[:, None]
    return e.astype(np.float32)


def forced_align(log_probs: np.ndarray, tokens: Sequence[int], blank: int = 0, band: int | None = None,
                 max_cells: int = 300_000_000) -> list[TokenSpan]:
    lp = np.asarray(log_probs, dtype=np.float32)
    toks = np.asarray(list(tokens), dtype=np.int64)
    T, V = lp.shape
    N = len(toks)
    if N == 0:
        return []
    if toks.min() < 0 or toks.max() >= V or (toks == blank).any():
        raise ValueError("tokens must be valid non-blank ids")
    S = 2 * N + 1
    repeats = int((toks[1:] == toks[:-1]).sum())
    if T < N + repeats:
        raise AlignmentInfeasible(f"{T} frames cannot hold {N} tokens ({repeats} repeats)")
    labels = np.full(S, blank, dtype=np.int64)
    labels[1::2] = toks
    can_skip = np.zeros(S, dtype=bool)
    if N > 1:
        can_skip[3::2] = toks[1:] != toks[:-1]
    if band is None:
        width = S
    else:
        if band < 2:
            raise ValueError("band must be >= 2")
        width = min(S, 2 * band + 1)
    if T * width > max_cells:
        raise AlignmentTooLarge(f"T*width={T * width} exceeds max_cells={max_cells}; pass band= or chunk the audio")

    def window(t: int) -> tuple[int, int]:
        if band is None:
            return 0, S
        c = int(round(t * (S - 1) / max(T - 1, 1)))
        return max(0, c - band), min(S, c + band + 1)

    back = np.zeros((T, width), dtype=np.uint8)
    offs = np.zeros(T, dtype=np.int64)
    cur = np.full(S + 2, NEG, dtype=np.float32)  # padded by 2 on the left: index s+2
    nxt = np.full(S + 2, NEG, dtype=np.float32)
    lo, hi = window(0)
    cur[2] = lp[0, blank]
    cur[3] = lp[0, toks[0]]
    plo, phi = 0, 2
    offs[0] = lo
    skipmask = np.where(can_skip, np.float32(0), NEG)
    for t in range(1, T):
        lo, hi = window(t)
        offs[t] = lo
        a = cur[2 + lo:2 + hi]
        b = cur[1 + lo:1 + hi]
        c = cur[lo:hi] + skipmask[lo:hi]
        best = a
        arg = np.zeros(hi - lo, dtype=np.uint8)
        m1 = b > best
        best = np.where(m1, b, best)
        arg[m1] = 1
        m2 = c > best
        best = np.where(m2, c, best)
        arg[m2] = 2
        nxt[2 + lo:2 + hi] = np.maximum(best, NEG) + lp[t, labels[lo:hi]]
        back[t, :hi - lo] = arg
        cur[2 + plo:2 + phi] = NEG
        cur, nxt = nxt, cur
        plo, phi = lo, hi
    end = [S - 1, S - 2] if S > 1 else [0]
    end = [s for s in end if plo <= s < phi]
    if not end:
        raise AlignmentInfeasible("band too narrow to reach the final state")
    s = max(end, key=lambda x: cur[2 + x])
    if cur[2 + s] < -1e20:
        raise AlignmentInfeasible("no valid alignment path (band too narrow or too few frames)")
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t:
            s -= int(back[t, s - offs[t]])
    frame_lp = lp[np.arange(T), labels[path]]
    spans: list[TokenSpan] = []
    odd = (path % 2) == 1
    idx = np.nonzero(odd)[0]
    k_of = (path[idx] - 1) // 2
    out_start = np.full(N, -1)
    out_end = np.zeros(N, dtype=np.int64)
    sums = np.zeros(N)
    cnt = np.zeros(N)
    for f, k in zip(idx, k_of):
        if out_start[k] < 0:
            out_start[k] = f
        out_end[k] = f + 1
        sums[k] += frame_lp[f]
        cnt[k] += 1
    if (cnt == 0).any():
        raise AlignmentInfeasible("internal: token without frames")
    for k in range(N):
        spans.append(TokenSpan(int(out_start[k]), int(out_end[k]), float(np.exp(sums[k] / cnt[k]))))
    return spans
