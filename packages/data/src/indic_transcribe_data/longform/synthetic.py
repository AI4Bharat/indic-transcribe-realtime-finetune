"""Synthetic CTC emissions and fault injection for tests and smoke checks (no model, no audio files).

``speech`` renders text as a peaky character-level emission (1 peak frame + 1 blank per character, pauses between
words and sentences). ``silence`` is blank-dominated; ``music`` is high-entropy and non-blank. The audio returned
alongside is zeros (the emission function ignores it); only its length matters.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .types import SENTENCE_END, comparison_view

FRAME_SEC = 0.04


def make_vocab(*texts: str) -> dict[str, int]:
    chars = sorted({c for t in texts for c in comparison_view(t)})
    return {c: i + 1 for i, c in enumerate(chars)}  # 0 = blank


def _logp(p: np.ndarray) -> np.ndarray:
    p = p + 1e-9
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p).astype(np.float32)


def silence(sec: float, V: int, rng: np.random.Generator, frame_sec: float = FRAME_SEC) -> np.ndarray:
    T = max(1, int(round(sec / frame_sec)))
    p = rng.dirichlet(np.ones(V) * 0.05, size=T) * 0.02
    p[:, 0] += 0.98
    return _logp(p)


def music(sec: float, V: int, rng: np.random.Generator, frame_sec: float = FRAME_SEC) -> np.ndarray:
    T = max(1, int(round(sec / frame_sec)))
    p = rng.dirichlet(np.ones(V) * 1.0, size=T) * 0.9
    p[:, 0] += 0.05  # blank mass small: frames read as non-blank, no token is confident
    return _logp(p)


def speech(text: str, vocab: dict[str, int], rng: np.random.Generator, *, word_pause=(0.08, 0.25),
           sentence_pause=(0.5, 0.9), frame_sec: float = FRAME_SEC) -> np.ndarray:
    V = len(vocab) + 1
    rows = []

    def blank_rows(n):
        for _ in range(n):
            p = rng.dirichlet(np.ones(V) * 0.05) * 0.03
            p[0] += 0.97
            rows.append(p)

    def tok_row(c):
        p = rng.dirichlet(np.ones(V) * 0.05) * 0.06
        p[vocab[c]] += rng.uniform(0.88, 0.97)
        rows.append(p)

    blank_rows(2)
    for tok in text.split():
        cmp = comparison_view(tok)
        for c in cmp:
            if c in vocab:
                tok_row(c)
                blank_rows(1)
        lo, hi = sentence_pause if tok[-1] in SENTENCE_END else word_pause
        blank_rows(int(round(rng.uniform(lo, hi) / frame_sec)))
    return _logp(np.array(rows))


def audio_for(emissions: np.ndarray, frame_sec: float = FRAME_SEC, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(round(emissions.shape[0] * frame_sec * sr)), dtype=np.float32)


def emission_fn_from(matrix: np.ndarray) -> Callable[[np.ndarray, int], np.ndarray]:
    return lambda audio, sr: matrix


# ------------------------------------------------------------------ fault injection
def split_sentences(text: str) -> list[str]:
    out, cur = [], []
    for tok in text.split():
        cur.append(tok)
        if tok[-1] in SENTENCE_END:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


FAULTS = ("omission", "duplication", "reorder", "offset", "silence", "music", "wrong_language")


def inject(fault: Optional[str], sentences: list[str], vocab: dict, rng: np.random.Generator, *,
           offset_sec: float = 6.0, foreign: Optional[list[str]] = None):
    """Return (transcript_text, emissions). The *audio* always says ``sentences``; faults corrupt the transcript or audio."""
    V = len(vocab) + 1
    audio_em = lambda sents: np.concatenate([speech(s, vocab, rng) for s in sents])
    if fault is None:
        return " ".join(sentences), audio_em(sentences)
    if fault == "omission":  # transcript lacks a middle block the audio contains
        k = len(sentences) // 2
        return " ".join(sentences[:k] + sentences[k + 3:]), audio_em(sentences)
    if fault == "duplication":  # transcript repeats a paragraph the audio says once
        k = len(sentences) // 2
        return " ".join(sentences[:k + 3] + sentences[k:k + 3] + sentences[k + 3:]), audio_em(sentences)
    if fault == "reorder":
        s = list(sentences)
        for a, b in ((1, len(s) - 2), (3, len(s) - 4)):
            s[a], s[b] = s[b], s[a]
        return " ".join(s), audio_em(sentences)
    if fault == "offset":  # leading material (foreign speech then music) not in the transcript
        lead = np.concatenate([speech(" ".join((foreign or sentences)[::-1][:2]), vocab, rng), music(offset_sec / 2, V, rng)])
        lead = lead[: int(offset_sec / FRAME_SEC)]
        return " ".join(sentences), np.concatenate([lead, audio_em(sentences)])
    em = audio_em(sentences)
    sec = em.shape[0] * FRAME_SEC
    if fault == "silence":
        return " ".join(sentences), silence(sec, V, rng)
    if fault == "music":
        return " ".join(sentences), music(sec, V, rng)
    if fault == "wrong_language":
        other = foreign or [" ".join(reversed(s.split())) for s in sentences]
        return " ".join(sentences), audio_em(other)
    raise ValueError(fault)
