import numpy as np
import pytest

from indic_transcribe_data.longform import ctc


def _em(frames, V, p=0.9):
    """frames: list of token ids per frame (0 = blank)."""
    m = np.full((len(frames), V), (1 - p) / (V - 1))
    for t, k in enumerate(frames):
        m[t, k] = p
    return np.log(m).astype(np.float32)


def test_known_alignment_with_repeat():
    # tokens 1 2 2 3: the repeated 2 needs a blank between
    em = _em([0, 1, 0, 2, 0, 2, 3, 0], 4)
    sp = ctc.forced_align(em, [1, 2, 2, 3])
    assert [(s.start_frame, s.end_frame) for s in sp] == [(1, 2), (3, 4), (5, 6), (6, 7)]
    assert all(s.score == pytest.approx(0.9, rel=1e-3) for s in sp)


def test_infeasible_when_too_few_frames():
    with pytest.raises(ctc.AlignmentInfeasible):
        ctc.forced_align(_em([1, 2, 2], 4), [1, 2, 2])  # needs a blank between the 2s


def test_wrong_text_scores_low():
    em = _em([0, 1, 0, 2, 0, 3, 0], 5)
    good = ctc.forced_align(em, [1, 2, 3])
    bad = ctc.forced_align(em, [4, 4, 4])
    assert min(s.score for s in good) > 0.8 and max(s.score for s in bad) < 0.2


def test_banded_equals_full_on_clean_input():
    rng = np.random.default_rng(0)
    toks = list(rng.integers(1, 6, size=40))
    frames = []
    for t in toks:
        frames += [0, 0, t]
    em = _em(frames + [0], 7)
    full = ctc.forced_align(em, toks)
    band = ctc.forced_align(em, toks, band=15)
    assert [(s.start_frame, s.end_frame) for s in full] == [(s.start_frame, s.end_frame) for s in band]


def test_cell_guard_and_blank_token_rejected():
    em = _em([0, 1, 0, 2, 0], 4)
    with pytest.raises(ctc.AlignmentTooLarge):
        ctc.forced_align(em, [1, 2], max_cells=3)
    with pytest.raises(ValueError):
        ctc.forced_align(em, [0, 1])


def test_log_normalise_accepts_logits_and_rejects_nonfinite():
    out = ctc.log_normalise(np.array([[1.0, 2.0, 3.0]]))
    assert np.exp(out).sum() == pytest.approx(1.0, rel=1e-5)
    with pytest.raises(ValueError):
        ctc.log_normalise(np.array([[np.nan, 0.0]]))
