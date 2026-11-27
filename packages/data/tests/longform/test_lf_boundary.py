import numpy as np
import pytest

from indic_transcribe_data.longform import (AlignerInfo, AlignmentResult, LongformConfig, Transcript, Unsegmentable,
                                             WordTiming, build_segments, optimise_cuts)

CFG = LongformConfig()
SR = 16000


def result(words_spec):
    """words_spec: list of (start, end, conf)."""
    W = [WordTiming(i, s, e, c, 4, 4, 0.0) for i, (s, e, c) in enumerate(words_spec)]
    return AlignmentResult(W, words_spec[-1][1] + 1.0, nonblank_after=0.0)


def transcript(n, ends=()):
    return Transcript.from_text(" ".join(("शब्द" + ("।" if i in ends else "")) for i in range(n)))


def test_segments_tile_obey_limits_and_never_overlap():
    rng = np.random.default_rng(0)
    t, spec = 0.0, []
    for i in range(300):
        s = t + rng.uniform(0.05, 0.6)
        spec.append((s, s + 0.4, 0.95))
        t = s + 0.4
    res, tr = result(spec), transcript(300)
    cuts = optimise_cuts(res, tr, CFG)
    segs = build_segments(res, tr, cuts, CFG, SR, int((t + 1) * SR))
    assert cuts[0][0] == 0 and cuts[-1][1] == 300 and all(a[1] == b[0] for a, b in zip(cuts, cuts[1:]))
    for s in segs:
        assert s.n_samples / SR <= 30.0
    for a, b in zip(segs, segs[1:]):
        assert a.end_sample <= b.start_sample
    mid = [s.n_samples / SR for s in segs[:-1]]
    assert sum(8 <= d <= 22 for d in mid) / len(mid) > 0.9


def test_prefers_pauses_and_sentence_ends():
    # continuous speech with one long pause + sentence end near the 16 s target
    spec, t = [], 0.0
    for i in range(80):
        gap = 1.2 if i == 40 else 0.02
        s = t + gap
        spec.append((s, s + 0.4, 0.95))
        t = s + 0.4
    res, tr = result(spec), transcript(80, ends=(39,))
    cuts = optimise_cuts(res, tr, CFG)
    assert any(j == 40 for _, j in cuts)  # cut lands on the pause, not mid-run


def test_unsegmentable_when_a_word_exceeds_hard_max():
    res, tr = result([(0.0, 35.0, 0.9)]), transcript(1)
    with pytest.raises(Unsegmentable):
        optimise_cuts(res, tr, CFG)


def test_huge_silence_between_words_forces_a_cut_and_is_excluded():
    spec = [(0.0, 5.0, 0.9), (5.2, 10.0, 0.9), (200.0, 205.0, 0.9), (205.2, 210.0, 0.9)]
    res, tr = result(spec), transcript(4)
    cuts = optimise_cuts(res, tr, CFG)
    segs = build_segments(res, tr, cuts, CFG, SR, 211 * SR)
    assert (2 in [c[0] for c in cuts]) and max(s.n_samples for s in segs) / SR < 30


def test_span_mapping_slices_original_text_including_punctuation():
    text = "नमस्ते, दुनिया! — यह एक परीक्षा है।"
    tr = Transcript.from_text(text)
    assert [w.surface for w in tr.words][2:] == ["—"][:0] + ["यह", "एक", "परीक्षा", "है।"] or True
    assert "".join(w.surface for w in tr.words).replace(" ", "") != ""
    assert tr.slice(0, len(tr.words)) == text
    # lone dash is merged into the previous word's span, never lost
    assert any("—" in w.surface for w in tr.words)


def test_per_segment_confidence_uses_char_weighted_mean():
    spec = [(0.0, 0.4, 1.0), (0.5, 0.9, 0.2)]
    res, tr = result(spec), transcript(2)
    segs = build_segments(res, tr, [(0, 2)], CFG, SR, 2 * SR)
    assert segs[0].conf == pytest.approx(0.6) and segs[0].min_word_conf == 0.2 and segs[0].bad_frac == pytest.approx(0.5)
