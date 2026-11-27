import numpy as np
import pytest

from indic_transcribe_data.longform import (AlignerInfo, AlignerRegistry, CTCSegmentationAligner, NFAAligner, Transcript,
                                             UnregisteredAlignerError, UserCTCModelAligner, LongformError)
from indic_transcribe_data.longform import synthetic as syn

DIG = "sha256:" + "a" * 64


def info(**kw):
    d = dict(aligner_id="a1", backend="ctc_segmentation", model_digest=DIG, license_id="Apache-2.0",
             score_calibration_id="cal-0", languages=frozenset({"hi"}))
    d.update(kw)
    return AlignerInfo(**d)


class Dummy:
    def __init__(self, i):
        self.info = i

    def align(self, *a):
        raise NotImplementedError


def test_registry_requires_digest_licence_calibration_and_language_binding():
    reg = AlignerRegistry()
    assert reg.ids() == []  # nothing bundled
    for field in ("model_digest", "license_id", "score_calibration_id"):
        with pytest.raises(UnregisteredAlignerError):
            reg.register(Dummy(info(**{field: ""})))
    reg.register(Dummy(info()))
    with pytest.raises(UnregisteredAlignerError):
        reg.register(Dummy(info()))
    assert reg.get("a1", "hi")
    with pytest.raises(UnregisteredAlignerError):
        reg.get("a1", "ta")
    with pytest.raises(UnregisteredAlignerError):
        reg.get("nope", "hi")


def test_reference_aligner_on_given_emission_matrix(sentences, vocab):
    text = " ".join(sentences[:3])
    em = syn.speech(text, vocab, np.random.default_rng(1))
    al = CTCSegmentationAligner(info(), syn.emission_fn_from(em), vocab=vocab)
    tr = Transcript.from_text(text)
    res = al.align(syn.audio_for(em), 16000, tr, "hi")
    assert len(res.words) == len(tr.words)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(res.words, res.words[1:]))
    assert min(w.conf for w in res.words) > 0.8


def test_emission_audio_length_mismatch_rejected(sentences, vocab):
    em = syn.speech(sentences[0], vocab, np.random.default_rng(1))
    al = CTCSegmentationAligner(info(), syn.emission_fn_from(em), vocab=vocab)
    with pytest.raises(LongformError):
        al.align(np.zeros(16000 * 60, dtype=np.float32), 16000, Transcript.from_text(sentences[0]), "hi")


def test_user_ctc_adapter_with_subword_style_encoder(sentences, vocab):
    text = sentences[0]
    em = syn.speech(text, vocab, np.random.default_rng(2))
    enc = lambda w: ([vocab[c] for c in w if c in vocab], len(w))
    al = UserCTCModelAligner(info(backend="user_ctc"), syn.emission_fn_from(em), enc)
    res = al.align(syn.audio_for(em), 16000, Transcript.from_text(text), "hi")
    assert min(w.conf for w in res.words) > 0.8
    with pytest.raises(LongformError):
        UserCTCModelAligner(info(), lambda a, s: em, enc)  # wrong backend label


def test_oov_characters_reduce_coverage_not_crash(sentences, vocab):
    em = syn.speech(sentences[0], vocab, np.random.default_rng(3))
    small = {k: v for k, v in vocab.items() if k != "म"}
    al = CTCSegmentationAligner(info(), syn.emission_fn_from(em), vocab=small)
    res = al.align(syn.audio_for(em), 16000, Transcript.from_text(sentences[0]), "hi")
    assert any(w.covered_chars < w.n_chars for w in res.words)


def _nfa(lines):
    return lambda audio, sr, words: "\n".join(lines)


def test_nfa_adapter_parses_ctm_and_is_unscored_without_confidence():
    tr = Transcript.from_text("एक दो तीन")
    ctm = ["u 1 0.10 0.40 एक", "u 1 0.60 0.40 दो", "u 1 1.20 0.50 तीन"]
    al = NFAAligner(info(backend="nemo_forced_aligner"), _nfa(ctm))
    res = al.align(np.zeros(32000), 16000, tr, "hi")
    assert not res.scored and all(w.conf == 0.0 for w in res.words) and "nfa_unscored" in res.notes
    scored = NFAAligner(info(backend="nemo_forced_aligner"), _nfa([c + " 0.9" for c in ctm])).align(np.zeros(32000), 16000, tr, "hi")
    assert scored.scored and scored.words[0].conf == 0.9
    with pytest.raises(LongformError):
        NFAAligner(info(backend="nemo_forced_aligner"), _nfa(ctm[:2])).align(np.zeros(32000), 16000, tr, "hi")
