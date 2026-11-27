from collections import Counter

import numpy as np
import pytest

from lfhelpers import SRC, make_processor, run
from indic_transcribe_contracts import validate_canonical_row
from indic_transcribe_data.longform import (AlignerInfo, AlignerRegistry, LongformConfig, LongformError, LongformProcessor,
                                             NFAAligner)
from indic_transcribe_data.longform import synthetic as syn

SEEDS = range(4)


def _rows(fault, sentences, vocab, seed):
    rng = np.random.default_rng(seed)
    tx, em = syn.inject(fault, sentences, vocab, rng, offset_sec=float(2 + 2 * seed))
    proc = make_processor(em, vocab)
    return proc, run(proc, tx, em)


def test_clean_input_is_review_at_best_never_pass(sentences, vocab):
    proc, rows = _rows(None, sentences, vocab, 0)
    assert rows and {r["quality"]["decision"] for r in rows} == {"review"}
    assert all(validate_canonical_row(r) == [] for r in rows)
    assert all(not s["auto_accept"] for s in proc.sidecars)
    assert proc.reports[-1]["transcript_reconstructs"] is True
    # segments are the same recording, same split group, within D-5 limits
    assert len({r["grouping"]["split_group_id"] for r in rows}) == 1
    assert all(r["audio"]["duration"] <= 30.0 for r in rows)


def test_automatic_acceptance_cannot_be_enabled():
    with pytest.raises(LongformError):
        LongformConfig(automatic_acceptance=True)
    with pytest.raises(LongformError):
        LongformConfig(hard_max_sec=38.0)


@pytest.mark.parametrize("fault", syn.FAULTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_fault_injection_never_auto_accepts(fault, seed, sentences, vocab):
    proc, rows = _rows(fault, sentences, vocab, seed)
    assert all(r["quality"]["decision"] in ("review", "quarantine", "fail") for r in rows)
    assert all(validate_canonical_row(r) == [] for r in rows)
    # diagnostic: the corrupted recording must be *flagged*, not merely held at the default review level
    flagged = [r for r in rows if r["quality"]["reason_codes"] or r["quality"]["decision"] != "review"]
    assert flagged or proc.reports[-1]["status"] != "review", f"{fault} seed {seed} produced no flag at all"


@pytest.mark.parametrize("fault", ["silence", "music", "wrong_language"])
def test_total_mismatch_is_quarantined_wholesale(fault, sentences, vocab):
    _, rows = _rows(fault, sentences, vocab, 0)
    assert rows and {r["quality"]["decision"] for r in rows} == {"quarantine"}
    assert all("alignment_low_confidence" in r["quality"]["reason_codes"] for r in rows)


def test_unregistered_aligner_emits_no_rows_and_a_hard_fail_report(sentences, vocab):
    em = syn.speech(sentences[0], vocab, np.random.default_rng(0))
    proc = make_processor(em, vocab)
    proc.aligner_id = "not-registered"
    assert run(proc, sentences[0], em) == []
    assert proc.reports[-1]["reason_codes"] == ["alignment_unregistered_aligner"] and proc.reports[-1]["status"] == "fail"
    proc2 = make_processor(em, vocab, lang="ta")  # aligner bound to ta only; hi record refused
    assert run(proc2, sentences[0], em, lang="hi") == []


def test_unscored_nfa_output_is_quarantined(sentences):
    text = " ".join(sentences[:2])
    words = text.split()
    ctm = "\n".join(f"u 1 {0.5 + i * 0.5:.2f} 0.40 {w}" for i, w in enumerate(words))
    info = AlignerInfo("nfa", "nemo_forced_aligner", "sha256:" + "b" * 64, "Apache-2.0", "none", frozenset({"hi"}))
    reg = AlignerRegistry()
    reg.register(NFAAligner(info, lambda a, sr, w: ctm))
    proc = LongformProcessor(reg, "nfa")
    audio = np.zeros(int((len(words) * 0.5 + 3) * 16000), dtype=np.float32)
    rows = list(proc.process([{"recording_id": "r", "language": "hi", "transcript": text, "audio": audio, "source": SRC}]))
    assert rows and {r["quality"]["decision"] for r in rows} == {"quarantine"}


def test_native_digits_in_a_transcript_are_a_hard_fail_not_acceptance(sentences, vocab):
    text = sentences[0].replace("मौसम", "मौसम 25")
    v = syn.make_vocab(text, *sentences)
    em = syn.speech(text, v, np.random.default_rng(0))
    rows = run(make_processor(em, v), text, em)
    assert rows[0]["quality"]["decision"] == "fail" and "native_residual_digit" in rows[0]["quality"]["reason_codes"]
    assert validate_canonical_row(rows[0]) == []


def test_invalid_mode_and_bad_sample_rate_are_hard_failures(sentences, vocab):
    em = syn.speech(sentences[0], vocab, np.random.default_rng(0))
    proc = make_processor(em, vocab)
    with pytest.raises(ValueError):
        run(proc, sentences[0], em, mode="mixed_itn")
    assert run(proc, sentences[0], em, sample_rate=8000) == []
    assert proc.reports[-1]["reason_codes"] == ["audio_wrong_sample_rate"]


def test_row_ids_are_deterministic_and_offsets_in_samples(sentences, vocab):
    _, a = _rows(None, sentences, vocab, 0)
    _, b = _rows(None, sentences, vocab, 0)
    assert [r["segment_id"] for r in a] == [r["segment_id"] for r in b]
    for r in a:
        assert r["audio"]["num_samples"] == pytest.approx(r["audio"]["duration"] * 16000, abs=0.5)


def test_ids_follow_the_run_directory_interface(sentences, vocab):
    import re
    _, rows = _rows(None, sentences, vocab, 0)
    for r in rows:
        assert re.fullmatch(r"rec-[0-9a-f]{24}", r["recording_id"]) and re.fullmatch(r"seg-[0-9a-f]{24}", r["segment_id"])
        assert r["example_id"] == r["segment_id"] + ".native"
        assert r["grouping"]["split_group_id"] == "grp-" + r["recording_id"]
        assert r["grouping"]["duplicate_cluster_id"] == "dup-" + r["segment_id"]
