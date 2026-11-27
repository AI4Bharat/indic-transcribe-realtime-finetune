import copy

import pytest

from indic_transcribe_contracts import validate_canonical_row
from indic_transcribe_contracts.testing.fixtures import golden_canonical_row
from indic_transcribe_data.flex import (FlexValidationProcessor, crosscheck, digit_groups, validate_target,
                                         validate_targets)

NAT = "मैंने कल पांच बजे तीन फाइलें अपलोड कीं।"
ITN = "मैंने कल 5 बजे 3 files अपलोड कीं।"
ROM = "maine kal 5 baje 3 files upload kin."
H = {"derivation": "human"}


def T(**kw):
    base = {"native": {"text": NAT, **H}, "itn": {"text": ITN, **H}, "romanized": {"text": ROM, **H}}
    base.update(kw)
    return base


def codes(rep):
    return set(rep.codes)


def test_consistent_triplet_has_no_findings():
    assert validate_targets("hi", T()).findings == []


def test_native_forbids_digits_all_unicode_decimal_digits():
    for text in ("मैंने 5 बजे", "मैंने ५ बजे", "मैंने ٥ बजे"):
        assert "native_residual_digit" in codes(validate_target(text, "hi", "native", derivation="human"))


def test_itn_allows_latin_and_digits_in_native_text():
    assert validate_target(ITN, "hi", "itn", derivation="human").findings == []


def test_itn_without_native_text_is_wrong_script():
    r = validate_target("I paid 5 rupees", "hi", "itn", derivation="human")
    assert "script_mismatch_hard" in codes(r)


def test_romanized_must_be_latin():
    assert validate_target(ROM, "hi", "romanized", derivation="human").findings == []
    r = validate_target(NAT, "hi", "romanized", derivation="human")
    assert "script_mismatch_hard" in codes(r) and "script_purity_quarantine" in codes(r)
    r = validate_target("maine kal बजे", "hi", "romanized", derivation="human")
    assert codes(r) & {"script_purity_quarantine", "script_purity_warn", "unexpected_script_run"}


def test_untrusted_or_missing_derivation_is_hard_fail():
    for d in ("rule", "model", "hybrid", None):
        assert "target_untrusted_derivation" in codes(validate_target(ITN, "hi", "itn", derivation=d))
    assert not codes(validate_target(ITN, "hi", "itn", derivation="imported_verified"))


def test_modes_names_tuples_and_model_support():
    assert "invalid_mode" in codes(validate_target(NAT, "hi", "mixed_itn", derivation="human"))  # alias is docs-only
    assert "mode_unsupported_for_model" in codes(validate_target(ITN, "hi", "itn", derivation="human", model="core"))
    assert not codes(validate_target(NAT, "hi", "native", derivation="human", model="core"))
    from indic_transcribe_data.flex import FlexReport, validate_mode
    r = FlexReport()
    assert not validate_mode(r, "itn", "hi", "flex", itn_flag=True, romanized_flag=True)
    assert "mode_tuple_invalid" in codes(r)
    assert "language_unsupported_for_model" in codes(validate_target("x", "hne", "native", derivation="human", model="core"))


def test_word_count_ratio_flags_dropped_or_extra_words():
    rep = crosscheck({"native": NAT, "romanized": "maine kal"}, "hi")
    assert "flex_itn_native_length_review" in codes(rep) or "flex_romanized_native_length_review" in codes(rep)
    rep = crosscheck({"native": NAT, "itn": "मैंने"}, "hi")
    assert "flex_itn_native_length_review" in codes(rep) or "flex_romanized_native_length_review" in codes(rep)
    assert not crosscheck({"native": NAT, "itn": ITN, "romanized": ROM}, "hi").findings


def test_number_tokens_must_agree_between_itn_and_romanized():
    rep = crosscheck({"itn": ITN, "romanized": ROM.replace("5", "6")}, "hi")
    assert "flex_number_mismatch_review" in codes(rep)
    assert digit_groups("१२,५०० और 3.5 और ٤٥") == ["12,500", "3.5", "45"]


def test_native_digit_forms_compare_equal_to_ascii():
    assert not crosscheck({"itn": "तीन ३ बजे", "romanized": "teen 3 baje"}, "hi").findings


def test_optional_verbalizer_checks_itn_numbers_against_native():
    verb = lambda n, lang: {"5": ["पांच", "पाँच"], "3": ["तीन"]}.get(n, [])
    assert not crosscheck({"native": NAT, "itn": ITN}, "hi", verbalizer=verb).findings
    bad = crosscheck({"native": NAT.replace("पांच", "सात"), "itn": ITN}, "hi", verbalizer=verb)
    assert "flex_number_mismatch_review" in codes(bad)


def test_itn_changing_native_words_is_flagged():
    rep = crosscheck({"native": NAT, "itn": "बिल्कुल अलग वाक्य है यहाँ"}, "hi")
    assert ("flex_itn_native_content_review" in codes(rep) or "flex_itn_romanized_content_review" in codes(rep))


def test_english_spans_in_itn_missing_from_romanized():
    rep = crosscheck({"itn": "मैंने files upload किया", "romanized": "maine documents bheje"}, "hi")
    assert ("flex_itn_native_content_review" in codes(rep) or "flex_itn_romanized_content_review" in codes(rep))


def test_perso_arabic_uses_wider_romanization_band():
    ur = "میں نے کل فائلیں بھیجیں"
    rom = "main ne kal files bheji" + "n" * 0
    assert not crosscheck({"native": ur, "romanized": rom}, "ur").findings


def _row(mode="itn"):
    r = golden_canonical_row("hi", mode)
    r["text"]["targets"] = {"native": {"text": NAT, "quality": "verified", "derivation": "human"},
                            "itn": {"text": ITN, "quality": "verified", "derivation": "human"},
                            "romanized": {"text": ROM, "quality": "verified", "derivation": "human"}}
    r["text"]["raw"] = r["text"]["canonical"] = r["text"]["targets"][mode]["text"]
    r["language"]["script"] = "Latn" if mode == "romanized" else "Deva"
    r["language"]["bcp47"] = "hi-" + r["language"]["script"]
    return r


def test_processor_clean_rows_stay_valid_and_unchanged():
    p = FlexValidationProcessor()
    out = list(p.process([_row("itn"), _row("romanized"), _row("native")]))
    assert len(out) == 3 and all(validate_canonical_row(o, model="flex") == [] for o in out)
    assert all(o["quality"]["decision"] == "pass" for o in out)


def test_processor_merges_findings_into_decision_and_stays_schema_valid():
    r = _row("itn")
    r["text"]["targets"]["romanized"]["text"] = "maine kal 7 baje 3 files upload kin."
    r["text"]["targets"]["itn"]["derivation"] = "imported_verified"
    out = list(FlexValidationProcessor().process([r]))[0]
    assert out["quality"]["decision"] == "review" and "flex_number_mismatch_review" in out["quality"]["reason_codes"]
    assert validate_canonical_row(out, model="flex") == []
    r2 = _row("native")
    r2["text"]["targets"]["native"]["text"] = "मैंने 5 बजे"
    out2 = list(FlexValidationProcessor().process([r2]))[0]
    assert out2["quality"]["decision"] == "fail" and "native_residual_digit" in out2["quality"]["reason_codes"]
    assert validate_canonical_row(out2) == []


def test_processor_core_model_rejects_flex_modes_and_schema_invalid_rows_go_to_rejects():
    p = FlexValidationProcessor(model="core")
    out = list(p.process([_row("itn")]))[0]
    assert out["quality"]["decision"] == "fail" and "mode_unsupported_for_model" in out["quality"]["reason_codes"]
    bad = _row("itn")
    bad["output_mode"] = "mixed_itn"
    q = FlexValidationProcessor()
    assert list(q.process([bad])) == [] and q.rejects and q.rejects[0][0] is bad


def test_input_rows_are_not_mutated():
    r = _row("itn")
    before = copy.deepcopy(r)
    list(FlexValidationProcessor().process([r]))
    assert r == before
