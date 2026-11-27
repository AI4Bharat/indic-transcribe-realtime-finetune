import pytest

from indic_transcribe_contracts import FLEX_LANGUAGES, SCRIPTS, check_target_text, residual_digits, script_purity
from indic_transcribe_contracts.reason_codes import severity
from indic_transcribe_contracts.scripts import script_of
from indic_transcribe_contracts.text_checks import banned_token_hits

from samples import ITN, NATIVE, ROMANIZED


@pytest.mark.parametrize("lang", FLEX_LANGUAGES)
def test_native_samples_pass_text_checks(lang):
    res = check_target_text(NATIVE[lang], lang, "native")
    assert res.reasons == [], (lang, res.reasons)


def test_itn_and_romanized_samples_pass():
    for lang, t in ITN.items():
        assert check_target_text(t, lang, "itn").reasons == [], lang
    for lang, t in ROMANIZED.items():
        assert check_target_text(t, lang, "romanized").reasons == [], lang


@pytest.mark.parametrize("lang", [l for l in FLEX_LANGUAGES if l != "en"])
def test_every_native_script_digit_is_rejected_in_native_mode(lang):
    from indic_transcribe_contracts import get_language
    digits = list(get_language(lang).digit_sets[0]) + ["0", "9"]
    for d in digits:
        res = check_target_text(f"{NATIVE[lang]} {d}", lang, "native")
        assert "native_residual_digit" in res.reasons, (lang, d)


def test_all_unicode_decimal_digits_detected():
    assert residual_digits("a1b१c۵d๕") == ["1", "१", "۵", "๕"]
    assert residual_digits("½ ① x") == []  # No, not Nd: fractions/circled are not decimal digits


def test_itn_mode_allows_digits_romanized_too():
    assert "native_residual_digit" not in check_target_text("मैंने 5 files भेजीं.", "hi", "itn").reasons
    assert "native_residual_digit" not in check_target_text("maine 5 files bheji.", "hi", "romanized").reasons


def test_script_purity_thresholds():
    # 100 Devanagari letters + 4 Latin letters -> 4/104 -> 96.2% (warn band: <99%, >=95%)
    text = "क" * 100 + " " + "ab" + " " + "cd"
    rep = script_purity(text, ("Deva",))
    assert 0.95 <= rep.fraction < 0.99 and rep.max_unexpected_run == 2
    reasons = check_target_text(text, "hi", "native").reasons
    assert "script_purity_warn" in reasons and "script_purity_quarantine" not in reasons
    assert "unexpected_script_run" not in reasons  # runs are 2 graphemes, threshold is 3


def test_quarantine_below_95_and_unexpected_run_of_three():
    reasons = check_target_text("क" * 10 + " xyz", "hi", "native").reasons
    assert "script_purity_quarantine" in reasons and "unexpected_script_run" in reasons
    assert "unexpected_script_run" in check_target_text("क" * 500 + " abc", "hi", "native").reasons
    assert "unexpected_script_run" not in check_target_text("क" * 500 + " abc", "hi", "native",
                                                          code_switch_allowed=True).reasons


def test_wrong_script_for_language():
    assert "script_purity_quarantine" in check_target_text("মোৰ নাম", "hi", "native").reasons  # Bengali in hi
    assert "script_purity_quarantine" in check_target_text("मेरा नाम", "ur", "native").reasons
    assert "script_purity_quarantine" in check_target_text("आज मौसम", "hi", "romanized").reasons


def test_kashmiri_marks_preserved_in_arabic_profile():
    t = "میٲنۍ ناو چھُ راہُل"
    assert script_purity(t, SCRIPTS["Arab"] and ("Arab",)).fraction == 1.0
    assert check_target_text(t, "ks", "native").reasons == []


def test_banned_and_control_and_nfc():
    assert "banned_token" in check_target_text("मेरा REDACTED", "hi", "native").reasons
    assert banned_token_hits("a <|startoftranscript|> b") == ["<|startoftranscript|>"]
    assert "unexpected_control_chars" in check_target_text("आज\x00", "hi", "native").reasons
    assert "unexpected_control_chars" in check_target_text("आज​".replace("​", ""), "hi", "native").reasons
    assert "not_nfc" in check_target_text("é", "en", "native").reasons
    assert "empty_target" in check_target_text("  ", "hi", "native").reasons
    # ZWJ/ZWNJ are legitimate in Indic text
    assert "unexpected_control_chars" not in check_target_text("क्‍ष", "hi", "native").reasons


def test_script_of_and_severity():
    assert script_of("क") == "Deva" and script_of("a") == "Latn" and script_of("ꯑ") == "Mtei" and script_of("ᱡ") == "Olck"
    assert severity("script_purity_quarantine") == "quarantine"
