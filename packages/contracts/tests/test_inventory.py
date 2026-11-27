import json
import unicodedata

import pytest

from indic_transcribe_contracts import (CORE_LANGUAGES, FLEX_LANGUAGES, LANGUAGES, SCRIPTS, expected_scripts,
                                        get_language, is_supported, languages_for)

CORE_EXPECTED = "as bn brx doi gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur en bho bhb".split()


def test_exact_core_and_flex_lists():
    assert list(CORE_LANGUAGES) == CORE_EXPECTED
    assert list(FLEX_LANGUAGES) == CORE_EXPECTED + ["hne", "bgc"]
    assert len(CORE_LANGUAGES) == 25 and len(FLEX_LANGUAGES) == 27
    assert len(set(FLEX_LANGUAGES)) == 27


def test_registry_covers_exactly_flex():
    assert set(LANGUAGES) == set(FLEX_LANGUAGES)


def test_core_excludes_hne_bgc():
    assert not is_supported("hne", "core") and not is_supported("bgc", "core")
    assert is_supported("hne", "flex") and is_supported("bgc", "flex")
    with pytest.raises(ValueError):
        languages_for("ultra")
    with pytest.raises(ValueError):
        get_language("xx")


@pytest.mark.parametrize("code", FLEX_LANGUAGES)
def test_language_record(code):
    lang = get_language(code)
    assert lang.code == code and lang.name and len(lang.iso639_3) == 3 and lang.group
    assert lang.scripts and all(s in SCRIPTS for s in lang.scripts)
    assert lang.bcp47 == f"{code}-{lang.primary_script}"
    assert lang.strip_diacritics is False  # v1: never strip (ks marks are preserved)
    for ds in lang.digit_sets:
        assert len(ds) == 10 and all(unicodedata.category(c) == "Nd" for c in ds)
        assert [unicodedata.digit(c) for c in ds] == list(range(10))
    if lang.primary_script != "Latn":
        assert lang.digit_sets


def test_orthographies_from_decisions():
    assert get_language("kok").scripts == ("Deva",)
    assert get_language("ks").scripts == ("Arab",)
    assert get_language("sd").scripts == ("Deva", "Arab") and get_language("sd").bcp47 == "sd-Deva"
    assert get_language("mni").scripts == ("Mtei",)
    assert get_language("sat").scripts == ("Olck",)
    assert get_language("en").scripts == ("Latn",)


def test_script_assignments():
    expected = {"as": "Beng", "bn": "Beng", "gu": "Gujr", "pa": "Guru", "or": "Orya", "ta": "Taml", "te": "Telu",
                "kn": "Knda", "ml": "Mlym", "ur": "Arab"}
    for k, v in expected.items():
        assert get_language(k).primary_script == v
    for k in "brx doi hi mai mr ne sa bho bhb hne bgc kok".split():
        assert get_language(k).primary_script == "Deva"


def test_expected_scripts_by_mode():
    assert expected_scripts("hi", "native") == ("Deva",)
    assert expected_scripts("hi", "itn") == ("Deva", "Latn")
    assert expected_scripts("hi", "romanized") == ("Latn",)
    assert expected_scripts("en", "itn") == ("Latn",)
    with pytest.raises(ValueError):
        expected_scripts("hi", "mixed_itn")


def test_script_ranges_are_disjoint_and_ordered():
    seen = []
    for prof in SCRIPTS.values():
        for lo, hi in prof.ranges:
            assert lo <= hi
            seen.append((lo, hi, prof.code))
    seen.sort()
    for (a_lo, a_hi, a), (b_lo, b_hi, b) in zip(seen, seen[1:]):
        assert a_hi < b_lo, f"overlap {a} {b}"


def test_registry_checked_into_lock():
    from indic_transcribe_contracts import load_lock
    lock = load_lock()
    assert lock["languages"]["core"] == CORE_EXPECTED
    assert lock["languages"]["flex"] == CORE_EXPECTED + ["hne", "bgc"]
