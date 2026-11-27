"""Contract mutation suite: every mutant must be rejected before any GPU is allocated."""
import pytest

from indic_transcribe_contracts import validate
from indic_transcribe_contracts.testing import mutations
from indic_transcribe_contracts.testing.fixtures import fresh, golden_canonical_row, golden_nemo_row

TARGET = 10_000
CASES = [
    ("nemo_manifest_row", lambda: golden_nemo_row("hi", "native")),
    ("nemo_manifest_row", lambda: golden_nemo_row("ta", "native")),
    ("nemo_manifest_row", lambda: golden_nemo_row("hi", "itn")),
    ("realtime_manifest_row", lambda: fresh("realtime_manifest_row")),
    ("canonical_manifest_row", lambda: golden_canonical_row("hi", "native")),
    ("canonical_manifest_row", lambda: golden_canonical_row("hi", "romanized")),
    ("qa_sidecar", lambda: fresh("qa_sidecar")),
    ("gate_attestation", lambda: fresh("gate_attestation")),
    ("run_manifest", lambda: fresh("run_manifest")),
    ("license_registry", lambda: fresh("license_registry")),
]


@pytest.mark.parametrize("name,make", CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)])
def test_base_valid_and_all_singles_fail(name, make):
    base = make()
    assert validate(name, base) == []
    singles = mutations.single_mutants(name, base)
    assert singles
    survivors = [m.name for m in singles if not validate(name, m.doc, **m.kw())]
    assert not survivors, survivors[:20]


@pytest.mark.parametrize("name,make", [CASES[0], CASES[4], CASES[3]], ids=["nemo", "canonical", "realtime"])
def test_ten_thousand_mutations_all_fail(name, make):
    base = make()
    muts = mutations.generate(name, base, target=TARGET)
    assert len({repr(m.doc) + repr(m.kwargs) for m in muts}) >= TARGET
    assert validate(name, base) == []
    survivors = [m.name for m in muts if not validate(name, m.doc, **m.kw())]
    assert not survivors, (len(survivors), survivors[:20])


def test_generation_is_deterministic():
    a = mutations.generate("nemo_manifest_row", golden_nemo_row(), target=500)
    b = mutations.generate("nemo_manifest_row", golden_nemo_row(), target=500)
    assert [m.name for m in a] == [m.name for m in b]


def test_mutants_do_not_alias_the_base_row():
    base = golden_nemo_row()
    before = repr(base)
    mutations.generate("nemo_manifest_row", base, target=300)
    assert repr(base) == before


def test_semantic_mutants_present_for_required_corruptions():
    names = {m.name for m in mutations.single_mutants("nemo_manifest_row", golden_nemo_row())}
    for must in ("semantic:both_flags_true", "semantic:native_ascii_digit", "semantic:banned_redacted",
                 "semantic:core_itn", "semantic:lang_mismatch_source"):
        assert must in names
    names = {m.name for m in mutations.single_mutants("realtime_manifest_row", fresh("realtime_manifest_row"))}
    for must in ("semantic:ascii_digit", "semantic:latin_word_in_native", "semantic:single_latin_letter",
                 "semantic:currency_symbol", "semantic:angle_markup", "semantic:core_model", "semantic:lang_mismatch_target"):
        assert must in names
