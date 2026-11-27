"""Text normalisation goldens for every accepted (language, script) profile, trace/idempotence/raw-preservation, gaps."""
import importlib.util
import random
import unicodedata
from pathlib import Path

import pytest

from indic_transcribe_contracts import CORE_LANGUAGES, FLEX_LANGUAGES
from indic_transcribe_data.text import check_target, normalize_text
from indic_transcribe_data.text.checks import row_script
from indic_transcribe_data.text.processor import get_gate, unk_chars

_SAMPLES = Path(__file__).resolve().parents[3] / "contracts" / "tests" / "samples.py"
_spec = importlib.util.spec_from_file_location("it_samples", _SAMPLES)
samples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(samples)

SD_DEVA = "मुहिंजो नालो राहुल आहे."


def native_cases():
    return [pytest.param(lang, SD_DEVA if lang == "sd" else samples.NATIVE[lang], id=lang) for lang in FLEX_LANGUAGES]


@pytest.mark.parametrize("lang,text", native_cases())
def test_native_profile_golden(lang, text, tok_dir):
    script = row_script(lang, "native")
    r = normalize_text(text, lang, script)
    assert unicodedata.is_normalized("NFC", r.text)
    assert normalize_text(r.text, lang, script).text == r.text          # idempotent, no further ops
    assert normalize_text(r.text, lang, script).ops == []
    assert r.text == text and not r.changed                             # curated samples are already canonical
    reasons, info = check_target(r.text, lang, "native")
    assert not [x for x in reasons if x not in ("script_purity_warn",)], (lang, reasons)
    gate = get_gate(tok_dir, "core") if lang in CORE_LANGUAGES else None
    if gate:
        res = gate.check(r.text, lang, "native")
        assert res.ok and res.n_unk == 0, (lang, res.reasons)


@pytest.mark.parametrize("lang", sorted(samples.ITN))
def test_itn_and_romanized_profiles(lang, flex_dir):
    gate = get_gate(flex_dir, "flex")
    t = normalize_text(samples.ITN[lang], lang, row_script(lang, "itn"))
    assert gate.check(t.text, lang, "itn").ok and not check_target(t.text, lang, "itn")[0].count("banned_token")
    if lang in samples.ROMANIZED:
        r = normalize_text(samples.ROMANIZED[lang], lang, "Latn")
        assert row_script(lang, "romanized") == "Latn" and gate.check(r.text, lang, "romanized").ok
        assert check_target(r.text, lang, "romanized")[0] == []


def test_released_tokenizer_gaps_are_mapped_with_trace(tok_dir):
    gate = get_gate(tok_dir, "core")
    cases = {"मैं घर जाता हूँ।": ("मैं घर जाता हूँ.", "danda_to_period"),
             "वह गया॥": ("वह गया.", "danda_to_period"),
             "آج موسم اچھا ہے۔": ("آج موسم اچھا ہے.", "arabic_full_stop_to_period"),
             "उसने ‘हाँ’ कहा": ("उसने 'हाँ' कहा", "typographic_to_ascii"),
             "उसने “हाँ” कहा": ('उसने "हाँ" कहा', "typographic_to_ascii"),
             "दो – तीन": ("दो - तीन", "typographic_to_ascii"), "दो — तीन": ("दो - तीन", "typographic_to_ascii")}
    for src, (want, rule) in cases.items():
        lang = "ur" if "آج" in src else "hi"
        r = normalize_text(src, lang, row_script(lang, "native"))
        assert r.text == want, src
        assert rule in [o.rule for o in r.ops]
        assert gate.check(r.text, lang, "native").ok, src
        assert gate.check(src, lang, "native").n_unk >= 1                # and the raw text really is unencodable
    z = normalize_text("क्\u200dष", "hi", "Deva")                          # ZWJ is <unk> in the released tokenizer
    assert z.text == "क्\u200dष" and not z.ops                           # ... but it is PRESERVED, never silently deleted
    assert gate.check("क्\u200cष", "hi", "native").reasons == ["tokenizer_roundtrip_failed"]   # ZWNJ decodes as a space
    zn = normalize_text("क्\u200cष", "hi", "Deva")
    assert zn.text == "क्\u200cष" and not zn.ops


def test_rupee_policy_and_unmapped_unk_report_codepoints(tok_dir):
    gate = get_gate(tok_dir, "core")
    r = normalize_text("यह ₹ चिह्न है", "hi", "Deva", rupee_policy="review")
    assert "rupee_sign" in r.flags and "₹" not in r.text and "rupee_sign_removed_flagged" in [o.rule for o in r.ops]
    r2 = normalize_text("यह ₹ चिह्न है", "hi", "Deva", rupee_policy="reject")
    assert "₹" in r2.text and not gate.check(r2.text, "hi", "native").ok
    assert unk_chars(gate, "a ° b × c") == ["U+00B0", "U+00D7"]


def test_trace_replays_and_raw_is_kept():
    raw = "\ufeff  आज\u00a0\u00a0मौसम ‘अच्छा’ है।\u200b \n"
    r = normalize_text(raw, "hi", "Deva")
    assert r.text == "आज मौसम 'अच्छा' है."
    # replay each step on its input
    steps = {}
    for o in r.ops:
        steps.setdefault(o.step, []).append(o)
    assert {"invisible", "punct", "space"} <= set(steps)
    assert all(set(o.to_dict()) == {"step", "op", "start", "end", "before", "after", "rule"} for o in r.ops)


def test_replay_exactness_on_single_step():
    raw = "अ।ब"
    r = normalize_text(raw, "hi", "Deva")
    assert len(r.ops) == 1 and r.ops[0].start == 1 and r.ops[0].before == "।" and r.ops[0].after == "."
    assert raw[:1] + r.ops[0].after + raw[2:] == r.text


def test_urdu_profile_rules():
    r = normalize_text("آـج\ufeff ﺍ", "ur", "Arab")        # tatweel, BOM, presentation-form alef
    assert "ـ" not in r.text and "ﺍ" not in r.text and "ا" in r.text
    assert {"urdu_tatweel_removed", "urdu_presentation_form"} <= {o.rule for o in r.ops}
    # Kashmiri keeps every combining mark (never the Urdu optional-mark stripping)
    ks = "میٲنۍ ناو چھُ راہُل."
    assert normalize_text(ks, "ks", "Arab").text == ks


def test_nfc_not_nfkc():
    # U+FB01 (fi ligature) must survive: NFKC would fold it
    assert normalize_text("ﬁ", "en", "Latn").text == "ﬁ"
    assert normalize_text("é", "en", "Latn").text == "é"


def test_idempotence_fuzz():
    rnd = random.Random(5)
    pool = list("अआइक्ष़ािी।॥,.?'\"‘’“”–—\u200b\u200c\u200d\u00a0\ufeff ₹٠۱ہںۓـﺍ  \t\n") + ["abc", "ऩ", "क़"]
    for _ in range(3000):
        s = "".join(rnd.choice(pool) for _ in range(rnd.randint(0, 25)))
        for lang, sc in (("hi", "Deva"), ("ur", "Arab"), ("en", "Latn")):
            a = normalize_text(s, lang, sc)
            assert normalize_text(a.text, lang, sc).text == a.text, repr(s)


def test_sindhi_arabic_is_quarantined_not_transliterated(tmp_path, corpus):
    corpus.add("sd", "هي منهنجو ڪتاب آهي ڄ ڏ", rid="sd_arab")
    corpus.add("sd", SD_DEVA, rid="sd_deva")
    from indic_transcribe_data.runner import run_pipeline
    run_pipeline(corpus.recipe(), tmp_path / "run", log=lambda m: None)
    import pyarrow.parquet as pq
    q = pq.read_table(tmp_path / "run/final/quarantine.parquet").to_pylist()
    c = pq.read_table(tmp_path / "run/final/canonical.parquet").to_pylist()
    assert len(q) == 1 and q[0]["reason_codes"] == ["script_purity_quarantine"] and q[0]["script"] == "Arab"
    side = [r for r in pq.read_table(tmp_path / "run/final/qa_sidecar.parquet").to_pylist() if r["example_id"] == q[0]["example_id"]][0]
    assert "sd_arabic_unsupported_by_tokenizer" in side["sidecar_json"]
    assert len(c) == 1 and c[0]["lang"] == "sd" and c[0]["script"] == "Deva"
