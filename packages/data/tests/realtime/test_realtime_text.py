"""Realtime text contract: normaliser (table-driven), per-language gate with real SentencePiece encodes, text stage,
transliteration, survival gate, packing. All text here is self-written; nothing comes from a benchmark."""
from __future__ import annotations

import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail
import yaml

from indic_transcribe_contracts import REALTIME_LANGUAGES, validate
from indic_transcribe_contracts import realtime as rt
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.cli import main
from indic_transcribe_data.config import RecipeError, parse_recipe
from indic_transcribe_data.testing.synth import default_recipe_doc, synth_speechlike, write_wav
from indic_transcribe_data.text.realtime import normalize_realtime
from indic_transcribe_data.text.translit import transliteration_problem

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("it_samples", HERE.parents[2] / "contracts" / "tests" / "samples.py")
samples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(samples)


@pytest.fixture(scope="session")
def rt_dir():
    d = find_assets_dir("realtime")
    if d is None:
        skip_or_fail("released realtime tokenizer files not found (set INDIC_TRANSCRIBE_TOKENIZER_DIR)")
    return d


@pytest.fixture(scope="session")
def gate(rt_dir):
    return rt.RealtimeTokenizerGate(rt_dir)


# ---------------------------------------------------------------------------------------------- normaliser, no tokenizer
CASES = [
    # (language, raw, normalised)                                  punctuation goes, in every language
    ("hi", "नमस्ते, दुनिया! क्या हाल है?", "नमस्ते दुनिया क्या हाल है"),
    ("hi", "आज मौसम अच्छा है।", "आज मौसम अच्छा है"),               # danda is encodable in hi; the model never emits it
    ("hi", "वह गया॥ फिर | आया", "वह गया फिर आया"),
    ("hi", "उसने “हाँ” कहा — और ‘ना’ भी…", "उसने हाँ कहा और ना भी"),
    ("hi", "राम-श्याम दोनों आए; ठीक: है", "राम श्याम दोनों आए ठीक है"),
    ("hi", "राम।श्याम", "राम श्याम"),                               # only an apostrophe joins; other marks separate
    # apostrophe between two letters in a language that does not write it: deleted, the word stays ONE word
    ("bn", "ক'রে হ'ল", "করে হল"),
    ("bn", "ক’রে", "করে"),
    ("hi", "हो'ल", "होल"),
    ("mr", "त्या'च", "त्याच"),
    ("bho", "का'हे", "काहे"),
    ("as", "কʼত ক´ত ক＇ত", "ক'ত ক'ত ক'ত"),                        # U+02BC (a letter), U+00B4 (NFKC would mangle it), full-width
    # parentheses are annotation markup: never unwrapped (the text stage quarantines the row)
    ("hi", "(हँसी) ठीक है।", "(हँसी) ठीक है"),
    ("en", "(laughs) Okay.", "(laughs) okay"),
    # NFKC may not invent letters: the sign stays (row quarantined), nothing becomes "tm" / "kg" / "no"
    ("en", "Brand™ No№ five ㎏", "brand™ no№ five ㎏"),
    ("ur", "پچاس ٪", "پچاس ٪"),                                      # Arabic percent sign is read aloud: kept, row quarantined
    # joiners that join nothing (emoji sequences, word edges) and variation selectors go
    ("hi", "ठीक 👨\u200d👩\u200d👧 है", "ठीक है"),
    ("hi", "ठीक है\u200d", "ठीक है"),
    ("en", "ok 👍\ufe0f", "ok"),
    ("hi", "रात' को", "रात को"),                                    # hi can encode the apostrophe, the model does not emit it
    ("bn", "আমি আজ বাজারে গিয়েছিলাম।", "আমি আজ বাজারে গিয়েছিলাম"),
    ("ur", "آج موسم اچھا ہے۔ کیا؟ ہاں، ٹھیک؛", "آج موسم اچھا ہے کیا ہاں ٹھیک"),
    ("ta", "நான், இன்று. சென்றேன்!", "நான் இன்று சென்றேன்"),
    ("en", "Hello, World! It's 'fine'.", "hello world it's fine"),
    ("en", "The dogs' bowls; “quoted” text - done...", "the dogs' bowls quoted text done"),
    ("en", "ﬁne  day today\t ok", "fine day today ok"),         # NFKC ligature, NBSP, tab
    ("en", "rock ’n’ roll", "rock n roll"),                          # an opening apostrophe is treated as a quote
    ("as", "মই ক'ত থাকো, হ’ব?", "মই ক'ত থাকো হ'ব"),                  # orthographic apostrophe kept, typographic -> ASCII
    ("brx", "आं 'थांनाय' गो", "आं थांनाय गो"),                       # quotes go
    ("brx", "आं थांनाय गो'", "आं थांनाय गो'"),                       # the word-final apostrophe stays
    ("pa", "ਅੱਜ ਮੌਸਮ ਵਧੀਆ ਹੈ।", "ਅੱਜ ਮੌਸਮ ਵਧੀਆ ਹੈ"),
    ("hi", "﻿आज​ मौसम­", "आज मौसम"),                  # invisible characters
    # never touched: digits, Latin, spoken symbols, markup, joiners (the text stage quarantines the row instead)
    ("hi", "आज 5 बजे, ५ मिनट", "आज 5 बजे ५ मिनट"),
    ("hi", "आज का Weather अच्छा है.", "आज का Weather अच्छा है"),    # Latin in a non-English row is not even case-folded
    ("hi", "दाम ₹500 है, 50% छूट + कर", "दाम ₹500 है 50% छूट + कर"),
    ("hi", "आज [हँसी] <शोर> {उम} *खाँसी* (ताली) है", "आज [हँसी] <शोर> {उम} *खाँसी* (ताली) है"),
    ("en", "Tom & Jerry @ home #1", "tom & jerry @ home #1"),
    ("kn", "ಕ‌ಷ ಕ‍ಷ", "ಕ‌ಷ ಕ‍ಷ"),
    ("hi", "...?!", ""),
]


@pytest.mark.parametrize("lang,raw,want", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_normaliser_table(lang, raw, want):
    r = normalize_realtime(raw, lang)
    assert r.text == want
    again = normalize_realtime(r.text, lang)
    assert again.text == r.text and again.ops == []                    # idempotent, and a fixed point has no ops
    assert unicodedata.is_normalized("NFC", r.text)
    assert r.changed == (raw != want)


def test_ambiguous_quote_is_flagged_not_guessed():
    r = normalize_realtime("'the dogs' bones'", "en")          # which apostrophe closes the quotation?
    assert "ambiguous_apostrophe" in r.flags
    for clean in ("'hello' there", "the dogs' bones", "it's 'fine'", "rock ’n’ roll"):
        assert normalize_realtime(clean, "en").flags == set(), clean
    assert normalize_realtime("'the dogs' bones'", "hi").flags == set()      # no apostrophes kept there: nothing to decide


def test_every_edit_is_traced_and_letters_digits_symbols_survive():
    raw = "Dr. Rao’s “BIG” plan: 3 steps & 50% more!"
    r = normalize_realtime(raw, "en")
    assert r.text == "dr rao's big plan 3 steps & 50% more"
    rules = {o.rule for o in r.ops}
    assert {"lowercase", "punctuation_removed", "apostrophe_to_ascii"} <= rules
    keep = lambda s: sorted(c for c in s.lower() if unicodedata.category(c)[0] in "LN" or rt.is_spoken_symbol(c))
    assert keep(raw) == keep(r.text)                                   # nothing that carries speech was removed
    with pytest.raises(ValueError):
        normalize_realtime("x", "fr")


# ------------------------------------------------------------------------------- per language, real SentencePiece encode
@pytest.mark.parametrize("lang", REALTIME_LANGUAGES)
def test_punctuated_sample_normalises_to_a_gate_clean_target(lang, gate):
    """Core-style sentence (trailing full stop) plus commas, quotes, dashes and a danda: after normalisation the target
    is letters only, has zero <unk> and round-trips exactly in that language's own tokenizer."""
    base = samples.SD_DEVANAGARI if lang == "sd" else samples.NATIVE[lang].rstrip(".")
    words = base.split()
    raw = f"“{words[0]}”, " + " ".join(words[1:]) + (" — " + words[0] if lang != "en" else " - " + words[0]) + ".।?!"
    r = normalize_realtime(raw, lang)
    assert r.text == " ".join(words + [words[0]]).lower() if lang == "en" else r.text == " ".join(words + [words[0]])
    assert not any(unicodedata.category(c)[0] in "PSN" for c in r.text)
    res = gate.check(r.text, lang)
    assert res.ok and res.n_unk == 0 and res.decoded == r.text, (lang, res.reasons)
    assert rt.check_realtime_text(r.text, lang).reasons == []


@pytest.mark.parametrize("lang", REALTIME_LANGUAGES)
def test_apostrophe_rule_agrees_with_the_tokenizer(lang, gate):
    w = (samples.SD_DEVANAGARI if lang == "sd" else samples.NATIVE[lang].rstrip(".").lower()).split()[0]
    r = normalize_realtime(f"{w}’{w} {w}'", lang)
    if lang in rt.APOSTROPHE_LANGUAGES:
        assert r.text == f"{w}'{w} {w}'" and gate.check(r.text, lang).ok          # kept, and encodable
    else:
        assert r.text == f"{w}{w} {w}" and gate.check(r.text, lang).ok            # inside a word: joined; at its end: dropped


@pytest.mark.parametrize("lang,raw", [("hi", "आज मौसम अच्छा है, है ना? हाँ।"), ("en", "Yes, it is. Is it? No!"),
                                      ("bho", "हमार नाम राहुल ह, ठीक बा? हँ।"), ("bhb", "म्हारो नाम राहुल छे.")])
def test_punctuation_the_tokenizer_could_encode_is_still_removed(lang, raw, gate):
    assert any(rt.UNK_ID not in gate.sp[lang].encode(c) for c in raw if unicodedata.category(c)[0] == "P")   # premise
    out = normalize_realtime(raw, lang).text
    assert not any(unicodedata.category(c)[0] == "P" for c in out) and gate.check(out, lang).ok


# ------------------------------------------------------------------------------------------------ transliteration guard
@pytest.mark.parametrize("orig,sup,ok", [
    ("आज का weather अच्छा है", "आज का वेदर अच्छा है", True),
    ("whatsapp पर भेजो", "व्हाट्स ऐप पर भेजो", True),                  # one Latin word may become two
    ("आज का weather अच्छा है", "आज का weather अच्छा है", False),       # still Latin
    ("आज का weather अच्छा है", "कल का वेदर अच्छा था", False),          # rewrote words that had no Latin
    ("आज का weather अच्छा है", "आज का अच्छा है", False),               # dropped the word
    ("आज का weather अच्छा है", "", False),
    ("मैं office जा रहा हूँ", "मैं कल ऑफिस नहीं जा रहा हूँ", False),   # words added where no Latin word stood
    ("मैं office जा रहा हूँ", "मैं ऑफिस जा रहा हूँ अभी", False),       # words added at the end
    ("मैं office जा रहा हूँ", "मैं एक दो तीन चार जा रहा हूँ", False),   # more than two words for one Latin word
    ("ok thanks", "ओके थैंक्स", True),
    ("ok thanks", "ओके", False),                                       # a Latin word left unwritten
    ("है weather है office", "है वेदर है ऑफिस", True),                # repeated anchors
])
def test_transliteration_guard(orig, sup, ok):
    assert (transliteration_problem(orig, sup) is None) == ok


# ---------------------------------------------------------------------------------------------------- recipe validation
def _doc(tok, sources=None, **kw):
    src = sources or [{"id": "s", "format": "jsonl", "path": "m.jsonl", "language": "hi", "license_id": "CC0-1.0"}]
    return default_recipe_doc("t", src, str(tok), model="realtime", **kw)


def test_recipe_rules_for_the_realtime_family(rt_dir):
    load = lambda d: parse_recipe(yaml.safe_dump(d, allow_unicode=True))
    r = load(_doc(rt_dir, backhalf=True))
    assert r.models.tokenizer.model == "realtime" and r.text.max_tokens == 1000
    assert r.text.survival.max_quarantine_fraction == 0.20 and r.text.survival.min_rows == 20
    d = _doc(rt_dir)
    d["processors"][2]["_target_"] = "itdb.processors.ScriptAwareNormalizer"
    with pytest.raises(RecipeError, match="RealtimeTextNormalizer"):
        load(d)
    for key, val, frag in (("mode", "itn", "native-only"), ("code_switch_allowlist", True, "code_switch_allowlist")):
        d = _doc(rt_dir)
        d["sources"][0][key] = val
        with pytest.raises(RecipeError, match=frag):
            load(d)
    d = _doc(rt_dir, backhalf=True)
    d["processors"][-1]["formats"] = ["flat", "shar"]
    with pytest.raises(RecipeError, match="SHAR is not emitted"):
        load(d)
    d = _doc(rt_dir)
    d["text"] = {"survival": {"max_quarantine_fraction": 1.5}}
    with pytest.raises(RecipeError):
        load(d)
    core = find_assets_dir("core")
    if core is not None:   # the realtime stage and the transliteration hook do not exist for core/flex
        c = default_recipe_doc("t", _doc(rt_dir)["sources"], str(core), model="core")
        c["processors"][2]["_target_"] = "itdb.processors.RealtimeTextNormalizer"
        with pytest.raises(RecipeError, match="realtime family only"):
            load(c)
        c = default_recipe_doc("t", _doc(rt_dir)["sources"], str(core), model="core")
        c["text"] = {"transliteration": {"command": ["x"], "version": "x"}}
        with pytest.raises(RecipeError, match="realtime family only"):
            load(c)


# ------------------------------------------------------------------------------------------------- the pipeline, end to end
class Corpus:
    def __init__(self, root: Path):
        self.root, self.rows, self.rng, self.n = root, {}, np.random.default_rng(11), 0
        (root / "audio").mkdir(parents=True)

    def add(self, lang, text, dur=4.0, **extra):
        rid = f"u{self.n:04d}"
        self.n += 1
        write_wav(self.root / f"audio/{rid}.wav", synth_speechlike(dur, self.rng), 16000)
        self.rows.setdefault(lang, []).append({"id": rid, "audio_filepath": f"audio/{rid}.wav", "text": text, **extra})
        return rid

    def run(self, tok, name="run", *, text=None, formats=None, expect=None):
        srcs = []
        for lang, rows in self.rows.items():
            mp = self.root / f"m_{lang}.jsonl"
            mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            srcs.append({"id": f"s_{lang}", "format": "jsonl", "path": str(mp), "audio_root": str(self.root), "language": lang,
                         "license_id": "CC0-1.0", "redistribution_allowed": True})
        doc = default_recipe_doc(name, srcs, str(tok), model="realtime", backhalf=True)
        doc["text"].update(text or {})
        doc["processors"][-1]["split_ratios"] = {"train": 0.6, "dev": 0.2, "test": 0.2}
        if formats:
            doc["processors"][-1]["formats"] = formats
        rp = self.root / f"{name}.yaml"
        rp.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        run = self.root / name
        rc = main(["run", str(rp), "--run-dir", str(run)])
        if expect is not None:
            assert rc == expect, rc
        rows = {}
        for part in ("canonical", "quarantine"):
            for r in pq.read_table(run / "final" / f"{part}.parquet").to_pylist():
                rows[json.loads(r["row_json"])["source"]["source_record_id"]] = (part, r)
        return run, rows


HI = "आज मौसम बहुत अच्छा है"


def _by_text(run):
    out = {}
    for part in ("canonical", "quarantine"):
        for r in pq.read_table(run / "final" / f"{part}.parquet").to_pylist():
            out[json.loads(r["row_json"])["text"]["raw"]] = (part, r)
    return out


@pytest.fixture(scope="module")
def mixed(tmp_path_factory, rt_dir):
    """One corpus with every row class the text stage distinguishes."""
    c = Corpus(tmp_path_factory.mktemp("rt"))
    raws = {
        "clean": "आज मौसम बहुत अच्छा है, है ना? हाँ।",
        "clean2": "मैं कल बाजार जाऊंगा और फल खरीदूंगा.",
        "clean3": "यह किताब मेरे दोस्त ने मुझे दी थी!",
        "digit": "मैं कल 5 बजे आऊंगा",
        "native_digit": "मैं कल ५ बजे आऊंगा",
        "latin": "आज का weather बहुत अच्छा है",
        "latin_field": "कल office में meeting है",
        "latin_bad_field": "कल फिर office जाना है",
        "symbol": "दाम सौ ₹ है और छूट दस % है",
        "markup": "आज [हँसी] मौसम अच्छा है",
        "paren": "(हँसी) ठीक है",
        "trademark": "यह ब्रांड™ अच्छा है",
        "internal_apos": "वह हो'ल गया और फिर वापस घर आया",
        "only_punct": "... ?!",
        "zwnj": "आज मौसम अच्‌छा है",
        "other_script": "आज மழை मौसम बहुत अच्छा है और मैं बाहर जाऊंगा खेलने",
        "en_clean": "The Weather is Very Nice today, isn't it?",
        "en_digit": "Call me at 5 pm.",
        "bho_digit": "हमार नाम राहुल ह आ उमिर 5 बा",
    }
    for k, t in raws.items():
        lang = k.split("_")[0] if k.split("_")[0] in ("en", "bho") else "hi"
        extra = {}
        if k == "latin_field":
            extra = {"text_native": "कल ऑफिस में मीटिंग है।"}
        if k == "latin_bad_field":
            extra = {"text_native": "कल फिर office जाना है"}
        c.add(lang, t, **extra)
    c.add("hi", "यह वाक्य अपनी आवाज़ से बहुत ज़्यादा लंबा है क्योंकि इसमें शब्द ही शब्द भरे हुए हैं और आवाज़ बहुत छोटी है " * 2, dur=1.2)
    # 14 of 20 rows are bad on purpose, so the survival limit is raised here; exit 2 = UNVERIFIED (no NeMo interpreter for the read-back)
    run, _ = c.run(rt_dir, text={"survival": {"max_quarantine_fraction": 1.0, "min_rows": 20}}, expect=2)
    return run, raws, _by_text(run)


EXPECT = {
    "clean": ("canonical", [], "आज मौसम बहुत अच्छा है है ना हाँ"),
    "digit": ("quarantine", ["native_residual_digit", "tokenizer_unk"], "मैं कल 5 बजे आऊंगा"),
    "native_digit": ("quarantine", ["native_residual_digit", "tokenizer_unk"], "मैं कल ५ बजे आऊंगा"),
    "latin": ("quarantine", ["latin_in_native_target", "script_purity_quarantine", "tokenizer_unk", "unexpected_script_run"], "आज का weather बहुत अच्छा है"),
    "latin_field": ("canonical", [], "कल ऑफिस में मीटिंग है"),
    "latin_bad_field": ("quarantine", ["latin_in_native_target", "script_purity_quarantine", "tokenizer_unk", "transliteration_rejected", "unexpected_script_run"], "कल फिर office जाना है"),
    "symbol": ("quarantine", ["symbol_needs_verbalisation", "tokenizer_unk"], "दाम सौ ₹ है और छूट दस % है"),
    "markup": ("quarantine", ["annotation_markup", "tokenizer_unk"], "आज [हँसी] मौसम अच्छा है"),
    "paren": ("quarantine", ["annotation_markup", "tokenizer_unk"], "(हँसी) ठीक है"),
    "trademark": ("quarantine", ["symbol_needs_verbalisation", "tokenizer_unk"], "यह ब्रांड™ अच्छा है"),
    "internal_apos": ("canonical", [], "वह होल गया और फिर वापस घर आया"),
    "only_punct": ("quarantine", ["empty_target", "punctuation_in_realtime_target", "tokenizer_unk"], "... ?!"),
    "zwnj": ("quarantine", ["text_join_control_unrepresentable"], "आज मौसम अच्‌छा है"),
    "other_script": ("quarantine", ["script_purity_quarantine", "tokenizer_unk"], None),
    "en_clean": ("canonical", [], "the weather is very nice today isn't it"),
    "en_digit": ("quarantine", ["native_residual_digit"], "call me at 5 pm"),            # en can encode digits: still gated
    "bho_digit": ("quarantine", ["native_residual_digit"], "हमार नाम राहुल ह आ उमिर 5 बा"),   # so can bho
}


@pytest.mark.parametrize("key", sorted(EXPECT))
def test_text_stage_decisions(key, mixed):
    run, raws, rows = mixed
    part, r = rows[raws[key]]
    want_part, want_codes, want_text = EXPECT[key]
    codes = [c for c in r["reason_codes"] if not c.startswith(("rate_", "duration_", "audio_", "snr_", "speech_", "boundary_", "bandwidth_"))]
    assert (part, codes) == (want_part, want_codes), (key, part, r["reason_codes"])
    if want_text is not None:
        assert r["text"] == want_text
    doc = json.loads(r["row_json"])
    assert doc["text"]["raw"] == raws[key]                              # the original is always kept
    assert validate("canonical_manifest_row", doc, model="realtime") == []


def test_text_longer_than_its_audio_is_ctc_infeasible(mixed):
    run, raws, rows = mixed
    part, r = next(v for k, v in rows.items() if k.startswith("यह वाक्य अपनी"))
    assert part == "quarantine" and "ctc_infeasible" in r["reason_codes"]


def test_transliterated_row_is_tagged_and_traced(mixed):
    run, raws, rows = mixed
    doc = json.loads(rows[raws["latin_field"]][1]["row_json"])
    assert doc["text"]["targets"]["native"]["scheme"] == "user_transliteration"
    assert doc["text"]["raw"] == raws["latin_field"] and doc["text"]["normalizer_revision"] == rt.NORMALIZER_REVISION
    tr = pq.read_table(run / "final" / "edit_traces.parquet").to_pylist()
    ops = next(json.loads(t["ops_json"]) for t in tr if t["edit_trace_ref"] == doc["text"]["edit_trace_ref"])
    assert any(o["rule"] == "transliteration_supplied:manifest_field" and o["after"] == "कल ऑफिस में मीटिंग है" for o in ops)


def test_final_json_attestation_and_report_carry_the_text_gate(mixed):
    run, raws, rows = mixed
    fj = json.loads((run / "final" / "FINAL.json").read_text())
    hi = fj["survival"]["languages"]["hi"]
    assert hi["rows"] == 17 and hi["quarantined"] == 12 and not hi["judged"] and hi["within"]   # the limit is switched off in this fixture
    pooled = fj["survival"]["pooled"]
    assert (pooled["rows"], pooled["quarantined"], pooled["judged"], pooled["within"]) == (20, 14, True, True)
    assert {t["code"] for t in hi["top_reasons"]} >= {"tokenizer_unk", "latin_in_native_target", "native_residual_digit"}
    u = fj["unk_rates"]["hi"]
    assert u["rows"] == 17 and u["rows_with_unk"] == 10 and 0 < u["token_rate"] < 1 and fj["unk_rates"]["en"]["rows_with_unk"] == 0
    assert fj["transliterated_rows"] == 1 and fj["tokenizer"]["model"] == "realtime"
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert validate("gate_attestation", att) == [] and att["model_family"] == "realtime" and att["status"] == "UNVERIFIED"
    assert att["survival"] == fj["survival"] and att["unk_rates"] == fj["unk_rates"] and att["transliterated_rows"] == 1
    assert att["tokenizer_hash"] == rt.tokenizer_hash() and att["model_prompt_schema_hash"] == rt.prompt_schema_hash()
    ev = json.loads((run / "backhalf" / "attestation_evidence.json").read_text())
    assert ev["false"] == [] and ev["unverified"] == ["shard_counts_match"] and ev["invariants"]["tokenizer_zero_unk"]["value"] is True
    html = (run / "backhalf" / "report" / "index.html").read_text()
    assert "Text gate per language" in html and "latin_in_native_target" in html and "too few rows to judge" in html


def test_packed_rows_are_realtime_rows_with_the_language_field(mixed, gate):
    run, raws, rows = mixed
    packed = run / "backhalf" / "packed"
    idx = json.loads((packed / "pack_index.json").read_text())
    assert idx["model"] == "realtime" and idx["config"]["formats"] == ["flat", "nemo_tar"] and not (packed / "shar").exists()
    flat = [json.loads(x) for sp in idx["flat"].values() for x in (packed / sp["manifest"]).read_text(encoding="utf-8").splitlines()]
    tarred = [json.loads(x) for m in packed.rglob("sharded_manifests/manifest_*.json") for x in m.read_text(encoding="utf-8").splitlines()]
    assert len(flat) == len(tarred) == 6 and {r["text"] for r in flat} == {r["text"] for r in tarred}
    for r in flat + tarred:
        assert validate("realtime_manifest_row", r) == [] and r["target_lang"] == r["lang"] == r["source_lang"]
        assert "itn" not in r and "romanized" not in r and "pnc" not in r
        assert gate.check(r["text"], r["target_lang"]).ok                              # zero <unk>, exact round trip
    assert all(isinstance(r["shard_id"], int) for r in tarred)
    assert {r["target_lang"] for r in flat} == {"hi", "en"}
    cfg = yaml.safe_load((run / "backhalf" / "input_cfg.nemo_tar.yaml").read_text())   # a list NeMo loads as it is
    assert cfg and all(e["type"] == "nemo_tarred" for e in cfg)
    status = json.loads((run / "backhalf" / "gate_attestation.json").read_text())["status"]
    # 0 for a matching PASS, 2 for a matching UNVERIFIED one (this small fixture: reasons in attestation_evidence.json)
    assert main(["verify-attestation", str(run / "backhalf" / "gate_attestation.json"), str(packed)]) == \
        {"PASS": 0, "UNVERIFIED": 2}[status]


def _latin_corpus(root, n_latin=12, n_clean=8):
    c = Corpus(root)
    clean = ["आज मौसम बहुत अच्छा है", "मैं कल बाजार जाऊंगा", "यह किताब मेरे दोस्त की है", "हम सब साथ में खाना खाएंगे"]
    for i in range(n_clean):
        c.add("hi", clean[i % 4] + " " + ["अभी", "फिर", "यहाँ", "वहाँ", "रोज़", "कभी", "सच", "ज़रूर"][i], dur=3.0)
    for i in range(n_latin):
        c.add("hi", ["कल office जाना है", "आज meeting है", "weather अच्छा है"][i % 3] + " " + ["अभी", "फिर", "यहाँ", "वहाँ"][i % 4] * (1 + i // 4), dur=3.0)
    return c


def test_survival_gate_fails_the_build_on_a_60_percent_latin_corpus(tmp_path, rt_dir, capsys):
    c = _latin_corpus(tmp_path / "c")
    run, _ = c.run(rt_dir, expect=1)                                    # FAIL, not UNVERIFIED
    err = capsys.readouterr().err
    assert "SURVIVAL GATE: hi: 12 of 20 rows (60%) were quarantined, above the limit of 20%" in err
    assert "latin_in_native_target (12 rows)" in err and "docs/data/realtime_text.md" in err
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["status"] == "FAIL" and validate("gate_attestation", att) == []
    hi = att["survival"]["languages"]["hi"]
    assert (hi["rows"], hi["quarantined"], hi["judged"], hi["within"]) == (20, 12, True, False)
    assert att["survival"]["max_quarantine_fraction"] == 0.2            # the threshold is recorded
    ev = json.loads((run / "backhalf" / "attestation_evidence.json").read_text())
    assert "survival_below_threshold" in ev["false"] and len(ev["survival_failures"]) == 2      # the language, and all rows pooled
    assert not (run / "backhalf" / "split_registry.json").exists()      # nothing is committed for a failed build
    # the threshold is configurable; raising it is visible in the attestation
    run2, _ = c.run(rt_dir, "loose", text={"survival": {"max_quarantine_fraction": 0.7, "min_rows": 20}}, expect=2)
    att2 = json.loads((run2 / "backhalf" / "gate_attestation.json").read_text())
    assert att2["status"] == "UNVERIFIED" and att2["survival"]["max_quarantine_fraction"] == 0.7
    assert att2["survival"]["languages"]["hi"]["within"] is True


def test_transliteration_command_recovers_the_rows(tmp_path, rt_dir, capsys):
    hook = [sys.executable, str(HERE / "translit_hook.py")]
    c = _latin_corpus(tmp_path / "c")
    run, _ = c.run(rt_dir, text={"transliteration": {"command": hook, "version": "test-hook"}}, expect=2)
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["survival"]["languages"]["hi"]["quarantined"] == 0 and att["transliterated_rows"] == 12
    texts = {r["text"] for r in pq.read_table(run / "final" / "canonical.parquet").to_pylist()}
    assert any("ऑफिस" in t for t in texts) and not any(rt.is_latin_letter(ch) for t in texts for ch in t)
    # a hook that rewrites the sentence is refused row by row: the rows stay quarantined and the gate fails
    run2, _ = c.run(rt_dir, "bad", text={"transliteration": {"command": hook + ["rewrite"], "version": "test-hook"}}, expect=1)
    q = pq.read_table(run2 / "final" / "quarantine.parquet").to_pylist()
    assert len(q) == 12 and all("transliteration_rejected" in r["reason_codes"] for r in q)
    assert all("office" in r["text"] or "meeting" in r["text"] or "weather" in r["text"] for r in q)   # original text kept


def test_make_fixture_realtime_runs_end_to_end(tmp_path, rt_dir):
    fx = tmp_path / "fx"
    from indic_transcribe_data.testing.synth import write_corpus
    write_corpus(fx, n=20, seed=7, model="realtime")        # what `itdb make-fixture --model realtime` calls (that choice exists in the Realtime repository only)
    assert main(["validate-recipe", str(fx / "recipe.yaml")]) == 0
    assert main(["run", str(fx / "recipe.yaml"), "--run-dir", str(fx / "run")]) == 2
    assert main(["backhalf", str(fx / "run"), str(tmp_path / "again"), "--model", "core"]) == 3    # family comes from FINAL.json
    att = json.loads((fx / "run" / "backhalf" / "gate_attestation.json").read_text())
    assert att["model_family"] == "realtime" and sum(v["quarantined"] for v in att["survival"]["languages"].values()) == 0


def test_pack_refuses_shar_for_realtime():
    from indic_transcribe_data.pack.build import PackConfig, PackError, pack_dataset
    with pytest.raises(PackError, match="SHAR is not emitted"):
        pack_dataset([], ".", "unused", PackConfig(model="realtime"))


# ------------------------------------------------------------------------------------- opt-in switches and REDACTED
def test_zwnj_delete_normaliser_keeps_the_word_count(gate):
    for lang, w in (("kn", "ಕನ್ನಡ\u200cದಲ್ಲಿ ಇದೆ"), ("te", "తెలుగు\u200cలో ఉంది"), ("hi", "आज मौसम अच्\u200cछा है")):
        kept, gone = normalize_realtime(w, lang), normalize_realtime(w, lang, "delete")
        assert "\u200c" in kept.text and kept.ops == []                          # default: untouched
        assert gone.text == w.replace("\u200c", "") and [o.rule for o in gone.ops] == ["zwnj_deleted"]
        assert len(gone.text.split()) == len(w.split())                          # the tokenizer's own ZWNJ -> space would add a word
        assert len(gate.decode(gate.encode(w, lang), lang).split()) == len(w.split()) + 1
        assert gate.check(gone.text, lang).ok and normalize_realtime(gone.text, lang, "delete").ops == []


def test_switches_are_realtime_only(rt_dir):
    core = find_assets_dir("core")
    if core is None:
        skip_or_fail("core tokenizer files not available")
    for key, val in (("zwnj", "delete"), ("ctc_infeasible", "warn")):
        c = default_recipe_doc("t", _doc(rt_dir)["sources"], str(core), model="core")
        c["text"] = {key: val}
        with pytest.raises(RecipeError, match="realtime family only"):
            parse_recipe(yaml.safe_dump(c))


def _switch_corpus(root):
    c = Corpus(root)
    c.add("hi", "आज मौसम अच्\u200cछा है")
    c.add("hi", "यह वाक्य अपनी आवाज़ से बहुत ज़्यादा लंबा है क्योंकि इसमें शब्द ही शब्द भरे हुए हैं और आवाज़ बहुत छोटी है " * 2, dur=1.2)
    c.add("bgc", "मेरा नाम REDACTED सै")
    c.add("en", "My name is REDACTED today.")
    for t in ("मैं कल बाजार जाऊंगा", "यह किताब मेरे दोस्त की है", "हम सब साथ में खाना खाएंगे"):
        c.add("hi", t)
    return c


def test_defaults_quarantine_zwnj_ctc_and_redacted(tmp_path, rt_dir):
    run, _ = _switch_corpus(tmp_path / "c").run(rt_dir, expect=2)
    rows = _by_text(run)
    codes = lambda frag: next(v for k, v in rows.items() if frag in k)
    assert codes("अच्\u200cछा")[0] == "quarantine" and "text_join_control_unrepresentable" in codes("अच्\u200cछा")[1]["reason_codes"]
    assert "ctc_infeasible" in codes("यह वाक्य अपनी")[1]["reason_codes"]
    for frag in ("REDACTED सै", "REDACTED today"):                         # also in English, where the normaliser lower-cases
        part, r = codes(frag)
        assert part == "quarantine" and "redacted_token" in r["reason_codes"]
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["text_policy"] == {"zwnj": "quarantine", "ctc_infeasible": "quarantine", "zwnj_deleted_rows": 0, "ctc_infeasible_warned_rows": 0}
    assert validate("gate_attestation", att) == []


def test_opt_in_zwnj_delete_and_ctc_warn_are_recorded_in_the_attestation(tmp_path, rt_dir, gate):
    run, _ = _switch_corpus(tmp_path / "c").run(rt_dir, text={"zwnj": "delete", "ctc_infeasible": "warn"}, expect=2)
    rows = _by_text(run)
    part, r = next(v for k, v in rows.items() if "अच्\u200cछा" in k)
    assert part == "canonical" and r["text"] == "आज मौसम अच्छा है" and gate.check(r["text"], "hi").ok
    part, r = next(v for k, v in rows.items() if "यह वाक्य अपनी" in k)
    assert "ctc_infeasible_warn" in r["reason_codes"] and "ctc_infeasible" not in r["reason_codes"] and part == "canonical"
    assert all(v[0] == "quarantine" for k, v in rows.items() if "REDACTED" in k)       # no switch for this one
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["text_policy"] == {"zwnj": "delete", "ctc_infeasible": "warn", "zwnj_deleted_rows": 1, "ctc_infeasible_warned_rows": 1}
    assert validate("gate_attestation", att) == []


# ------------------------------------------------------------------- review fixes: hook protocol, survival, guards
from indic_transcribe_data.text.translit import CommandTransliterator, TransliterationError   # noqa: E402

HOOK = [sys.executable, str(HERE / "translit_hook.py")]


def test_hook_good_program_and_clean_close():
    t = CommandTransliterator(HOOK, 20)
    assert t("a", "hi", "ok thanks") == "ओके थैंक्स" and t("b", "hi", "bye bye") == "बाय बाय"
    t.close()


@pytest.mark.parametrize("mode,frag", [("banner", "has no 'id'"), ("noid", "has no 'id'"), ("shift", "carries id"),
                                       ("double", "more lines than requests"), ("latin1", "not UTF-8")])
def test_hook_that_breaks_the_protocol_is_a_hard_failure_never_a_shifted_reply(mode, frag):
    """One stray stdout line used to pair reply N with request N+1 (and an all-Latin row accepted the wrong text)."""
    import time
    t = CommandTransliterator(HOOK + [mode], 20)
    with pytest.raises(TransliterationError, match=frag):
        for i, text in enumerate(["ok thanks", "bye bye", "ok bye"]):
            t(f"row{i}", "hi", text)
            time.sleep(0.3)                                       # let a second line arrive before the next request
    assert t.proc is None                                         # the program is not left running


def test_hook_double_line_on_the_last_request_is_caught_at_close():
    t = CommandTransliterator(HOOK + ["double"], 5)
    assert t("only", "hi", "ok") == "ओके"
    with pytest.raises(TransliterationError, match="2 lines for 1 requests"):
        t.close()


def test_hook_timeout_instead_of_hanging():
    import time
    t = CommandTransliterator(HOOK + ["silent"], 1.0)
    assert t("r0", "hi", "ok") == "ओके"
    t0 = time.time()
    with pytest.raises(TransliterationError, match="within 1 s"):
        t("r1", "hi", "bye")
    assert time.time() - t0 < 10 and t.proc is None


def test_broken_hook_fails_the_stage_and_packs_nothing(tmp_path, rt_dir):
    c = _latin_corpus(tmp_path / "c", n_latin=4, n_clean=4)
    with pytest.raises(TransliterationError):
        c.run(rt_dir, text={"transliteration": {"command": HOOK + ["banner"], "version": "test-hook"}})
    assert not (tmp_path / "c" / "run" / "final").exists() and not (tmp_path / "c" / "run" / "backhalf").exists()


def _small_langs(root, n_langs_rows):
    c = Corpus(root)
    clean = {"hi": "आज मौसम बहुत अच्छा है", "mr": "आज हवामान खूप चांगले आहे", "ne": "मेरो नाम राहुल हो", "mai": "हमर नाम राहुल अछि"}
    tails = ["अभी", "फिर", "यहाँ", "वहाँ", "रोज़", "कभी", "सच", "ज़रूर", "आज", "कल", "परसों", "सुबह", "शाम", "रात", "दिन", "घर", "बाहर", "पास", "दूर"]
    for lang, (n_bad, n_ok) in n_langs_rows.items():
        for i in range(n_bad):
            c.add(lang, f"{clean[lang]} {tails[i]} 5", dur=3.0)
        for i in range(n_ok):
            c.add(lang, f"{clean[lang]} {tails[n_bad + i]}", dur=3.0)
    return c


def test_survival_small_language_over_the_limit_is_unverified_not_pass(tmp_path, rt_dir, capsys):
    """19 rows, 18 quarantined used to be `judged False, within True` and could PASS. A clean second language gives the
    back half rows for train and dev (it refuses an empty train or dev split); min_rows keeps the pool unjudged too."""
    c = _small_langs(tmp_path / "c", {"hi": (18, 1), "mr": (0, 19)})
    run, _ = c.run(rt_dir, text={"survival": {"min_rows": 100}}, expect=2)
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    hi = att["survival"]["languages"]["hi"]
    assert (hi["rows"], hi["quarantined"], hi["judged"], hi["within"]) == (19, 18, False, False)
    assert not att["survival"]["pooled"]["judged"]
    assert att["status"] == "UNVERIFIED" and validate("gate_attestation", att) == []
    assert validate("gate_attestation", {**att, "status": "PASS"}) != []                 # the consumer refuses a PASS too
    ev = json.loads((run / "backhalf" / "attestation_evidence.json").read_text())
    assert "survival_too_few_rows_to_judge" in ev["unverified"] and ev["survival_failures"] == []
    assert "SURVIVAL GATE (unverified): hi: 18 of 19 rows" in capsys.readouterr().err


def test_survival_pooled_check_fails_many_small_languages(tmp_path, rt_dir, capsys):
    """Four languages with 8 rows each, 20 of 32 rows quarantined: no single language can be judged, the pool can. (Three
    clean rows per language leave the back half rows for train and dev: it refuses an empty train or dev split.)"""
    c = _small_langs(tmp_path / "c", {k: (5, 3) for k in ("hi", "mr", "ne", "mai")})
    run, _ = c.run(rt_dir, expect=1)
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["status"] == "FAIL" and not any(e["judged"] for e in att["survival"]["languages"].values())
    p = att["survival"]["pooled"]
    assert (p["rows"], p["quarantined"], p["judged"], p["within"]) == (32, 20, True, False)
    assert "SURVIVAL GATE: all languages pooled: 20 of 32 rows (62%)" in capsys.readouterr().err


def test_banned_literals_are_checked_before_case_folding(tmp_path, rt_dir):
    c = Corpus(tmp_path / "c")
    c.add("en", "My name is REDACTED today.")
    c.add("en", "there was some [NOISE] here")
    c.add("en", "this is perfectly fine")
    run, _ = c.run(rt_dir)
    rows = _by_text(run)
    assert "redacted_token" in rows["My name is REDACTED today."][1]["reason_codes"]
    assert "banned_token" in rows["there was some [NOISE] here"][1]["reason_codes"]
    assert rows["this is perfectly fine"][0] == "canonical"


def test_max_tokens_cannot_exceed_the_trainer_limit(rt_dir):
    d = _doc(rt_dir)
    d["text"] = {"max_tokens": 1001}
    with pytest.raises(RecipeError, match="cannot exceed 1000"):
        parse_recipe(yaml.safe_dump(d))
    d["text"] = {"max_tokens": 1000}
    parse_recipe(yaml.safe_dump(d))


def test_absolute_input_cfg_resolves_from_any_directory(mixed, tmp_path, monkeypatch):
    """The input_cfg written beside the pack is relative to the back-half directory (it must stay byte-identical wherever
    the run lives); `itdb input-cfg` writes the same entries with absolute paths beside it."""
    run, _, _ = mixed
    rel = yaml.safe_load((run / "backhalf" / "input_cfg.nemo_tar.yaml").read_text())
    monkeypatch.chdir(tmp_path)                                    # anywhere but the back-half directory
    assert not Path(rel[0]["manifest_filepath"]).parent.exists()
    abs_cfg = run / "backhalf" / "input_cfg.nemo_tar.abs.yaml"
    abs_cfg.unlink()
    assert main(["input-cfg", str(run / "backhalf")]) == 0
    ab = yaml.safe_load(abs_cfg.read_text())
    assert len(rel) == len(ab) > 0 and [e["weight"] for e in ab] == [e["weight"] for e in rel]
    for e in ab:                                                   # the leaves are NeMo shard-range patterns: check their directories
        for key in ("manifest_filepath", "tarred_audio_filepaths"):
            assert Path(e[key]).is_absolute() and Path(e[key]).parent.is_dir() and any(Path(e[key]).parent.iterdir())
    assert main(["input-cfg", str(tmp_path)]) == 1


# -------------------------------------------------------------- idempotence in every language; revision in the attestation
_NASTY = ["\u201c{a}\u201d, {b} \u2014 {a}.\u0964?!", "'{a}' {b}\u2019{a} {a}'", "{a}\u200c{b} {a}\u200d{b} \u200d", "\ufeff{a}  {b}\u00a0{a}\t",
          "({a}) [{b}] <{a}> *{b}*", "{a} 5 \u096b % \u20b9 & \u2122 \u066a", "{a}\u02bc{b} {a}\u00b4{b} \uff07{a}", "Hello {a} \ufb01ne WORLD",
          "{a} \U0001f468\u200d\U0001f469 \U0001f44d\ufe0f {b}", "...", "{a}-{b} {a}.{b} {a},{b} {a}\u0964{b}"]


@pytest.mark.parametrize("lang", REALTIME_LANGUAGES)
@pytest.mark.parametrize("zw", ["keep", "delete"])
def test_normalising_a_normalised_row_is_a_no_op_in_every_language(lang, zw):
    """Second pass: same text, zero edits, same flags. Also true for rows the text stage goes on to quarantine."""
    words = (samples.SD_DEVANAGARI if lang == "sd" else samples.NATIVE[lang].rstrip(".")).split()
    a, b = words[0], words[1]
    for raw in [" ".join(words)] + [t.format(a=a, b=b) for t in _NASTY]:
        once = normalize_realtime(raw, lang, zw)
        twice = normalize_realtime(once.text, lang, zw)
        assert twice.text == once.text and twice.ops == [], (lang, raw, once.text, [o.rule for o in twice.ops])
        assert twice.flags <= once.flags


def test_a_row_the_normaliser_cannot_settle_is_quarantined_and_counted_not_a_crash(tmp_path, rt_dir, monkeypatch):
    """Second review N1: one such row used to abort `itdb run` with an AssertionError. Now that row is quarantined with
    normalizer_not_idempotent, counted in FINAL.json and the report, and the rest of the run is packed."""
    from indic_transcribe_data.text import realtime_processor as rp
    real, bad = rp.normalize_realtime, "आज मौसम बहुत अच्छा है"
    monkeypatch.setattr(rp, "normalize_realtime", lambda raw, lang, zw="keep": real(raw + " \u0964", lang, zw)
                        if raw.startswith(bad) else real(raw, lang, zw))   # edits on every pass for that row only
    c = Corpus(tmp_path / "c")
    c.add("hi", bad)
    for t in ("मैं घर जा रहा हूँ", "कल फिर मिलेंगे", "यह किताब अच्छी है"):
        c.add("hi", t)
    run, rows = c.run(rt_dir)
    part, r = next(v for v in rows.values() if json.loads(v[1]["row_json"])["text"]["raw"] == bad)
    assert part == "quarantine" and "normalizer_not_idempotent" in r["reason_codes"]
    assert sum(p == "canonical" for p, _ in rows.values()) == 3
    fj = json.loads((run / "final" / "FINAL.json").read_text())
    assert {t["code"]: t["rows"] for t in fj["survival"]["languages"]["hi"]["top_reasons"]}.get("normalizer_not_idempotent") == 1
    assert "normalizer_not_idempotent" in (run / "backhalf" / "report" / "index.html").read_text()


def test_attestation_records_the_normaliser_revision_and_the_command(tmp_path, rt_dir):
    c = _latin_corpus(tmp_path / "c", n_latin=2, n_clean=4)
    run, _ = c.run(rt_dir, text={"transliteration": {"command": HOOK, "version": "test-hook"}})
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["normalizer_revision"] == rt.NORMALIZER_REVISION and len(att["transliteration_provenance_sha256"]) == 64
    assert validate("gate_attestation", att) == []
    assert any("rebuild it" in e for e in validate("gate_attestation", {**att, "normalizer_revision": "itdb-rt-v0"}))
    run2, _ = c.run(rt_dir, "plain")
    assert json.loads((run2 / "backhalf" / "gate_attestation.json").read_text())["transliteration_provenance_sha256"] == ""


# ------------------------------------------------- idempotence under fuzzing (second review N1); seeded, all 27 languages
#: the two failure classes the second review found: an apostrophe deleted between two combining marks (NFC composes the
#: marks on the next pass), and a ZWJ / ZWNJ next to U+02BC (kept as "between letters", left at a word edge once the
#: U+02BC is mapped to an apostrophe and stripped)
_N1_CASES = [("bn", "কে'া"), ("ta", "ெ'ா"), ("ml", "െ'ാ"), ("kn", "ಿ'ೕ"), ("te", "ె'ౖ"), ("hi", "ٓ'़"), ("hi", "e'́"),
             ("bn", "ক‌ʼ"), ("as", "ௗʼ‍ß"), ("bn", "কে‌‌া"), ("en", "e‍ʼ́")]
_MARKS = "़́̀̈िे्ােো্ாௌാെೀైًٰٓ"
_HOSTILE = ("'’‘‛‚′‵`՚ʼ´＇❛❜׳՛՜″\"“”«»‹›", "‌‍", "  \t", ".,;:!?-—…।॥()[]⟨⟩【】⸨⸩{}<>*", "5५%₹&™", "aZßﬁ",
            "﻿​⁠­️", "\U0001f468\U0001f44d")


def _hostile(rnd, letters):
    pools = [letters, letters, _MARKS] + list(_HOSTILE)
    return "".join(rnd.choice(rnd.choice(pools)) for _ in range(rnd.randint(1, 9)))


@pytest.mark.parametrize("lang,raw", _N1_CASES)
def test_n1_failure_classes_are_now_idempotent(lang, raw):
    for zw in ("keep", "delete"):
        once = normalize_realtime(raw, lang, zw)
        twice = normalize_realtime(once.text, lang, zw)
        assert twice.text == once.text and twice.ops == [], (lang, raw, once.text, [o.rule for o in twice.ops])


def test_normaliser_is_idempotent_on_seeded_hostile_strings():
    """Before the fix this found about 1.5 violations per 1,000 strings (second review N1); now it must find none."""
    import random
    rnd, bad, n = random.Random(20261127), [], 0
    for lang in REALTIME_LANGUAGES:
        letters = "".join(sorted({c for c in (samples.SD_DEVANAGARI if lang == "sd" else samples.NATIVE[lang]) if c.isalpha()}))
        for zw in ("keep", "delete"):
            for _ in range(2000):
                raw = _hostile(rnd, letters)
                once = normalize_realtime(raw, lang, zw)
                twice = normalize_realtime(once.text, lang, zw)
                n += 1
                if twice.text != once.text or twice.ops:
                    bad.append((lang, zw, raw, once.text, twice.text))
    assert not bad, f"{len(bad)} of {n} not idempotent, e.g. {bad[:5]}"


# ------------------------------------- other quote marks between two letters (second review m-a): one rule for all of them
@pytest.mark.parametrize("mark", list("’‘‛‚′‵`՚❛❜׳՛՜'"))
@pytest.mark.parametrize("lang,word,joined,kept", [("bn", "ক{}রে", "করে", None), ("hi", "हो{}ल", "होल", None),
                                                  ("as", "ক{}ত", None, "ক'ত"), ("en", "don{}t", None, "don't")])
def test_every_single_quote_like_mark_between_two_letters_is_an_apostrophe(mark, lang, word, joined, kept):
    r = normalize_realtime(word.format(mark), lang)
    assert r.text == (joined or kept) and r.flags == set(), (lang, mark, r.text)


def test_double_primes_between_letters_are_quotes_not_two_apostrophes():
    for m in "″‶‴":
        assert normalize_realtime(f"ক{m}রে", "as").text == "ক রে"
        assert normalize_realtime(f"ক{m}রে", "bn").text == "ক রে"


@pytest.mark.parametrize("lang", ["hi", "bn", "as", "en"])
def test_an_opening_quote_mark_inside_a_word_that_a_closing_mark_follows_is_ambiguous(lang):
    word = {"hi": "कहा", "bn": "বলল", "as": "ক'লে", "en": "said"}[lang]
    r = normalize_realtime(f"{word}‘{word}’ {word}", lang)          # an opening quote typed without its space, or an apostrophe?
    assert "ambiguous_apostrophe" in r.flags, (lang, r.text)
    assert normalize_realtime(f"{word}‘{word} {word}", lang).flags == set()   # nothing closes it: an apostrophe


@pytest.mark.parametrize("pair", ["⟨⟩", "【】", "⸨⸩", "﴾﴿", "「」", "❮❯"])
def test_non_ascii_brackets_are_kept_for_the_stage_to_quarantine_never_unwrapped(pair):
    raw = f"{pair[0]}हँसी{pair[1]} ठीक है"
    assert normalize_realtime(raw, "hi").text == raw                 # untouched: check_realtime_text flags annotation_markup
    assert "annotation_markup" in rt.check_realtime_text(raw, "hi").reasons


# ------------------------------------- transliteration guard: letter-by-letter acronyms, backtracking (second review m-c)
@pytest.mark.parametrize("orig,sup,ok", [
    ("मैं IIT में पढ़ता हूँ", "मैं आई आई टी में पढ़ता हूँ", True),        # one word per letter of an all-capital token
    ("BJP और ATM", "बी जे पी और ए टी एम", True),
    ("मैं IIT में पढ़ता हूँ", "मैं आई आई टी टी में पढ़ता हूँ", False),     # more words than letters
    ("मैं ok हूँ", "मैं ओ के अब हूँ", False),                             # not all capitals: still at most two words
    ("मैं Ok हूँ", "मैं ओ के अब हूँ", False),
    ("aaj है", "आज है है", True),                                        # the reply ends with the next anchor's word
    ("मैं IIT गया IIT", "मैं आई आई टी गया आई आई टी", True),
])
def test_transliteration_guard_acronyms_and_backtracking(orig, sup, ok):
    assert (transliteration_problem(orig, sup) is None) == ok, transliteration_problem(orig, sup)


# ------------------------------------ transliteration: a user-declared version keys the stage (second review N2)
def test_a_transliteration_command_needs_a_declared_version(tmp_path, rt_dir):
    d = _doc(rt_dir)
    d["text"] = {"transliteration": {"command": HOOK}}
    with pytest.raises(RecipeError, match="text.transliteration.version"):
        parse_recipe(yaml.safe_dump(d))
    d["text"] = {"transliteration": {"version": "x"}}
    with pytest.raises(RecipeError, match="text.transliteration.version"):
        parse_recipe(yaml.safe_dump(d))
    d["text"] = {"transliteration": {"command": HOOK, "version": "my-translit 2026-11 model v3"}}
    assert parse_recipe(yaml.safe_dump(d)).text.transliteration.version == "my-translit 2026-11 model v3"


def test_bumping_the_transliteration_version_reruns_the_text_stage_and_is_attested(tmp_path, rt_dir):
    from indic_transcribe_data.runner import run_pipeline
    c = _latin_corpus(tmp_path / "c", n_latin=2, n_clean=4)
    run, _ = c.run(rt_dir, text={"transliteration": {"command": HOOK, "version": "v1"}})
    rec = parse_recipe((tmp_path / "c" / "run.yaml").read_text())
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert att["transliteration_version"] == "v1" and len(att["transliteration_provenance_sha256"]) == 64
    again = run_pipeline(rec, run, log=lambda *a, **k: None)
    assert all(s.reused for s in again.stages)
    doc = yaml.safe_load((tmp_path / "c" / "run.yaml").read_text())
    doc["text"]["transliteration"]["version"] = "v2"                    # same argv, same files: only the version moved
    bumped = run_pipeline(parse_recipe(yaml.safe_dump(doc, allow_unicode=True)), run, log=lambda *a, **k: None)
    assert not next(s for s in bumped.stages if s.id == "text_normalize").reused
    assert json.loads((run / "backhalf" / "gate_attestation.json").read_text())["transliteration_version"] == "v2"
    bad = {k: v for k, v in att.items() if k != "transliteration_version"}
    assert any("transliteration_version" in e for e in validate("gate_attestation", bad))   # digest without version: refused


def test_hook_that_stops_reading_cannot_block_the_request_for_ever():
    """Second review m-f: a request larger than the pipe buffer, sent to a live program that does not read, used to block
    in stdin.write with no timeout."""
    import time
    t = CommandTransliterator(HOOK + ["deaf"], 1.0)
    t0 = time.time()
    with pytest.raises(TransliterationError, match="could not send"):
        t("r0", "hi", "ok " * 400_000)                             # 1.2 MB, far above a pipe buffer
    assert time.time() - t0 < 10 and t.proc is None


# ------------------------------------------------ the normaliser revision is derived from its rules (second review m-e)
def test_the_recorded_revision_is_computed_from_the_normaliser_and_matches_the_contracts_pin():
    from indic_transcribe_data.text import realtime as nm
    assert nm.REALTIME_NORMALIZER_REVISION == f"{rt.NORMALIZER_VERSION}+{nm.normalizer_fingerprint()}" == rt.NORMALIZER_REVISION, (
        "the realtime normaliser changed: set NORMALIZER_FINGERPRINT in contracts/realtime.py to "
        f"{nm.normalizer_fingerprint()!r}, bump NORMALIZER_VERSION, then itcontracts build-lock")


@pytest.mark.parametrize("what,value", [("APOSTROPHE_LANGUAGES", ()), ("MARKUP_CHARS", frozenset("[]")),
                                        ("_SPOKEN_EXTRA", frozenset("%")), ("is_markup_char", lambda ch: False),
                                        ("nfkc_invents_letters", lambda ch: False)])
def test_a_change_to_a_contracts_rule_table_changes_the_fingerprint(monkeypatch, what, value):
    from indic_transcribe_data.text import realtime as nm
    before = nm.normalizer_fingerprint()
    monkeypatch.setattr(rt, what, value)
    assert nm.normalizer_fingerprint() != before


@pytest.mark.parametrize("what,value", [("_APOSTROPHE_LIKE", frozenset("'")), ("_OPENING_QUOTE", frozenset()),
                                        ("_APOSTROPHE_PRE", {}), ("_punct", lambda t, l: (t, [], set()))])
def test_a_change_to_the_normaliser_itself_changes_the_fingerprint(monkeypatch, what, value):
    from indic_transcribe_data.text import realtime as nm
    before = nm.normalizer_fingerprint()
    monkeypatch.setattr(nm, what, value)
    assert nm.normalizer_fingerprint() != before


def test_a_realtime_recipe_is_refused_when_the_normaliser_does_not_match_the_contracts_pin(rt_dir, monkeypatch):
    monkeypatch.setattr(rt, "NORMALIZER_REVISION", "itdb-rt-v9+" + "0" * 16)
    with pytest.raises(RecipeError, match="NORMALIZER_FINGERPRINT"):
        parse_recipe(yaml.safe_dump(_doc(rt_dir)))
