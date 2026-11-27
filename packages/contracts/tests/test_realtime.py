"""Realtime family: registry, tokenizer lock, zero-<unk> gate, text contract, row schema, extraction.

Every table of ``indic_transcribe_contracts.realtime`` is checked here against the released SentencePiece models with a
real encode (tests that need the files skip when they are not available).
"""
import hashlib
import re
import io
import json
import shutil
import string
import tarfile
import unicodedata

import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail

from indic_transcribe_contracts import (CORE_LANGUAGES, FLEX_LANGUAGES, REALTIME_LANGUAGES, check_realtime_text, hub,
                                        languages_for, load_lock, modes_for, prompt_schema_hash, prompt_tokens,
                                        tokenizer_gate, tokenizer_hash, validate, verify_tokenizer_dir)
from indic_transcribe_contracts import realtime as rt
from indic_transcribe_contracts.testing.fixtures import (GOLDEN_REALTIME_TEXT, fresh, golden_canonical_row,
                                                         golden_realtime_row)
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir, marker_file

from samples import NATIVE, REALTIME_NATIVE

EXPECTED = "as bn brx doi gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur en bho bhb bgc hne".split()
DEVA = "क"   # a carrier letter is not needed for the single-character encode tests


@pytest.fixture(scope="session")
def rt_dir():
    d = find_assets_dir("realtime")
    if d is None:
        skip_or_fail("released realtime tokenizer files not found (set INDIC_TRANSCRIBE_TOKENIZER_DIR=<dir with realtime/>)")
    return d


@pytest.fixture(scope="session")
def gate(rt_dir):
    return rt.RealtimeTokenizerGate(rt_dir)


# ------------------------------------------------------------------------------------------------------------ registry
def test_language_order_is_the_release_order_not_the_flex_order():
    assert list(REALTIME_LANGUAGES) == EXPECTED == list(languages_for("realtime"))
    assert set(REALTIME_LANGUAGES) == set(FLEX_LANGUAGES) and REALTIME_LANGUAGES != FLEX_LANGUAGES
    assert REALTIME_LANGUAGES[:25] == CORE_LANGUAGES and REALTIME_LANGUAGES[25:] == ("bgc", "hne")


def test_native_only_and_no_prompt_tokens():
    assert modes_for("realtime") == ("native",)
    with pytest.raises(ValueError, match="no prompt tokens"):
        prompt_tokens("hi", "native", "realtime")


def test_prompt_index_and_vocabulary_layout():
    assert rt.PROMPT_INDEX == {"as": 63, "bn": 36, "brx": 75, "doi": 76, "gu": 42, "hi": 6, "kn": 43, "ks": 79, "kok": 78,
                               "mai": 84, "ml": 44, "mni": 85, "mr": 41, "ne": 46, "or": 59, "pa": 86, "sa": 87, "sat": 88,
                               "sd": 89, "ta": 39, "te": 40, "ur": 37, "en": 0, "bho": 74, "bhb": 73, "bgc": 72, "hne": 77}
    assert (rt.VOCAB_PER_LANG, rt.NUM_LANGS, rt.BLANK_ID, rt.UNK_ID, rt.MULTISOFTMAX_VOCAB) == (256, 27, 256, 0, 6912)
    assert rt.token_id_offset("as") == 0 and rt.token_id_offset("bn") == 256 and rt.token_id_offset("hne") == 26 * 256
    assert rt.token_id_offset("bgc") == 25 * 256      # bgc precedes hne (the opposite of the flex inventory order)
    with pytest.raises(ValueError):
        rt.token_id_offset("xx")


def test_lock_carries_the_realtime_contract():
    lock = load_lock()
    assert lock["languages"]["realtime"] == EXPECTED and lock["modes"]["model_modes"]["realtime"] == ["native"]
    r = lock["realtime"]
    assert r["tokenizer_files"] == rt.REALTIME_TOKENIZER_SHA256 and len(r["tokenizer_files"]) == 27
    assert r["prompt_index"] == rt.PROMPT_INDEX and r["vocab_per_lang"] == 256 and r["lang_field"] == "target_lang"
    assert r["text_contract"]["apostrophe_languages"] == ["as", "brx", "doi", "or", "pa", "en"]
    th, ph = lock["tokenizer"]["tokenizer_hash"], lock["tokenizer"]["prompt_schema_hash"]
    assert th["realtime"] == tokenizer_hash("realtime") == rt.tokenizer_hash()
    assert ph["realtime"] == prompt_schema_hash("realtime") == rt.prompt_schema_hash()
    assert len({th["core"], th["flex"], th["realtime"]}) == 3 and len({ph["core"], ph["flex"], ph["realtime"]}) == 3


def test_tokenizer_hash_depends_on_every_file_and_on_the_order(monkeypatch):
    base = rt.tokenizer_hash()
    monkeypatch.setitem(rt.REALTIME_TOKENIZER_SHA256, "ta", "0" * 64)
    assert rt.tokenizer_hash() != base


def test_verify_tokenizer_files_reports_missing_wrong_and_extra():
    ok = dict(rt.REALTIME_TOKENIZER_SHA256)
    assert rt.verify_tokenizer_files(ok) == []
    assert rt.verify_tokenizer_files({k: v for k, v in ok.items() if k != "hi"}) == ["missing hi/tokenizer.model"]
    bad = rt.verify_tokenizer_files({**ok, "hi": "0" * 64, "xx": "1" * 64})
    assert len(bad) == 2 and "hi/tokenizer.model: sha256" in bad[0] and "unexpected tokenizer language" in bad[1]


# ---------------------------------------------------------------------------------------------- lock against the files
def test_released_files_match_lock(rt_dir):
    assert verify_tokenizer_dir(rt_dir, "realtime") == [] == rt.verify_tokenizer_dir(rt_dir)
    assert (rt_dir / marker_file("realtime")).is_file()


def test_lock_detects_tamper_and_missing_language(tmp_path, rt_dir):
    for lang in REALTIME_LANGUAGES:
        (tmp_path / lang).mkdir()
        shutil.copy(rt.tokenizer_path(rt_dir, lang), rt.tokenizer_path(tmp_path, lang))
    assert verify_tokenizer_dir(tmp_path, "realtime") == []
    with open(rt.tokenizer_path(tmp_path, "kn"), "ab") as fh:
        fh.write(b"\0")
    problems = verify_tokenizer_dir(tmp_path, "realtime")
    assert len(problems) == 1 and problems[0].startswith("kn/tokenizer.model: sha256")
    with pytest.raises(ValueError, match="does not match the locked release"):
        rt.RealtimeTokenizerGate(tmp_path)
    # one language's model cannot stand in for another's
    shutil.copy(rt.tokenizer_path(rt_dir, "hi"), rt.tokenizer_path(tmp_path, "kn"))
    assert verify_tokenizer_dir(tmp_path, "realtime")
    rt.tokenizer_path(tmp_path, "kn").unlink()
    assert verify_tokenizer_dir(tmp_path, "realtime") == ["missing kn/tokenizer.model"]


def test_released_model_config_agrees_with_the_registry(rt_dir):
    cfg_path = rt_dir / "model_config.yaml"
    if not cfg_path.is_file():
        skip_or_fail("model_config.yaml of the release is not beside the tokenizer files")
    import yaml
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert list(cfg["tokenizer"]["langs"]) == list(REALTIME_LANGUAGES)            # offset order
    assert cfg["train_ds"]["lang_field"] == rt.LANG_FIELD and cfg["num_prompts"] == rt.NUM_PROMPTS
    pd = cfg["train_ds"]["prompt_dictionary"]
    assert {lang: pd[lang] for lang in REALTIME_LANGUAGES} == rt.PROMPT_INDEX
    dec = cfg["decoder"]
    assert (dec["vocab_per_lang"], dec["num_langs"], dec["vocab_size"]) == (rt.VOCAB_PER_LANG, rt.NUM_LANGS, rt.MULTISOFTMAX_VOCAB)


@pytest.mark.parametrize("lang", EXPECTED)
def test_every_model_is_256_piece_bpe_with_unk_zero_and_folding_normaliser(lang, gate):
    sp = gate.sp[lang]
    assert sp.get_piece_size() == 256 and sp.unk_id() == 0 and sp.id_to_piece(0) == "<unk>"
    assert sp.bos_id() == sp.eos_id() == sp.pad_id() == -1          # no control tokens at all
    assert sp.encode("A") == sp.encode("a") and sp.encode("x\u00a0x") == sp.encode("x x")   # case folding + NFKC


# ----------------------------------------------------------------------------------- text-contract tables, per language
@pytest.mark.parametrize("lang", EXPECTED)
def test_apostrophe_and_joiner_tables_are_exact(lang, gate):
    sp = gate.sp[lang]
    assert (rt.UNK_ID not in sp.encode("'")) == (lang in rt.APOSTROPHE_ENCODABLE)
    assert set(rt.APOSTROPHE_LANGUAGES) < set(rt.APOSTROPHE_ENCODABLE)
    assert (rt.UNK_ID not in sp.encode("‍")) == (lang in rt.ZWJ_LANGUAGES)
    # ZWNJ is never representable: the tokenizer's normaliser replaces it by a space
    word = REALTIME_NATIVE[lang].split()[0]
    assert sp.decode(sp.encode(word + "‌" + word)) == word + " " + word


@pytest.mark.parametrize("lang", EXPECTED)
def test_digit_and_latin_coverage_matches_the_documented_exceptions(lang, gate):
    sp = gate.sp[lang]
    digits = "".join(c for c in string.digits if rt.UNK_ID not in sp.encode(c))
    latin = "".join(c for c in string.ascii_lowercase if rt.UNK_ID not in sp.encode(c))
    assert digits == {"en": string.digits, "bho": string.digits, "bhb": string.digits, "mr": "3"}.get(lang, "")
    assert latin == {"en": string.ascii_lowercase, "bhb": string.ascii_lowercase, "mr": "g", "bgc": "acdert",
                     "hne": "acdert"}.get(lang, "")
    # native digits of the language's own script
    from indic_transcribe_contracts import get_language
    native = "".join(c for ds in get_language(lang).digit_sets for c in ds if rt.UNK_ID not in sp.encode(c))
    assert native == ("०१२३४५६७८९" if lang == "bhb" else "")


@pytest.mark.parametrize("lang", EXPECTED)
def test_letters_only_sample_passes_the_gate(lang, gate):
    text = REALTIME_NATIVE[lang]
    assert not any(unicodedata.category(c)[0] in "PSN" for c in text)
    res = gate.check(text, lang)
    assert res.ok and res.n_unk == 0 and res.decoded == text, (lang, res.reasons, res.decoded)
    assert res.prompt_ids == [rt.PROMPT_INDEX[lang]] and all(0 < i < 256 for i in res.ids)
    assert check_realtime_text(text, lang).reasons == []
    off = rt.token_id_offset(lang)
    assert gate.global_ids(text, lang) == [off + i for i in res.ids] and max(gate.global_ids(text, lang)) < 6912


@pytest.mark.parametrize("lang", [x for x in EXPECTED if x not in ("mr", "bho", "bhb", "en")])
def test_core_style_sample_with_full_stop_is_unk(lang, gate):
    """The Core/Flex sample sentences end in an ASCII full stop: unencodable in 23 of the 27 realtime vocabularies."""
    res = gate.check(NATIVE[lang], lang)
    assert "tokenizer_unk" in res.reasons and res.n_unk >= 1
    assert "U+002E" in gate.unk_codepoints(NATIVE[lang], lang)


# ------------------------------------------------------------------------------------------------------------- the gate
def test_gate_reasons(gate):
    assert gate.check("आज मौसम", "xx").reasons == ["language_unsupported_for_model"]
    assert gate.check("आज मौसम", "hi", "itn").reasons == ["mode_unsupported_for_model"]
    assert gate.check("", "hi").reasons == ["empty_target"]
    r = gate.check("आज 5 बजे", "hi")
    assert r.reasons == ["tokenizer_unk"] and r.n_unk == 1 and gate.unk_codepoints("आज 5 बजे", "hi") == ["U+0035"]
    assert gate.check("आज weather अच्छा", "hi").reasons == ["tokenizer_unk"]
    # the tokenizer folds case and applies NFKC: text that is not a fixed point fails the round trip (never silently)
    assert gate.check("The Weather", "en").reasons == ["tokenizer_roundtrip_failed"]
    assert gate.check("the weather", "en").ok
    assert gate.check("ﬁne weather", "en").reasons == ["tokenizer_roundtrip_failed"]      # fi ligature
    assert gate.check("आज  मौसम", "hi").ok                # spaces are pieces: the gate itself does not collapse them
    assert gate.check("क‌ष", "hi").reasons == ["tokenizer_roundtrip_failed"]             # ZWNJ -> space
    assert gate.check("क‍ष", "hi").ok and gate.check("क‍ष", "ta").reasons == ["tokenizer_unk"]
    with pytest.raises(ValueError):
        gate.assert_ok("आज 5", "hi")
    with pytest.raises(ValueError):
        gate.decode([256], "hi")
    with pytest.raises(ValueError):
        rt.RealtimeTokenizerGate(".", "flex")


def test_a_transcript_is_encoded_with_its_own_language_only(gate):
    hi = REALTIME_NATIVE["hi"]
    assert gate.check(hi, "hi").ok and gate.check(hi, "ta").n_unk > 0 and gate.check(hi, "en").n_unk > 0
    assert gate.check(hi, "mr").ok          # same script, different vocabulary: ids differ
    assert gate.encode(hi, "hi") != gate.encode(hi, "mr")


def test_sindhi_vocabulary_is_devanagari_only(gate):
    assert gate.check(REALTIME_NATIVE["sd"], "sd").ok
    assert gate.check(NATIVE["sd"].rstrip("."), "sd").n_unk > 0          # Arabic-script Sindhi


def test_tokenizer_gate_factory(rt_dir):
    g = tokenizer_gate(rt_dir, "realtime")
    assert isinstance(g, rt.RealtimeTokenizerGate) and g.check(REALTIME_NATIVE["ta"], "ta").ok


# -------------------------------------------------------------------------------------------- tokenizer-free text rules
@pytest.mark.parametrize("text,lang,want", [
    ("आज मौसम बहुत अच्छा है", "hi", []),
    ("the weather is very nice today", "en", []),
    ("মই ক'ত থাকো", "as", []),
    ("आज 5 बजे है", "hi", ["native_residual_digit"]),
    ("आज ५ बजे है", "hi", ["native_residual_digit"]),
    ("call me at 5", "en", ["native_residual_digit"]),
    ("आज मौसम बहुत अच्छा है और मैं बाहर जाऊँगा a", "hi", ["script_purity_warn", "latin_in_native_target"]),
    ("दाम ₹ है", "hi", ["symbol_needs_verbalisation"]),
    ("सौ % सही", "hi", ["symbol_needs_verbalisation"]),
    ("tom & jerry", "en", ["symbol_needs_verbalisation"]),
    ("two + two = four", "en", ["symbol_needs_verbalisation"]),
    ("mail me @ home", "en", ["symbol_needs_verbalisation"]),
    ("आज <हँसी> है", "hi", ["annotation_markup"]),
    ("आज {हँसी} है", "hi", ["annotation_markup"]),
    ("*cough* hello", "en", ["annotation_markup"]),
    ("है | हाँ ~ नहीं", "hi", ["punctuation_in_realtime_target"]),   # punctuation, not spoken symbols
    ("(हँसी) ठीक है", "hi", ["annotation_markup"]),                   # parentheses are markup too: never unwrapped
    ("(laughs) okay", "en", ["annotation_markup"]),
    ("brand™ five", "en", ["symbol_needs_verbalisation"]),            # NFKC would write "tm"
    ("پچاس ٪", "ur", ["symbol_needs_verbalisation"]),                 # Arabic percent sign
    ("my name is redacted", "en", ["redacted_token"]),                # any case: English is lower-cased
    ("आज मौसम अच्छा है।", "hi", ["punctuation_in_realtime_target"]),  # encodable in hi, never emitted by the model
    ("hello, world.", "en", ["punctuation_in_realtime_target"]),
    ("रात'", "hi", ["punctuation_in_realtime_target"]),               # hi can encode the apostrophe; not in the contract
    ("don't go", "en", []),
    ("पांच 5", "bho", ["native_residual_digit"]),                     # bho and bhb can encode digits; still gated
    ("पांच 5", "bhb", ["native_residual_digit"]),
    ("   ", "hi", ["empty_target"]),
])
def test_check_realtime_text(text, lang, want):
    assert check_realtime_text(text, lang).reasons == want


def test_check_realtime_text_latin_word_and_unknown_language():
    r = check_realtime_text("आज का weather अच्छा है", "hi").reasons
    assert "latin_in_native_target" in r and "unexpected_script_run" in r
    assert "latin_in_native_target" not in check_realtime_text("आज का weather अच्छा है", "en").reasons
    with pytest.raises(ValueError):
        check_realtime_text("x", "xx")


def test_spoken_symbol_classes():
    for ch in "$₹€%&@#+=×÷°±":
        assert rt.is_spoken_symbol(ch), ch
    for ch in "|~<>[]{}*.,?!-'\"()।_/\\^":
        assert not rt.is_spoken_symbol(ch), ch


# ----------------------------------------------------------------------------------------------------------- row schema
@pytest.mark.parametrize("lang", sorted(GOLDEN_REALTIME_TEXT))
def test_golden_realtime_rows_validate(lang):
    row = golden_realtime_row(lang)
    assert validate("realtime_manifest_row", row) == []
    assert validate("nemo_manifest_row", row, model="realtime") == []       # model dispatch
    assert validate("realtime_manifest_row", row, model="flex") != []
    assert set(row) == {"id", "schema_version", "audio_filepath", "duration", "text", "lang", "source_lang", "target_lang",
                        "taskname", "shard_id", "segment_id", "provenance_ref"}


def test_realtime_row_has_no_aed_fields_and_aed_rows_are_not_realtime_rows():
    row = golden_realtime_row()
    for k, v in (("itn", "false"), ("romanized", "false"), ("pnc", "yes")):
        assert validate("realtime_manifest_row", {**row, k: v}) != []
    aed = fresh("nemo_manifest_row")
    assert validate("nemo_manifest_row", aed, model="realtime") != [] and validate("nemo_manifest_row", row) != []


def test_released_golden_text_passes_the_real_gate(gate):
    for lang, text in GOLDEN_REALTIME_TEXT.items():
        assert gate.check(text, lang).ok, lang


def test_canonical_row_under_the_realtime_model():
    row = golden_canonical_row("hi", "native")
    row["text"]["targets"]["native"]["text"] = row["text"]["canonical"] = row["text"]["raw"] = GOLDEN_REALTIME_TEXT["hi"]
    assert validate("canonical_manifest_row", row, model="realtime") == []
    bad = json.loads(json.dumps(row))
    bad["text"]["targets"]["native"]["text"] = "आज का weather बहुत अच्छा है और मैं बाहर जाऊँगा"
    errs = validate("canonical_manifest_row", bad, model="realtime")
    assert any("latin_in_native_target" in e for e in errs)
    bad["quality"] = {"decision": "quarantine", "reason_codes": ["latin_in_native_target", "script_purity_quarantine", "unexpected_script_run"]}
    assert validate("canonical_manifest_row", bad, model="realtime") == []    # recorded -> a valid quarantined row
    assert validate("canonical_manifest_row", golden_canonical_row("hi", "itn"), model="realtime") != []


def test_run_manifest_and_attestation_accept_the_realtime_family():
    att = fresh("gate_attestation")
    att["model_family"] = "realtime"
    att["unk_rates"] = {"hi": {"rows": 10, "rows_with_unk": 1, "row_rate": 0.1, "tokens": 200, "unk_tokens": 2, "token_rate": 0.01}}
    att["status"] = "UNVERIFIED"          # no survival record yet: a realtime PASS needs one (below)
    assert validate("gate_attestation", att) == []
    att["unk_rates"]["xx"] = att["unk_rates"]["hi"]
    assert validate("gate_attestation", att) != []
    att.pop("unk_rates")
    att["status"] = "PASS"
    lang = {"rows": 100, "quarantined": 10, "rate": 0.1, "judged": True, "within": True,
            "top_reasons": [{"code": "latin_in_native_target", "rows": 8}]}

    def with_hi(e):
        att["survival"] = {"max_quarantine_fraction": 0.2, "min_rows": 20, "languages": {"hi": e}, "pooled": dict(e)}
        return att
    att["transliterated_rows"] = 3
    att["normalizer_revision"] = rt.NORMALIZER_REVISION
    assert validate("gate_attestation", with_hi(lang)) == []
    over = dict(lang, quarantined=60, rate=0.6, within=False)
    assert any("survival_below_threshold" in e for e in validate("gate_attestation", with_hi(over)))     # PASS is impossible
    assert validate("gate_attestation", {**att, "status": "FAIL"}) == []
    assert validate("gate_attestation", {**with_hi(dict(over, within=True)), "status": "FAIL"}) != []    # a lying 'within'
    # too few rows to judge and over the limit: recorded honestly (within False), valid as UNVERIFIED, never as PASS
    few = dict(over, rows=10, quarantined=6, judged=False, within=False)
    assert validate("gate_attestation", {**with_hi(few), "status": "UNVERIFIED"}) == []
    assert any("too few rows to judge" in e for e in validate("gate_attestation", with_hi(few)))
    assert validate("gate_attestation", {**with_hi(dict(few, within=True)), "status": "UNVERIFIED"}) != []
    # pooled must be the sum over the languages
    att["survival"] = {"max_quarantine_fraction": 0.2, "min_rows": 20, "languages": {"hi": lang}, "pooled": dict(lang, rows=200, rate=0.05)}
    assert any("pooled" in e for e in validate("gate_attestation", att))
    # a realtime PASS without the survival record is refused by the consumer-side validator
    att.pop("survival")
    assert any("requires the survival record" in e for e in validate("gate_attestation", att))
    assert validate("gate_attestation", {**att, "status": "UNVERIFIED"}) == []
    with_hi(lang)
    m = fresh("run_manifest")
    m["model"]["family"], m["output_modes"], m["regime"] = "realtime", ["native"], "heads_only"
    assert validate("run_manifest", m) == []
    assert validate("run_manifest", {**m, "regime": "encoder_top_n"}) == []
    assert validate("run_manifest", {**m, "regime": "decoder_only"}) != []
    assert validate("run_manifest", {**m, "flex_modes_unverified": True}) != []
    assert validate("run_manifest", {**m, "output_modes": ["native", "itn"]}) != []


# --------------------------------------------------------------------------------------------------- hub and extraction
def _fake_nemo(path, blobs, *, drop=None, extra_lang=None, order=None, train_ds=None):
    """A tar shaped like the released archive: model_config.yaml + one ``<hash>_tokenizer.model`` per language."""
    langs = {}
    with tarfile.open(path, "w") as tf:
        def add(name, data):
            ti = tarfile.TarInfo("./" + name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for i, lang in enumerate(list(order or REALTIME_LANGUAGES) + ([extra_lang] if extra_lang else [])):
            name = f"{hashlib.md5(lang.encode()).hexdigest()}_tokenizer.model"
            langs[lang] = {"dir": f"tokenizers/{lang}", "type": "bpe", "model_path": f"nemo:{name}"}
            if lang != drop:
                add(name, blobs.get(lang, lang.encode()))
        if train_ds is None:                                                   # what the released config states
            train_ds = {"prompt_dictionary": dict(rt.PROMPT_INDEX), "lang_field": rt.LANG_FIELD}
        add("model_config.yaml", json.dumps({"tokenizer": {"type": "agg", "langs": langs}, **({"train_ds": train_ds} if train_ds else {})}).encode())
    return path


def test_extract_tokenizer_from_the_released_layout(tmp_path, rt_dir):
    blobs = {lang: rt.tokenizer_path(rt_dir, lang).read_bytes() for lang in REALTIME_LANGUAGES}
    nemo = _fake_nemo(tmp_path / "rt.nemo", blobs)
    d = hub.extract_tokenizer(nemo, "realtime", tmp_path / "tok")
    assert sorted(p.name for p in d.iterdir()) == sorted([*REALTIME_LANGUAGES, "model_config.yaml"])
    assert verify_tokenizer_dir(d, "realtime") == [] and rt.RealtimeTokenizerGate(d).check(REALTIME_NATIVE["hi"], "hi").ok


def test_extract_tokenizer_rejects_wrong_missing_and_extra(tmp_path, monkeypatch):
    blobs = {lang: lang.encode() for lang in REALTIME_LANGUAGES}
    monkeypatch.setattr(rt, "REALTIME_TOKENIZER_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()})
    assert hub.extract_tokenizer(_fake_nemo(tmp_path / "ok.nemo", blobs), "realtime", tmp_path / "a")
    with pytest.raises(hub.ModelFetchError, match="does not match the realtime lock"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "bad.nemo", {**blobs, "ta": b"tampered"}), "realtime", tmp_path / "b")
    with pytest.raises(hub.ModelFetchError, match="language 'kn'"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "miss.nemo", blobs, drop="kn"), "realtime", tmp_path / "c")
    with pytest.raises(hub.ModelFetchError, match="tokenizer language"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "extra.nemo", blobs, extra_lang="fr"), "realtime", tmp_path / "d")
    with pytest.raises(hub.ModelFetchError, match="unknown family"):
        hub.extract_tokenizer(tmp_path / "ok.nemo", "ultra", tmp_path / "e")


def test_hub_pin_spec_and_tokenizer_dir(tmp_path, monkeypatch):
    pin = hub.MODEL_PINS["realtime"]
    assert pin["repo"] == "bodhan-ai/indic-transcribe-realtime" and pin["filename"] == "nemo/indic_transcribe_rt.nemo"
    assert len(pin["revision"]) == 40 and len(pin["sha256"]) == 64 and pin["size"] == 2556590080
    assert hub.parse_model_spec("realtime") == "realtime" == hub.parse_model_spec("hf:bodhan-ai/indic-transcribe-realtime")
    blobs = {lang: lang.encode() for lang in REALTIME_LANGUAGES}
    monkeypatch.setattr(rt, "REALTIME_TOKENIZER_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()})
    monkeypatch.setenv("INDIC_TRANSCRIBE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("INDIC_TRANSCRIBE_TOKENIZER_DIR", raising=False)
    nemo = _fake_nemo(tmp_path / "rt.nemo", blobs)
    calls = []

    def dl(**kw):
        calls.append(kw)
        return str(nemo)
    monkeypatch.setitem(hub.MODEL_PINS, "realtime", dict(pin, sha256=hub.sha256_file(nemo), size=nemo.stat().st_size))
    assert hub.fetch_model("realtime", downloader=dl, token_getter=lambda: "t") == nemo
    assert calls[0]["repo_id"] == pin["repo"] and calls[0]["filename"] == pin["filename"] and calls[0]["revision"] == pin["revision"]
    d = hub.tokenizer_dir_for("realtime", fetcher=lambda fam, cache_dir=None: nemo)
    assert (d / "hne" / "tokenizer.model").read_bytes() == b"hne"
    # cached: no second fetch
    assert hub.tokenizer_dir_for("realtime", fetcher=lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched"))) == d
    env = tmp_path / "env" / "realtime" / "as"
    env.mkdir(parents=True)
    (env / "tokenizer.model").write_bytes(b"x")
    monkeypatch.setenv("INDIC_TRANSCRIBE_TOKENIZER_DIR", str(tmp_path / "env"))
    assert hub.tokenizer_dir_for("realtime") == tmp_path / "env" / "realtime"
    with pytest.raises(hub.ModelFetchError, match="unknown family"):
        hub.tokenizer_dir_for("ultra")


def test_regimes_come_from_one_table(monkeypatch):
    from indic_transcribe_contracts import modes
    from indic_transcribe_contracts.schemas import load_schema
    assert set(load_schema("run_manifest")["properties"]["regime"]["enum"]) == set(modes.ALL_REGIMES)
    assert load_lock()["regimes"] == {m: list(r) for m, r in modes.MODEL_REGIMES.items()}
    m = fresh("run_manifest")
    m["model"]["family"], m["output_modes"] = "realtime", ["native"]
    for regime in modes.MODEL_REGIMES["realtime"]:
        assert validate("run_manifest", {**m, "regime": regime}) == []
    for regime in set(modes.ALL_REGIMES) - set(modes.MODEL_REGIMES["realtime"]):
        assert validate("run_manifest", {**m, "regime": regime}) != []
    monkeypatch.setitem(modes.MODEL_REGIMES, "realtime", ("heads_only",))       # the validator reads the table
    assert validate("run_manifest", {**m, "regime": "encoder_top_n"}) != []


def test_redacted_placeholder_and_new_codes():
    from indic_transcribe_contracts.reason_codes import severity
    assert "redacted_token" in check_realtime_text("मेरा नाम REDACTED है", "bgc").reasons
    assert rt.has_redacted("my name is redacted ok") and rt.has_redacted("REDACTED") and not rt.has_redacted("unredactedly")
    assert severity("redacted_token") == "quarantine" and severity("ctc_infeasible_warn") == "warn"
    att = fresh("gate_attestation")
    att["model_family"] = "realtime"
    att["status"] = "UNVERIFIED"
    att["text_policy"] = {"zwnj": "delete", "ctc_infeasible": "warn", "zwnj_deleted_rows": 4, "ctc_infeasible_warned_rows": 2}
    assert validate("gate_attestation", att) == []
    att["text_policy"]["zwnj"] = "strip"
    assert validate("gate_attestation", att) != []


def test_unreachable_repository_error_explains_the_local_route(tmp_path, monkeypatch):
    monkeypatch.setenv("INDIC_TRANSCRIBE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("INDIC_TRANSCRIBE_TOKENIZER_DIR", raising=False)

    def fetcher(fam, cache_dir=None):
        raise hub.ModelFetchError("bodhan-ai/indic-transcribe-realtime: not found on the Hub", "not_found")
    with pytest.raises(hub.ModelFetchError) as e:
        hub.tokenizer_dir_for("realtime", fetcher=fetcher)
    msg = str(e.value)
    assert e.value.kind == "not_found" and "not found on the Hub" in msg
    assert "models.tokenizer.path" in msg and "INDIC_TRANSCRIBE_TOKENIZER_DIR" in msg and "extract_tokenizer" in msg

    def bad(fam, cache_dir=None):
        raise hub.ModelFetchError("sha256 mismatch", "checksum")
    with pytest.raises(hub.ModelFetchError) as e:
        hub.tokenizer_dir_for("realtime", fetcher=bad)
    assert "models.tokenizer.path" not in str(e.value)          # a corrupt download is not an access problem


def test_symbols_nfkc_would_spell_out_and_arabic_percent_are_spoken_symbols():
    for ch in "\u2122\u2116\u338f\u066a\u0609":           # trade mark, numero, square kg, Arabic percent / per-mille
        assert rt.is_spoken_symbol(ch), ch
    assert rt.nfkc_invents_letters("\u2122") and not rt.nfkc_invents_letters("\ufb01") and not rt.nfkc_invents_letters("\u2460")
    assert not rt.is_spoken_symbol("(") and "(" in rt.MARKUP_CHARS and ")" in rt.MARKUP_CHARS


def test_extraction_refuses_a_different_language_order_or_prompt_table(tmp_path, monkeypatch):
    """The order of tokenizer.langs IS the vocabulary layout: checked at extraction, with no model_config.yaml needed beside the files."""
    blobs = {lang: lang.encode() for lang in REALTIME_LANGUAGES}
    monkeypatch.setattr(rt, "REALTIME_TOKENIZER_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()})
    flex_order = list(REALTIME_LANGUAGES[:25]) + ["hne", "bgc"]
    with pytest.raises(hub.ModelFetchError, match="not in the released order"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "o.nemo", blobs, order=flex_order), "realtime", tmp_path / "a")
    good = {"prompt_dictionary": dict(rt.PROMPT_INDEX, fr=9), "lang_field": "target_lang"}
    d = hub.extract_tokenizer(_fake_nemo(tmp_path / "g.nemo", blobs, train_ds=good), "realtime", tmp_path / "b")
    cfg = json.loads((d / "model_config.yaml").read_text())                 # the config is written beside the tokenizers
    assert list(cfg["tokenizer"]["langs"]) == list(REALTIME_LANGUAGES)
    with pytest.raises(hub.ModelFetchError, match="prompt indices"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "p.nemo", blobs, train_ds={"prompt_dictionary": dict(rt.PROMPT_INDEX, hi=7)}),
                              "realtime", tmp_path / "c")
    with pytest.raises(hub.ModelFetchError, match="lang_field"):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "l.nemo", blobs, train_ds={"prompt_dictionary": dict(rt.PROMPT_INDEX), "lang_field": "lang"}),
                              "realtime", tmp_path / "e")


@pytest.mark.parametrize("train_ds,frag", [({"lang_field": "target_lang"}, "prompt_dictionary"),
                                           ({"prompt_dictionary": dict(rt.PROMPT_INDEX)}, "lang_field"),
                                           ({}, "prompt_dictionary"),
                                           ({"prompt_dictionary": {k: v for k, v in rt.PROMPT_INDEX.items() if k != "sat"},
                                             "lang_field": "target_lang"}, "prompt indices")])
def test_extraction_refuses_a_config_that_does_not_state_the_prompt_table_or_language_field(tmp_path, monkeypatch, train_ds, frag):
    """Second review m-g: a config without these fields used to pass silently; nothing could be checked."""
    blobs = {lang: lang.encode() for lang in REALTIME_LANGUAGES}
    monkeypatch.setattr(rt, "REALTIME_TOKENIZER_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()})
    with pytest.raises(hub.ModelFetchError, match=frag):
        hub.extract_tokenizer(_fake_nemo(tmp_path / "x.nemo", blobs, train_ds=train_ds), "realtime", tmp_path / "x")


def test_require_switch_turns_a_tokenizer_skip_into_a_failure(monkeypatch):
    from indic_transcribe_contracts.testing import requires
    monkeypatch.delenv(requires.REQUIRE_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception):
        requires.skip_or_fail("no tokenizers")
    monkeypatch.setenv(requires.REQUIRE_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="may not be skipped"):
        requires.skip_or_fail("no tokenizers")


def test_attestation_is_bound_to_the_normaliser_revision(monkeypatch):
    """A change to the normaliser rules (a revision bump) invalidates attestations made under the old rules."""
    att = fresh("gate_attestation")
    att["model_family"] = "realtime"
    e = {"rows": 100, "quarantined": 0, "rate": 0.0, "judged": True, "within": True, "top_reasons": []}
    att["survival"] = {"max_quarantine_fraction": 0.2, "min_rows": 20, "languages": {"hi": e}, "pooled": dict(e)}
    assert any("requires normalizer_revision" in x for x in validate("gate_attestation", att))
    att["normalizer_revision"], att["transliteration_provenance_sha256"] = rt.NORMALIZER_REVISION, ""
    assert validate("gate_attestation", att) == []
    with_cmd = {**att, "transliteration_provenance_sha256": "a" * 64}
    assert any("transliteration_version" in x for x in validate("gate_attestation", with_cmd))   # which transliterator?
    assert validate("gate_attestation", {**with_cmd, "transliteration_version": "mine v3"}) == []
    monkeypatch.setattr(rt, "NORMALIZER_REVISION", "itdb-rt-v9+" + "0" * 16)        # the rules change
    errs = validate("gate_attestation", att)
    assert any("rebuild it" in x for x in errs)
    assert any("rebuild it" in x for x in validate("gate_attestation", {**att, "status": "UNVERIFIED"}))
    assert load_lock()["realtime"]["text_contract"]["normalizer_revision"] == f"{rt.NORMALIZER_VERSION}+{rt.NORMALIZER_FINGERPRINT}"


def test_normaliser_revision_is_a_readable_version_plus_a_fingerprint_of_the_rules():
    """Second review m-e: the revision is no longer bumped by hand alone. It is NORMALIZER_VERSION (readable) plus
    NORMALIZER_FINGERPRINT, a hash of the normaliser's source and rule tables that the data builder computes and must
    match before it builds anything (tested in packages/data)."""
    assert rt.NORMALIZER_REVISION == f"{rt.NORMALIZER_VERSION}+{rt.NORMALIZER_FINGERPRINT}"
    assert re.fullmatch(r"itdb-rt-v\d+", rt.NORMALIZER_VERSION) and re.fullmatch(r"[0-9a-f]{16}", rt.NORMALIZER_FINGERPRINT)


# second review m-b: brackets outside ASCII and full-width were unwrapped silently
_BRACKETS = ["⟨⟩", "〈〉", "〔〕", "【】", "「」", "『』", "⦅⦆", "❨❩", "⸨⸩", "〖〗", "⌈⌉", "❬❭", "❮❯", "﴾﴿", "༺༻"]


@pytest.mark.parametrize("pair", _BRACKETS)
def test_every_opening_or_closing_bracket_is_annotation_markup(pair):
    for c in pair:
        assert rt.is_markup_char(c), f"U+{ord(c):04X}"
    assert "annotation_markup" in rt.check_realtime_text(f"आज {pair[0]}हँसी{pair[1]} है", "hi").reasons


def test_low_9_and_double_prime_quotation_marks_are_quotes_not_brackets():
    for c in "‚„⹂〝〞〟‘“«":
        assert not rt.is_markup_char(c), f"U+{ord(c):04X}"
