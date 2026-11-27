import pytest

from indic_transcribe_contracts import (CORE_LANGUAGES, FLEX_LANGUAGES, SCRIPTS, TOKENIZER_LOCK, TokenizerGate,
                                        tokenizer_hash, verify_tokenizer_dir)
from indic_transcribe_contracts.tokenizer_lock import SPL_FILE, VOCAB_SIZE, sha256_file

from samples import ITN, KNOWN_UNK_PUNCTUATION, NATIVE, ROMANIZED, SD_STANDARD


def test_vocab_constants():
    assert VOCAB_SIZE == 7152


@pytest.mark.parametrize("model", ["core", "flex"])
def test_released_files_match_lock(model, assets):
    assert verify_tokenizer_dir(assets[model], model) == []


def test_shared_multilingual_differs_spl():
    assert TOKENIZER_LOCK["core"]["tokenizer_multilingual.model"] == TOKENIZER_LOCK["flex"]["tokenizer_multilingual.model"]
    assert TOKENIZER_LOCK["core"][SPL_FILE] != TOKENIZER_LOCK["flex"][SPL_FILE]
    assert tokenizer_hash("core") != tokenizer_hash("flex")


def test_lock_detects_tamper(tmp_path, assets):
    for f in ("tokenizer_spl_tokens.model", "tokenizer_multilingual.model"):
        (tmp_path / f).write_bytes((assets["core"] / f).read_bytes())
    assert verify_tokenizer_dir(tmp_path, "core") == []
    with open(tmp_path / SPL_FILE, "ab") as fh:
        fh.write(b"\0")
    problems = verify_tokenizer_dir(tmp_path, "core")
    assert problems and "tokenizer_spl_tokens.model" in problems[0]
    with pytest.raises(ValueError):
        TokenizerGate(tmp_path, "core")
    # core files do not satisfy the flex lock
    (tmp_path / SPL_FILE).write_bytes((assets["core"] / SPL_FILE).read_bytes())
    assert verify_tokenizer_dir(tmp_path, "flex")
    (tmp_path / SPL_FILE).unlink()
    assert any("missing" in p for p in verify_tokenizer_dir(tmp_path, "core"))


@pytest.mark.parametrize("model", ["core", "flex"])
def test_vocab_size_and_layout(model, gates):
    g = gates[model]
    assert g.vocab_size == 7152 and g.spl_size == 1152 and g.multi_size == 6000


@pytest.mark.parametrize("model", ["core", "flex"])
def test_every_language_has_token_in_released_spl(model, gates):
    """Verify every inventory code has a <|xx|> token in that model's spl tokenizer."""
    g = gates[model]
    langs = CORE_LANGUAGES if model == "core" else FLEX_LANGUAGES
    ids = {}
    for code in langs:
        tid = g.lang_token_id(code)
        assert tid != g.spl.unk_id(), f"{code} missing from {model}"
        assert g.spl.id_to_piece(tid) == f"<|{code}|>"
        ids[code] = tid
    assert len(set(ids.values())) == len(langs)


def test_core_spl_lacks_hne_bgc(gates):
    g = gates["core"]
    assert g.lang_token_id("hne") == g.spl.unk_id() and g.lang_token_id("bgc") == g.spl.unk_id()
    assert g.check(NATIVE["hi"], "hne").reasons == ["language_unsupported_for_model"]


def test_lang_ids_in_lock_match_tokenizers(gates):
    from indic_transcribe_contracts import load_lock
    lock = load_lock()["tokenizer"].get("lang_token_ids", {})
    assert lock, "lock must carry language token ids"
    for model, table in lock.items():
        for code, tid in table.items():
            assert gates[model].lang_token_id(code) == tid


@pytest.mark.parametrize("lang", FLEX_LANGUAGES)
def test_zero_unk_native_sample_flex(lang, gates):
    res = gates["flex"].check(NATIVE[lang], lang, "native")
    assert res.ok, (lang, res.reasons, res.unk_positions, res.decoded)
    assert res.n_unk == 0 and res.decoded == NATIVE[lang].strip()


@pytest.mark.parametrize("lang", CORE_LANGUAGES)
def test_zero_unk_native_sample_core(lang, gates):
    res = gates["core"].check(NATIVE[lang], lang, "native")
    assert res.ok, (lang, res.reasons, res.decoded)


@pytest.mark.parametrize("lang", sorted(ITN))
def test_itn_samples(lang, gates):
    assert gates["flex"].check(ITN[lang], lang, "itn").ok


@pytest.mark.parametrize("lang", sorted(ROMANIZED))
def test_romanized_samples(lang, gates):
    assert gates["flex"].check(ROMANIZED[lang], lang, "romanized").ok


def test_core_rejects_flex_modes(gates):
    assert gates["core"].check(ITN["hi"], "hi", "itn").reasons == ["mode_unsupported_for_model"]
    assert gates["core"].check(ROMANIZED["hi"], "hi", "romanized").reasons == ["mode_unsupported_for_model"]


def test_unk_is_detected(gates):
    res = gates["flex"].check("आज ሴ है", "hi")
    assert not res.ok and "tokenizer_unk" in res.reasons and res.n_unk >= 1


@pytest.mark.parametrize("ch", KNOWN_UNK_PUNCTUATION)
def test_released_tokenizer_cannot_encode_these_punctuation_marks(ch, gates):
    """Finding: danda, curly quotes, dashes and the rupee sign are <unk> (README)."""
    assert "tokenizer_unk" in gates["flex"].check(f"आज मौसम अच्छा है{ch}", "hi").reasons


def test_sindhi_standard_letters_are_unk(gates):
    res = gates["flex"].check(SD_STANDARD, "sd")
    assert "tokenizer_unk" in res.reasons and res.n_unk >= 4


def test_roundtrip_detects_normalisation_changes(gates):
    # SentencePiece NFKC folds the fi ligature and circled digits; the gate must flag it.
    res = gates["flex"].check("ﬁle ①", "en")
    assert "tokenizer_roundtrip_failed" in res.reasons


def test_empty_text_fails(gates):
    assert not gates["flex"].check("", "hi").ok


def test_decode_range_and_prompt(gates):
    g = gates["flex"]
    with pytest.raises(ValueError):
        g.decode([VOCAB_SIZE])
    with pytest.raises(ValueError):
        g.decode([-1])
    with pytest.raises(ValueError):
        g.assert_ok("ሴ", "hi")
    assert g.assert_ok(NATIVE["hi"], "hi").prompt_ids[:3] == [7, 4, 18]


def test_text_ids_are_offset_into_multilingual_range(gates):
    ids = gates["flex"].encode(NATIVE["hi"])
    assert all(1152 <= i < 7152 for i in ids)
