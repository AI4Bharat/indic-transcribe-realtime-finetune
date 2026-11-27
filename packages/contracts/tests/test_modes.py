import json
from pathlib import Path

import pytest

from indic_transcribe_contracts import (CORE_LANGUAGES, FLEX_LANGUAGES, MODES, get_mode, mode_from_flags,
                                        mode_from_nemo_flags, modes_for, prompt_tokens, resolve_doc_alias)
from indic_transcribe_contracts.modes import PROMPT_LENGTH, prompt_ids, supported_cells


def test_tuples_exact():
    assert MODES["native"].nemo_flags == ("false", "false")
    assert MODES["itn"].nemo_flags == ("true", "false")
    assert MODES["romanized"].nemo_flags == ("false", "true")
    assert set(MODES) == {"native", "itn", "romanized"}


def test_true_true_hard_fails():
    with pytest.raises(ValueError):
        mode_from_flags(True, True)
    with pytest.raises(ValueError):
        mode_from_nemo_flags("true", "true")


@pytest.mark.parametrize("bad", [("True", "false"), ("1", "0"), ("", "false"), ("yes", "no"), (True, False)])
def test_nemo_flags_no_coercion(bad):
    with pytest.raises(ValueError):
        mode_from_nemo_flags(*bad)


def test_mixed_itn_is_alias_only():
    assert resolve_doc_alias("mixed_itn") == "itn"
    with pytest.raises(ValueError):
        get_mode("mixed_itn")


def test_model_modes():
    assert modes_for("core") == ("native",)
    assert modes_for("flex") == ("native", "itn", "romanized")
    with pytest.raises(ValueError):
        prompt_tokens("hi", "itn", "core")
    with pytest.raises(ValueError):
        prompt_tokens("hne", "native", "core")
    assert len(supported_cells("core")) == 25 and len(supported_cells("flex")) == 81


def test_prompt_layout():
    t = prompt_tokens("hi", "native", "core")
    assert t == ("<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", "<|hi|>", "<|hi|>",
                 "<|pnc|>", "<|noitn|>", "<|noromanized|>", "<|notimestamp|>", "<|nodiarize|>")
    assert prompt_tokens("hi", "itn", "flex")[6:8] == ("<|itn|>", "<|noromanized|>")
    assert prompt_tokens("hi", "romanized", "flex")[6:8] == ("<|noitn|>", "<|romanized|>")
    for lang in FLEX_LANGUAGES:
        for mode in MODES:
            assert len(prompt_tokens(lang, mode, "flex")) == PROMPT_LENGTH


@pytest.mark.parametrize("model", ["core", "flex"])
def test_native_prompt_ids_match_released_tokenizer_config(model, gates, assets):
    """The released tokenizer_config.json stores precomputed native prompt ids."""
    cfg = json.loads((Path(assets[model]) / "tokenizer_config.json").read_text())
    g = gates[model]
    assert cfg["prompt_ids_by_lang"], "config carries prompt ids"
    for lang, ids in cfg["prompt_ids_by_lang"].items():
        assert prompt_ids(lang, "native", model, g.spl.piece_to_id) == ids


@pytest.mark.parametrize("model", ["core", "flex"])
def test_slot_substitution_matches_released_code(model, gates):
    """Reference semantics of encode_prompt: itn swaps slot 6 (9->8), romanized slot 7 (11->10)."""
    g = gates[model]
    for lang in (CORE_LANGUAGES if model == "core" else FLEX_LANGUAGES):
        native = g.prompt_ids(lang, "native")
        assert native[:3] == [7, 4, 18] and native[3] == native[4] and native[5:] == [5, 9, 11, 13, 15]
    if model == "flex":
        for lang in FLEX_LANGUAGES:
            n = g.prompt_ids(lang, "native")
            assert g.prompt_ids(lang, "itn") == n[:6] + [8] + n[7:]
            assert g.prompt_ids(lang, "romanized") == n[:7] + [10] + n[8:]
