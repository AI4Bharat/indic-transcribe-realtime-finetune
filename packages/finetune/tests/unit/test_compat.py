import pytest

from indic_transcribe_finetune.adapters import contracts
from indic_transcribe_finetune.compat import capabilities as cap
from indic_transcribe_finetune.errors import CapabilityError, UntestedRuntimeError


def test_version_policy():
    assert cap.check_runtime_version("3.1.0") == "canonical"
    assert cap.check_runtime_version("3.0.0") == "compatible"
    assert cap.check_runtime_version("3.1.0+cu124") == "canonical"
    for v in ("2.8.0rc0", "3.2.0", "2.7.3"):
        with pytest.raises(UntestedRuntimeError, match="not a tested runtime"):
            cap.check_runtime_version(v)
        assert cap.check_runtime_version(v, allow_untested=True) == "untested-allowed"
    with pytest.raises(UntestedRuntimeError, match="not installed"):
        cap.check_runtime_version(None)


def test_require_fails_loudly():
    r = cap.RuntimeReport("3.1.0", "canonical", {"lang_fallback": cap.ProbeResult("lang_fallback", False, "nope")})
    with pytest.raises(CapabilityError, match="lang_fallback: nope"):
        cap.require(r, ["lang_fallback", "aggregate_tokenizer"])


def test_flag_names_match_decision_d2():
    assert set(cap.FLAGS) == {"aggregate_tokenizer", "romanized_prompt_slot", "lang_fallback",
                              "max_token_len_filter", "casefold_validation_wer"}


def test_plugin_import_never_applies(monkeypatch):
    monkeypatch.delenv("ITF_PLUGIN_NO_AUTOAPPLY", raising=False)     # no env switch needed any more
    import importlib
    from indic_transcribe_finetune.compat import plugin
    importlib.reload(plugin)
    assert plugin.report() is None


def test_contracts_adapter_fallback():
    assert contracts.mode_prompt_tuple("native") == (False, False)
    assert contracts.mode_prompt_tuple("itn") == (True, False)
    assert contracts.mode_prompt_tuple("romanized") == (False, True)
    with pytest.raises(ValueError):
        contracts.mode_prompt_tuple("mixed_itn")
    assert "hi" in contracts.languages("core") and len(contracts.languages("flex")) == 27
    assert contracts.model_modes("core") == ("native",)
    assert contracts.prompt_schema_hash("core") != contracts.prompt_schema_hash("flex")


def test_tokenizer_identity_detects_lock_mismatch():
    h, problems = contracts.tokenizer_identity("core", {contracts.SPL_FILE: "0" * 64, contracts.MULTI_FILE: "1" * 64})
    assert len(h) == 64
    assert (len(problems) == 2) if contracts.SOURCE == "contracts" else problems == []
