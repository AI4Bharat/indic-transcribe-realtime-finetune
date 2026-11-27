"""Run on the cluster/container with NeMo 3.1.0 (or 3.0.0):  pytest -m nemo tests/nemo"""
import pytest

pytestmark = pytest.mark.nemo


def test_shim_applies_and_all_five_probes_pass():
    from indic_transcribe_finetune.compat import plugin
    r = plugin.apply()
    assert all(r.flags().values()), r.probes


def test_romanized_prompt_serialisation_and_canary_tokenizer_subclass():
    from indic_transcribe_finetune.compat import plugin
    plugin.apply()
    from nemo.collections.common.prompts.canary2 import Canary2PromptFormatter as F
    assert F.get_template("user").endswith("|itn||romanized||timestamp||diarize|")


def test_casefold_wer():
    from indic_transcribe_finetune.compat import plugin
    plugin.apply()
    from nemo.collections.asr.metrics import wer
    assert wer.edit_distance("A b".split(), "a B".split())["total"] == 0


@pytest.mark.skip(reason="needs released .nemo: ITF_CORE_NEMO / ITF_FLEX_NEMO; parity vs HF transcripts")
def test_released_model_loads_and_greedy_transcripts_match_hf():
    ...


@pytest.mark.skip(reason="TODO on cluster: lang_fallback + max_token_len filter behaviour on real lhotse cuts")
def test_lang_fallback_and_max_token_len_on_real_cuts():
    ...
