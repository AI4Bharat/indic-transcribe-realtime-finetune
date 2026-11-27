"""Realtime registry, model identity and loader."""
import copy
import hashlib

import pytest

from indic_transcribe_finetune.adapters import contracts
from indic_transcribe_finetune.errors import ModelValidationError
from indic_transcribe_finetune.models.loader import inspect_nemo, validate_model
from indic_transcribe_finetune.realtime import registry as R
from indic_transcribe_finetune.realtime.identity import config_problems, is_realtime_config, nemo_is_realtime

from rt_helpers import make_rt_nemo, rt_config, tokenizer_bytes


def test_registry_shape():
    assert len(R.LANGUAGES) == 27 == len(set(R.LANGUAGES)) and R.VOCAB_SIZE == 6912
    assert set(R.PROMPT_INDEX) == set(R.LANGUAGES) == set(R.TOKENIZER_SHA256)
    assert len(set(R.PROMPT_INDEX.values())) == 27 and max(R.PROMPT_INDEX.values()) < R.NUM_PROMPTS
    assert all(len(h) == 64 for h in R.TOKENIZER_SHA256.values()) and len(set(R.TOKENIZER_SHA256.values())) == 27
    assert R.LOOKAHEADS == (47, 23, 15, 7, 3, 1, 0) and R.default_lookaheads() == (47, 7, 0)
    assert R.chunk_ms(47) == 3840 and R.chunk_ms(0) == 80


def test_cell_mode_roundtrip_and_validation():
    assert R.cell_mode("ctc", 7) == "ctc-k7" and R.parse_cell_mode("rnnt-k47") == ("rnnt", 47)
    with pytest.raises(ValueError):
        R.cell_mode("rnnt", 5)
    with pytest.raises(ValueError):
        R.cell_mode("aed", 0)


def test_tokenizer_identity_lock():
    good = {R.tokenizer_file(l): h for l, h in R.TOKENIZER_SHA256.items()}
    h, problems = R.tokenizer_identity(good)
    assert problems == [] and h == R.locked_tokenizer_hash() == contracts.locked_tokenizer_hash("realtime")
    bad = dict(good, **{"hi.model": "0" * 64})
    del bad["ta.model"]
    h2, problems = contracts.tokenizer_identity("realtime", bad)
    assert h2 != h and len(problems) == 2 and any("hi.model" in p for p in problems) and any("'ta'" in p for p in problems)


def test_registry_agrees_with_the_contracts_package():
    from indic_transcribe_contracts import realtime as CR
    assert R.LANGUAGES == tuple(CR.REALTIME_LANGUAGES) and R.PROMPT_INDEX == CR.PROMPT_INDEX
    assert R.TOKENIZER_SHA256 == CR.REALTIME_TOKENIZER_SHA256 and R.locked_tokenizer_hash() == CR.tokenizer_hash()
    assert R.prompt_schema_hash() == CR.prompt_schema_hash()
    assert (R.VOCAB_PER_LANG, R.NUM_PROMPTS, R.VOCAB_SIZE) == (CR.VOCAB_PER_LANG, CR.NUM_PROMPTS, CR.MULTISOFTMAX_VOCAB)
    assert R.LANGUAGES.index("bgc") < R.LANGUAGES.index("hne")


def test_run_manifest_accepts_every_realtime_regime():
    from indic_transcribe_contracts import schemas
    from indic_transcribe_finetune.realtime.config import REGIMES
    enum = schemas.load_schema("run_manifest")["properties"]["regime"]["enum"] if hasattr(schemas, "load_schema") else None
    if enum is not None:
        assert set(REGIMES) <= set(enum)


def test_tokenizer_hash_depends_on_language_order():
    files = {R.tokenizer_file(l): h for l, h in R.TOKENIZER_SHA256.items()}
    swapped = dict(files, **{"as.model": files["bn.model"], "bn.model": files["as.model"]})
    assert R.tokenizer_identity(swapped)[0] != R.locked_tokenizer_hash()


def test_contracts_seam_dispatches_realtime():
    assert "realtime" in contracts.FAMILIES and contracts.languages("realtime") == R.LANGUAGES
    assert contracts.model_modes("realtime") == ("native",) and len(contracts.role_files("realtime")) == 27
    assert contracts.prompt_schema_hash("realtime") == R.prompt_schema_hash()
    assert set(contracts.role_files("core")) == {"spl_tokens", "multilingual"}


def test_identity_accepts_released_layout():
    assert config_problems(rt_config()) == [] and is_realtime_config(rt_config())


@pytest.mark.parametrize("mutate,needle", [
    (lambda c: c["tokenizer"].update(langs=dict(reversed(list(c["tokenizer"]["langs"].items())))), "order"),
    (lambda c: c["encoder"].update(att_context_size=[[96, 47]]), "att_context_size"),
    (lambda c: c["encoder"].update(att_context_probs=[1, 0, 0, 0, 0, 0, 0]), "att_context_probs"),
    (lambda c: c["joint"].update(vocab_per_lang=512), "joint"),
    (lambda c: c["decoder"].update(vocab_size=7000), "decoder.vocab_size"),
    (lambda c: c["loss"]["warprnnt_numba_kwargs"].update(fastemit_lambda=0.0), "fastemit"),
    (lambda c: c["aux_ctc"].update(ctc_loss_weight=0.5), "ctc_loss_weight"),
    (lambda c: c["decoding"]["greedy"].update(use_cuda_graph_decoder=True), "cuda_graph"),
    (lambda c: c["decoding"]["greedy"].pop("use_cuda_graph_decoder"), "cuda_graph"),
    (lambda c: c["model_defaults"]["prompt_dictionary"].update(hi=7), "prompt_dictionary"),
    (lambda c: c.update(multisoftmax=False), "multisoftmax"),
    (lambda c: c.update(target="nemo.collections.asr.models.EncDecMultiTaskModel"), "target"),
])
def test_identity_reports_each_deviation(mutate, needle):
    c = rt_config()
    mutate(c)
    assert any(needle in p for p in config_problems(c)), config_problems(c)


def test_inspect_nemo_realtime(tmp_path):
    p = make_rt_nemo(tmp_path / "rt.nemo")
    info = inspect_nemo(p, family="realtime")
    assert info.vocab_size == 6912 and info.prompt_format is None and len(info.tokenizer_files) == 27
    assert info.tokenizer_files["hi.model"] == hashlib.sha256(tokenizer_bytes("hi")).hexdigest()
    assert len(info.tokenizer_problems) == 27                       # fake bytes never match the lock
    assert info.prompt_schema_hash == R.prompt_schema_hash() and nemo_is_realtime(p)


def test_inspect_nemo_matches_lock_when_bytes_match(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TOKENIZER_SHA256", {l: hashlib.sha256(tokenizer_bytes(l)).hexdigest() for l in R.LANGUAGES})
    info = inspect_nemo(make_rt_nemo(tmp_path / "rt.nemo"), family="realtime")
    assert info.tokenizer_problems == [] and info.tokenizer_hash == R.locked_tokenizer_hash()


def test_nemo_is_realtime_false_for_canary_and_garbage(nemo_file, tmp_path):
    (tmp_path / "junk.nemo").write_bytes(b"not a tar")
    assert not nemo_is_realtime(nemo_file) and not nemo_is_realtime(tmp_path / "junk.nemo")


def test_validate_model_realtime(tmp_path):
    from indic_transcribe_finetune.config.resolve import load_config
    from rt_helpers import rt_sets
    cfg = load_config("realtime", "heads_only", "quickstart_48gb", sets=rt_sets(tmp_path))
    info = inspect_nemo(make_rt_nemo(tmp_path / "rt.nemo"), family="realtime")
    assert any("not pinned" in w for w in validate_model(info, cfg.base_model))
    bad = rt_config()
    bad["encoder"]["att_context_size"] = [[96, 47], [96, 0]]
    info = inspect_nemo(make_rt_nemo(tmp_path / "bad.nemo", bad), family="realtime")
    with pytest.raises(ModelValidationError, match="att_context_size"):
        validate_model(info, cfg.base_model)
    cfg.base_model.verify_tokenizer_lock = True
    with pytest.raises(ModelValidationError, match="tokenizer does not match"):
        validate_model(inspect_nemo(make_rt_nemo(tmp_path / "rt2.nemo"), family="realtime"), cfg.base_model)


def test_pinned_sha_refuses_other_file(tmp_path):
    from indic_transcribe_finetune.config.resolve import load_config
    cfg = load_config("realtime", "full_ft", "quickstart_80gb", sets=["run.name=x"])
    assert cfg.base_model.sha256 and not cfg.base_model.allow_unpinned
    info = inspect_nemo(make_rt_nemo(tmp_path / "rt.nemo"), family="realtime")
    with pytest.raises(ModelValidationError, match="sha256 mismatch"):
        validate_model(info, cfg.base_model)
