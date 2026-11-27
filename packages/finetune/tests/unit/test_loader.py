import pytest
from omegaconf import OmegaConf

from conftest import make_nemo
from indic_transcribe_finetune.errors import ModelValidationError
from indic_transcribe_finetune.models.loader import (derive_train_cfg, inspect_nemo, sha256_file, validate_model)


def test_inspect_and_validate(nemo_file, make_cfg):
    info = inspect_nemo(nemo_file)
    assert info.vocab_size == 7152 and info.prompt_format == "canary2"
    assert info.tokenizer_langs == ["multilingual", "spl_tokens"] and info.sha256 == sha256_file(nemo_file)
    cfg = make_cfg()
    warns = validate_model(info, cfg.base_model)
    assert any("not pinned" in w for w in warns)


def test_pinned_sha_mismatch(nemo_file, make_cfg):
    cfg = make_cfg(sets=["base_model.sha256=" + "a" * 64, "base_model.revision=" + "a" * 40])
    with pytest.raises(ModelValidationError, match="sha256 mismatch"):
        validate_model(inspect_nemo(nemo_file), cfg.base_model)


def test_unpinned_not_allowed_by_default(nemo_file, make_cfg):
    cfg = make_cfg(sets=["base_model.allow_unpinned=false", "base_model.sha256=null", "base_model.revision=null"])
    with pytest.raises(ModelValidationError, match="sha256 is not set"):
        validate_model(inspect_nemo(nemo_file), cfg.base_model)


@pytest.mark.parametrize("kw,msg", [({"vocab": 7000}, "vocab size"), ({"prompt_format": "canary"}, "prompt_format"),
                                    ({"target": "x.SomethingElse"}, "model family")])
def test_wrong_model(tmp_path, make_cfg, kw, msg):
    with pytest.raises(ModelValidationError, match=msg):
        validate_model(inspect_nemo(make_nemo(tmp_path / "w.nemo", **kw)), make_cfg().base_model)


def test_tokenizer_lock_enforced_on_fake_model(nemo_file, make_cfg):
    from indic_transcribe_finetune.adapters import contracts
    if contracts.SOURCE != "contracts":
        pytest.skip("contracts wheel not installed")
    cfg = make_cfg(sets=["base_model.verify_tokenizer_lock=true"])
    with pytest.raises(ModelValidationError, match="contract lock"):
        validate_model(inspect_nemo(nemo_file), cfg.base_model)


def test_revision_must_be_commit(nemo_file, make_cfg):
    cfg = make_cfg(sets=["base_model.revision=main"])
    with pytest.raises(ModelValidationError, match="40-hex"):
        validate_model(inspect_nemo(nemo_file), cfg.base_model)


def test_tokenizer_hash_pin(nemo_file, make_cfg):
    with pytest.raises(ModelValidationError, match="tokenizer hash"):
        validate_model(inspect_nemo(nemo_file), make_cfg(sets=["base_model.tokenizer_hash=deadbeef"]).base_model)


def test_unsafe_archive_members(tmp_path):
    import tarfile, io
    p = tmp_path / "evil.nemo"
    with tarfile.open(p, "w") as tf:
        ti = tarfile.TarInfo("../evil"); ti.size = 1
        tf.addfile(ti, io.BytesIO(b"x"))
    with pytest.raises(ModelValidationError, match="unsafe"):
        inspect_nemo(p)
    p2 = tmp_path / "sym.nemo"
    with tarfile.open(p2, "w") as tf:
        ti = tarfile.TarInfo("link"); ti.type = tarfile.SYMTYPE; ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ModelValidationError, match="link"):
        inspect_nemo(p2)


def test_not_a_tar_and_missing_config(tmp_path):
    (tmp_path / "x.nemo").write_text("nope")
    with pytest.raises(ModelValidationError, match="not a .nemo"):
        inspect_nemo(tmp_path / "x.nemo")


def test_derive_never_touches_architecture(nemo_file):
    info = inspect_nemo(nemo_file)
    out = derive_train_cfg(info.model_config, {"train_ds": {"manifest_filepath": "a.json", "max_duration": 20}})
    assert out["train_ds"]["manifest_filepath"] == "a.json"
    assert out["head"] == info.model_config["head"] and out["encoder"] == info.model_config["encoder"]
    out2 = derive_train_cfg(info.model_config, {})
    assert out2["train_ds"]["manifest_filepath"] is None   # embedded internal paths never trusted
    for bad in ({"head": {"num_classes": 9}}, {"tokenizer": {}}, {"prompt_format": "x"}):
        with pytest.raises(ModelValidationError, match="may not change"):
            derive_train_cfg(info.model_config, bad)
    with pytest.raises(ModelValidationError, match="unknown model_overrides"):
        derive_train_cfg(info.model_config, {"foo": {}})
