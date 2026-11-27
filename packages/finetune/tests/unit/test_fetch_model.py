"""`itf fetch-model`, `--model core|flex|hf:...`, and the early environment errors. No network, no NeMo, no GPU."""
import pytest
from indic_transcribe_contracts import hub

from indic_transcribe_finetune import cli
from indic_transcribe_finetune.compat import env
from indic_transcribe_finetune.errors import PreflightError, UntestedRuntimeError


class GatedRepoError(Exception):
    pass


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    monkeypatch.setenv("INDIC_TRANSCRIBE_CACHE", str(tmp_path / "cache"))
    f = tmp_path / "m.nemo"
    f.write_bytes(b"not a real nemo")
    monkeypatch.setitem(hub.MODEL_PINS, "core", dict(hub.MODEL_PINS["core"], sha256=hub.sha256_file(f)))
    monkeypatch.setattr(hub, "_default_downloader", lambda **kw: str(f))
    monkeypatch.setattr(hub, "_default_token", lambda: "tok")
    return f


def test_fetch_model_prints_path(fake_hub, capsys):
    assert cli.main(["fetch-model", "--family", "core"]) == 0
    assert capsys.readouterr().out.strip() == str(fake_hub)


def test_model_spec_resolution(fake_hub):
    assert cli._resolve("core") == str(fake_hub) == cli._resolve("hf:bodhan-ai/indic-transcribe-core")
    assert cli._resolve("/some/local.nemo") == "/some/local.nemo"


def test_fetch_model_licence_error_message(monkeypatch, capsys):
    def dl(**kw):
        raise GatedRepoError("gated")
    monkeypatch.setattr(hub, "_default_downloader", dl)
    monkeypatch.setattr(hub, "_default_token", lambda: "tok")
    assert cli.main(["fetch-model", "--family", "flex"]) == 1
    err = capsys.readouterr().err
    assert "licence" in err and "huggingface.co/bodhan-ai/indic-transcribe-flex" in err


def test_fetch_model_not_logged_in_message(monkeypatch, capsys):
    class LocalTokenNotFoundError(Exception):
        pass

    def dl(**kw):
        raise LocalTokenNotFoundError("no token")
    monkeypatch.setattr(hub, "_default_downloader", dl)
    monkeypatch.setattr(hub, "_default_token", lambda: None)
    assert cli.main(["fetch-model", "--family", "core"]) == 1
    assert "huggingface-cli login" in capsys.readouterr().err


def test_base_model_pins_match_hub_pins():
    from indic_transcribe_finetune.config.resolve import load_config
    from importlib import resources
    shipped = [f.stem for f in (resources.files("indic_transcribe_finetune") / "configs" / "base_model").iterdir() if f.name.endswith(".yaml")]
    assert shipped
    for fam in shipped:       # a single-model repository ships one
        cfg = load_config(fam, "adapter_linear", "quickstart_24gb", sets=["run.name=t", "data.manifest_filepath=x.jsonl"])
        if fam not in hub.MODEL_PINS:      # no Hub pin for this family: the config must not pretend there is one
            assert cfg.base_model.hf_repo is None and cfg.base_model.revision is None
            continue
        assert cfg.base_model.sha256 == hub.MODEL_PINS[fam]["sha256"] and cfg.base_model.revision == hub.MODEL_PINS[fam]["revision"]


def test_no_gpu_error():
    with pytest.raises(PreflightError, match="no CUDA GPU"):
        env.require_gpu("training", probe=lambda: False)
    env.require_gpu("training", probe=lambda: True)


def test_nemo_missing_and_wrong_version():
    with pytest.raises(UntestedRuntimeError, match="not installed.*nemo_toolkit\\[asr\\]==3.0.0"):
        env.require_nemo(version_probe=lambda: None)
    with pytest.raises(UntestedRuntimeError, match="Wrong NeMo version.*==3.0.0"):
        env.require_nemo(version_probe=lambda: "2.8.0rc0")
    assert env.require_nemo(version_probe=lambda: "3.0.0") == "compatible"


def test_train_without_gpu_fails_before_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(env, "cuda_available", lambda: False)
    monkeypatch.setattr("importlib.metadata.version", lambda d: "3.0.0")
    rc = cli.main(["train", "--base", "core", "--regime", "adapter_linear", "--preset", "quickstart_24gb",
                   "--model", "/nonexistent.nemo", "--set", "run.name=t", "--set", f"run.output_dir={tmp_path}/r",
                   "--set", "data.manifest_filepath=x.jsonl"])
    assert rc == 1 and "no CUDA GPU" in capsys.readouterr().err and not (tmp_path / "r").exists()
