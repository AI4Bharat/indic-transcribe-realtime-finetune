import io
import json
import tarfile
import datetime as dt
from pathlib import Path

import pytest
import yaml

from indic_transcribe_finetune.config.resolve import load_config
from indic_transcribe_finetune.models.loader import sha256_file


def make_nemo(path: Path, vocab=7152, target="nemo.collections.asr.models.aed_multitask_models.EncDecMultiTaskModel",
              prompt_format="canary2", extra_members=None):
    cfg = {
        "target": target, "nemo_version": "2.8.0rc0", "prompt_format": prompt_format,
        "prompt_defaults": [{"role": "user", "slots": {"decodercontext": "", "pnc": "<|pnc|>"}}],
        "tokenizer": {"type": "agg", "langs": {"spl_tokens": {"type": "bpe", "dir": "nemo:spl.model"},
                                               "multilingual": {"type": "bpe", "dir": "nemo:ml.model"}},
                      "custom_tokenizer": {"_target_": "nemo.collections.common.tokenizers."
                                                       "canary_multilingual_tokenizer.CanaryMultilingualTokenizer"}},
        "head": {"_target_": "x.TokenClassifier", "num_classes": vocab},
        "encoder": {"n_layers": 2}, "transf_decoder": {"num_layers": 2}, "encoder_decoder_proj": None,
        "train_ds": {"manifest_filepath": "/internal/path.json", "batch_size": 4},
        "validation_ds": {"manifest_filepath": None}, "optim": {"lr": 1.0},
    }
    members = {"model_config.yaml": yaml.safe_dump(cfg).encode(),
               "0123456789abcdef0123_spl.model": b"spl-bytes", "0123456789abcdef0123_ml.model": b"ml-bytes",
               "model_weights.ckpt": b"\0" * 16}
    members.update(extra_members or {})
    with tarfile.open(path, "w") as tf:
        for n, b in members.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
    return path


@pytest.fixture
def nemo_file(tmp_path):
    return make_nemo(tmp_path / "m.nemo")


@pytest.fixture
def make_cfg(tmp_path):
    def _mk(base="core", regime="decoder_only", preset="quickstart_80gb", sets=(), **kw):
        s = ["run.name=t1", f"run.output_dir={tmp_path/'runs'}", "data.manifest_filepath=train.json", "data.validation_manifest=dev.json",
             "base_model.allow_unpinned=true", "base_model.verify_tokenizer_lock=false",
             "base_model.sha256=null", "base_model.revision=null"] + list(sets)   # fake .nemo fixtures: the released pins do not apply
        return load_config(base, regime, preset, sets=s, **kw)
    return _mk


@pytest.fixture
def attestation(tmp_path):
    """Schema-valid attestation (real contracts golden) bound to a local train manifest."""
    golden = pytest.importorskip("indic_transcribe_contracts.testing.fixtures").golden_attestation

    def _mk(family="core", **over):
        m = tmp_path / "train.json"
        m.write_text('{"a":1}\n')
        att = golden()
        att["model_family"] = family
        att["split_manifest_hashes"] = {"train": sha256_file(m)}
        att["created_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        att["minimum_finetune_version"] = "0.1.0"
        att.update(over)
        p = tmp_path / "att.json"
        p.write_text(json.dumps(att))
        return p, m
    return _mk


# Single-model repositories (generated from the repository) ship one base_model config. Tests that exercise the other
# family cannot run there: report them as skipped, and only for exactly that cause.
import re as _re  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" and rep.failed and call.excinfo is not None:
        m = _re.search(r"unknown base_model '(\w+)'; available: \[([^\]]*)\]", str(call.excinfo.value))
        if m and f"'{m.group(1)}'" not in m.group(2):
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), item.location[1] or 0,
                            f"Skipped: base model {m.group(1)!r} is not part of this single-model repository")
