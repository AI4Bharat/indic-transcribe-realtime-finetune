"""Every path by which data, weights or a verdict enters training, export or certification (the D / W / V table of the
Core/Flex fix batch), checked on the Realtime model's own code paths. Realtime builds its NeMo dataset config, its
export and its certification in `realtime/`, so the Core/Flex tests of the same guards do not cover it by themselves.
No NeMo, no GPU."""
import argparse
import json

import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune import cli
from indic_transcribe_finetune.config.resolve import load_config
from indic_transcribe_finetune.config.validate import validate
from indic_transcribe_finetune.errors import ConfigError, GateError, ModelValidationError, PreflightError
from indic_transcribe_finetune.models.loader import sha256_file
from indic_transcribe_finetune.realtime import config as RC
from indic_transcribe_finetune.train.prepare import prepare_run

from rt_helpers import make_rt_nemo, rt_config, rt_sets

TAR = ["data.manifest_filepath=null", "data.tarred.tarred_audio_filepaths=a__OP_0..1_CL_.tar",
       "data.tarred.manifest_filepath=m__OP_0..1_CL_.json"]


def cfg_for(tmp_path, *extra, regime="adapter_lang_gated"):
    return load_config("realtime", regime, "quickstart_24gb", sets=rt_sets(tmp_path, *extra))


def _att(attestation, tmp_path, **hashes):
    p, m = attestation(family="realtime")
    att = json.loads(p.read_text())
    att["split_manifest_hashes"].update({k: sha256_file(v) for k, v in hashes.items()})
    from indic_transcribe_contracts.realtime import NORMALIZER_REVISION
    entry = {"rows": 40, "quarantined": 0, "rate": 0.0, "judged": True, "within": True, "top_reasons": []}
    att.update(normalizer_revision=NORMALIZER_REVISION,          # what a realtime PASS attestation carries
               survival={"max_quarantine_fraction": 0.2, "min_rows": 20, "languages": {"hi": entry, "ta": entry},
                         "pooled": {**entry, "rows": 80}})
    p.write_text(json.dumps(att))
    return p, m


# ------------------------------------------------------------------------------------------------ D: data sources
def test_d1_d2_realtime_run_binds_flat_manifests_by_role(tmp_path, attestation):
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    dev.write_text('{"d":1}\n')
    test.write_text('{"t":1}\n')
    att, m = _att(attestation, tmp_path, dev=dev, test=test)
    nemo = str(make_rt_nemo(tmp_path / "rt.nemo"))
    from indic_transcribe_finetune.models.loader import inspect_nemo
    info = inspect_nemo(nemo, family="realtime")
    doc = json.loads(att.read_text())
    doc.update(tokenizer_hash=info.tokenizer_hash, model_prompt_schema_hash=info.prompt_schema_hash)
    att.write_text(json.dumps(doc))
    gate = [f"data.gate.attestation_path={att}", f"data.manifest_filepath={m}"]
    ctx = prepare_run(cfg_for(tmp_path, *gate, f"data.validation_manifest={dev}"), nemo, world_size=1)
    assert ctx.gate.state == "PASS" or "data_gate_unverified" not in ctx.flags      # bound: train and dev in their roles
    with pytest.raises(GateError, match="attested 'test' split, but it is configured as the validation manifest"):
        prepare_run(cfg_for(tmp_path, *gate, f"data.validation_manifest=[{dev},{test}]", "run.name=rt2"), nemo, world_size=1)
    with pytest.raises(GateError, match="attested 'dev' split, but it is configured as the training manifest"):
        prepare_run(cfg_for(tmp_path, f"data.gate.attestation_path={att}", f"data.manifest_filepath={dev}",
                            f"data.validation_manifest={dev}", "run.name=rt3"), nemo, world_size=1)


def test_d3_realtime_tarred_source_must_be_bound_through_the_pack_index(tmp_path, attestation):
    att, _ = _att(attestation, tmp_path)
    with pytest.raises(GateError):          # the attestation carries no pack index: a tarred source cannot be bound
        prepare_run(cfg_for(tmp_path, *TAR, "train.max_steps=10", f"data.gate.attestation_path={att}"),
                    str(make_rt_nemo(tmp_path / "rt.nemo")), world_size=1)


@pytest.mark.parametrize("src", ["data.shar_path=/s", "data.input_cfg=/x.yaml"])
def test_d4_d5_realtime_refuses_shar_and_input_cfg(tmp_path, src):
    with pytest.raises(ConfigError, match="not supported for the realtime model"):
        validate(cfg_for(tmp_path, "data.manifest_filepath=null", src))


@pytest.mark.parametrize("key", ["train_ds.manifest_filepath=other.jsonl", "train_ds.shar_path=/s", "train_ds.input_cfg=/x.yaml",
                                 "train_ds.tarred_audio_filepaths=/a.tar", "train_ds.cuts_path=/c.jsonl.gz",
                                 "validation_ds.manifest_filepath=test.jsonl",
                                 "train_ds.noise_path=/noise/cuts.jsonl.gz", "train_ds.rir_path=/rir/cuts.jsonl.gz"])
def test_d6_d7_realtime_model_overrides_cannot_name_a_data_source_or_mix_in_audio(tmp_path, key):
    with pytest.raises(ConfigError, match="data sources are set through data"):
        validate(cfg_for(tmp_path, f"model_overrides.{key}"))


@pytest.mark.parametrize("section", ["test_ds", "decoding", "encoder", "joint", "tokenizer", "spec_augment", "init_from_nemo_model"])
def test_d8_d9_realtime_model_overrides_touch_only_train_validation_and_optim(tmp_path, section):
    cfg = cfg_for(tmp_path, f"model_overrides={{{section}: {{x: 1}}}}")
    with pytest.raises(ModelValidationError, match="model_overrides may only change"):
        RC.derive_train_cfg(rt_config(), cfg)
    assert "test_ds" not in RC.derive_train_cfg(rt_config(), cfg_for(tmp_path))      # never read by fit


def test_d10_realtime_copied_manifest_with_relative_audio_is_refused(tmp_path):
    from indic_transcribe_finetune.train.prepare import check_manifest_audio
    flat = tmp_path / "packed" / "flat"
    (flat / "audio").mkdir(parents=True)
    (flat / "audio" / "x.flac").write_bytes(b"0")
    row = json.dumps({"audio_filepath": "audio/x.flac", "duration": 1.0, "text": "x", "target_lang": "hi"}) + "\n"
    (flat / "train.jsonl").write_text(row)
    (tmp_path / "dev.jsonl").write_text(row)
    check_manifest_audio(cfg_for(tmp_path, f"data.manifest_filepath={flat / 'train.jsonl'}"))
    with pytest.raises(PreflightError, match="is relative"):
        check_manifest_audio(cfg_for(tmp_path, f"data.manifest_filepath={flat / 'train.jsonl'}",
                                     f"data.validation_manifest={tmp_path / 'dev.jsonl'}"))


def test_endless_tarred_stream_needs_max_steps_for_realtime(tmp_path):
    for steps in ([], ["train.max_steps=-1"]):
        with pytest.raises(ConfigError, match="max_steps"):
            validate(cfg_for(tmp_path, *TAR, "train.max_epochs=3", *steps))
    validate(cfg_for(tmp_path, *TAR, "train.max_epochs=3", "train.max_steps=100"))


# ------------------------------------------------------------------------------- DDP sampler seed and bucketing rule
def test_flat_realtime_source_has_one_sampler_seed_on_every_rank_and_tarred_is_left_alone(tmp_path):
    flat = RC.derive_train_cfg(rt_config(), cfg_for(tmp_path, "run.seed=17"))["train_ds"]
    assert flat["shard_seed"] == 17 and flat["seed"] == 17
    tar = RC.derive_train_cfg(rt_config(), cfg_for(tmp_path, *TAR, "train.max_steps=10"))["train_ds"]
    assert "shard_seed" not in tar and tar["is_tarred"]


def test_bucketing_on_a_flat_realtime_source_is_not_concurrent(tmp_path):
    tds = RC.derive_train_cfg(rt_config(), cfg_for(tmp_path, "model_overrides={train_ds: {use_bucketing: true}}"))["train_ds"]
    assert tds["concurrent_bucketing"] is False
    with pytest.raises(ConfigError, match="concurrent_bucketing"):
        RC.derive_train_cfg(rt_config(), cfg_for(
            tmp_path, "model_overrides={train_ds: {use_bucketing: true, concurrent_bucketing: true}}"))


# --------------------------------------------------------------------- W: weights, stamps, run_id, world size
def _train(tmp_path, nemo, *extra, name="rt1"):
    args = ["train", "--base", "realtime", "--regime", "adapter_lang_gated", "--preset", "quickstart_24gb", "--model", str(nemo)]
    for s in rt_sets(tmp_path, "data.gate.override_unverified=true", f"run.name={name}", *extra):
        args += ["--set", s]
    return cli.main(args + ["--dry-run"])


def test_d12_w1_w2_realtime_stamps_and_run_id_last_for_the_life_of_the_run(tmp_path):
    nemo = make_rt_nemo(tmp_path / "rt.nemo")
    foreign = tmp_path / "elsewhere" / "x-last.ckpt"
    foreign.parent.mkdir()
    foreign.write_bytes(b"1")
    assert _train(tmp_path, nemo, f"run.resume={foreign}") == 0
    sf = tmp_path / "runs" / "rt1" / "run_state.json"
    st = json.loads(sf.read_text())
    assert {"data_gate_unverified", "model_unverified", "resume_external_unverified"} <= set(st["flags"])
    assert len(st["run_id"]) == 32
    prepare_run(OmegaConf.load(tmp_path / "runs" / "rt1" / "resolved_config.yaml"), str(nemo))      # a later leg
    again = json.loads(sf.read_text())
    assert again["run_id"] == st["run_id"] and "resume_external_unverified" in again["flags"]


@pytest.mark.parametrize("devices", ["2", "'0,1'"])
def test_plain_realtime_train_on_two_gpus_records_lightnings_world_size(tmp_path, monkeypatch, devices):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(k, raising=False)
    nemo = make_rt_nemo(tmp_path / "rt.nemo")
    assert _train(tmp_path, nemo, "trainer.accelerator=gpu", f"trainer.devices={devices}") == 0
    run = tmp_path / "runs" / "rt1"
    assert json.loads((run / "run_state.json").read_text())["world_size"] == 2
    (run / "checkpoints" / "x-last.ckpt").write_bytes(b"1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    prepare_run(OmegaConf.load(run / "resolved_config.yaml"), str(nemo))            # the child resumes, not refused
    with pytest.raises(PreflightError, match="world size changed"):
        prepare_run(OmegaConf.load(run / "resolved_config.yaml"), str(nemo), world_size=3)


def test_w6_w7_realtime_export_of_outside_weights_is_stamped(tmp_path, monkeypatch):
    from indic_transcribe_finetune.export import api
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "run_state.json").write_text(json.dumps({"base_model_family": "realtime", "run_name": "r", "run_id": "a" * 32,
                                                    "flags": []}))
    own = run / "checkpoints" / "r-step=10.ckpt"
    own.write_bytes(b"own")
    foreign = tmp_path / "foreign.ckpt"
    foreign.write_bytes(b"foreign")
    seen = {}
    monkeypatch.setattr(api, "export_model", lambda *a, **k: seen.update(k) or {"status": "x"})
    monkeypatch.setattr("indic_transcribe_finetune.cli._resolve", lambda s: s)
    nemo = make_rt_nemo(tmp_path / "rt.nemo")

    def flags(weights, run_dir=str(run), no_prov=False):
        cli.cmd_export(argparse.Namespace(format="nemo", model=str(nemo), weights=str(weights), run_dir=run_dir,
                                          no_provenance=no_prov, family="realtime", revision=None, license_dir=None,
                                          allow_missing_licenses=False, out=str(tmp_path / "x")))
        return seen["run"]["flags"]
    assert flags(own) == [] and flags(foreign) == ["weights_external_unverified"]
    assert any(str(f).endswith("unverified") for f in flags(foreign, run_dir=None, no_prov=True))


def test_realtime_nemo_export_keeps_the_gate_languages_in_the_adapter_spec(tmp_path):
    from indic_transcribe_finetune.export.api import resolve_adapter_spec
    spec = {"dim": 2, "norm": "pre", "dropout": 0.0, "locations": ["encoder"], "gate_languages": ["hi", "ta"]}
    keys = {"encoder.layers.0.itf_adapters.adapter_layer.up.weight": 0}
    assert resolve_adapter_spec(keys, spec)["gate_languages"] == ["hi", "ta"]
    assert "gate_languages" not in resolve_adapter_spec(keys, {k: v for k, v in spec.items() if k != "gate_languages"})


def test_w8_realtime_adapter_package_is_checked_against_its_base_before_nemo_is_imported(tmp_path, monkeypatch):
    import sys
    from indic_transcribe_finetune.export.load import PackageLoadError
    from indic_transcribe_finetune.realtime import decode as D
    base, other = make_rt_nemo(tmp_path / "rt.nemo"), make_rt_nemo(tmp_path / "other.nemo", weights=b"\1" * 16)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "base_model.json").write_text(json.dumps({"nemo_sha256": sha256_file(base)}))
    monkeypatch.setitem(sys.modules, "torch", None)                 # importing torch (or NeMo) would raise
    with pytest.raises(PackageLoadError, match="is not the base model of this adapter package"):
        D.load_model(str(other), adapter_dir=str(pkg))
    (pkg / "base_model.json").write_text("{}")
    with pytest.raises(PackageLoadError, match="does not name the sha256"):
        D.load_model(str(base), adapter_dir=str(pkg))
    (pkg / "base_model.json").write_text(json.dumps({"nemo_sha256": sha256_file(base)}))
    D.check_package_base(str(base), str(pkg))                         # the right base passes the check


# ---------------------------------------------------------------------------- V: certification evidence
def _export_dir(path, run_id="a" * 32):
    path.mkdir(parents=True)
    (path / "MODEL_PROVENANCE.json").write_text(json.dumps({"run": {"run_id": run_id}, "file_sha256": {}}))
    return path


def _proof(path, state="pass", subject=None):
    path.write_text(json.dumps({"schema": "itf.realtime-equality/v1", "other_languages_unchanged": {"state": state, "reasons": []},
                                **({"subject": subject} if subject is not None else {})}))
    return path


def test_v2_equality_proof_is_bound_to_the_export_being_certified(tmp_path):
    from indic_transcribe_finetune.export.provenance import export_subject
    from indic_transcribe_finetune.realtime.equality import bind_proof, is_equality_proof
    exp, other = _export_dir(tmp_path / "exp"), _export_dir(tmp_path / "other", run_id="b" * 32)
    good = _proof(tmp_path / "good.json", subject=export_subject(exp))
    assert is_equality_proof(good) and not is_equality_proof(tmp_path / "missing.json")
    assert bind_proof([], exp) is None
    assert bind_proof([good], exp)["state"] == "pass"
    assert bind_proof([good], None)["state"] == "insufficient_evidence"                       # no --export: never pass
    assert bind_proof([_proof(tmp_path / "unnamed.json")], exp)["state"] == "insufficient_evidence"
    assert bind_proof([_proof(tmp_path / "o.json", subject=export_subject(other))], exp)["state"] == "fail"
    assert bind_proof([good, _proof(tmp_path / "f.json", state="fail", subject=export_subject(exp))], exp)["state"] == "fail"


def test_v1_realtime_certify_never_takes_a_computed_gate_or_a_hand_written_proof_from_a_gate_file(tmp_path):
    from indic_transcribe_finetune.realtime.equality import is_equality_proof
    hand = tmp_path / "hand.json"
    hand.write_text(json.dumps({"other_languages_unchanged": {"state": "pass", "reasons": []}}))   # no itf rt-equality schema
    assert not is_equality_proof(hand)
    rows = tmp_path / "u.jsonl"
    rows.write_text("")
    for gf, match in ((hand, "unknown gate 'other_languages_unchanged'"),
                      (_gate(tmp_path / "forg.json", "forgetting"), "computed by `itf certify`"),
                      (_gate(tmp_path / "na.json", "licence_closure", "not_applicable"), "must be an object with")):
        with _raises_config(match):
            cli.main(["certify", "--family", "realtime", "--base-results", str(rows), "--ft-results", str(rows),
                      "--target-lang", "hi", "--gate-file", str(gf), "--out", str(tmp_path / "cert")])


def _gate(path, gate, state="pass"):
    path.write_text(json.dumps({gate: {"state": state, "reasons": []}}))
    return path


class _raises_config:
    """cli.main reports a ConfigError as exit 1 with the message on stderr, or raises it, depending on the entry point."""
    def __init__(self, match):
        self.match = match

    def __enter__(self):
        import contextlib
        import io
        self._err = io.StringIO()
        self._cm = contextlib.redirect_stderr(self._err)
        self._cm.__enter__()
        return self

    def __exit__(self, et, ev, tb):
        self._cm.__exit__(et, ev, tb)
        import re
        if et is not None:
            assert isinstance(ev, ConfigError) and re.search(self.match, str(ev)), ev
            return True
        assert re.search(self.match, self._err.getvalue()), self._err.getvalue()
        return False


def test_v4_realtime_evaluation_rows_must_be_of_the_exported_model(tmp_path, monkeypatch):
    """certify --export reads the eval_report.json the realtime `itf eval` writes next to utterances.jsonl."""
    from test_realtime_eval import fake_decode, run_eval
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.nemo").write_bytes(b"a model that is not in the export")
    run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    assert json.loads((tmp_path / "b" / "eval_report.json").read_text())["model"]["sha256"]
    exp = _export_dir(tmp_path / "exp")
    rc = cli.main(["certify", "--family", "realtime", "--base-results", str(tmp_path / "b" / "utterances.jsonl"),
                   "--ft-results", str(tmp_path / "b" / "utterances.jsonl"), "--target-lang", "hi",
                   "--export", str(exp), "--min-utterances", "1", "--min-minutes", "0", "--out", str(tmp_path / "cert")])
    assert rc == 2
    gates = json.loads((tmp_path / "cert" / "publish_state.json").read_text())["gates"]
    assert gates["safety"]["state"] == "fail" and any("are of another model" in r for r in gates["safety"]["reasons"])


# ------------------------------------------------------------------------------- BatchNorm running statistics
@pytest.mark.parametrize("regime", RC.REGIMES)
def test_realtime_regimes_keep_batchnorm_statistics_frozen_by_default(tmp_path, regime):
    """train.batchnorm_stats (shared rule): frozen by default for every realtime regime, validated, and the realtime model
    builder uses the shared pin_batchnorm (one implementation for every family)."""
    import inspect
    from indic_transcribe_finetune.realtime import train as RT
    cfg = cfg_for(tmp_path, regime=regime)
    assert cfg.train.batchnorm_stats == "frozen"
    validate(cfg)
    with pytest.raises(ConfigError, match="batchnorm_stats"):
        validate(cfg_for(tmp_path, "train.batchnorm_stats=sometimes", regime=regime))
    src = inspect.getsource(RT.build_model)
    assert "pin_batchnorm(model, all_modules=mode == \"frozen\")" in src and "batchnorm=" in src


def test_shared_pin_batchnorm_freezes_a_trainable_batchnorm_inside_an_adapter_style_block():
    torch = pytest.importorskip("torch")
    from indic_transcribe_finetune.train.run import pin_batchnorm
    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.LayerNorm(4))
    assert pin_batchnorm(m, all_modules=True) == 1
    before = {k: v.clone() for k, v in m.state_dict().items() if "running" in k}
    m.train()
    m(torch.randn(8, 4) * 5 + 3).sum().backward()
    assert all(torch.equal(before[k], m.state_dict()[k]) for k in before)
