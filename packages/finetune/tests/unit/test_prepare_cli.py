import json

import pytest

from conftest import make_nemo
from indic_transcribe_finetune import cli, run_manifest as rm
from indic_transcribe_finetune.errors import PreflightError
from indic_transcribe_finetune.launch.render import render
from indic_transcribe_finetune.train.prepare import prepare_run


def gate_sets(att, m):
    return [f"data.gate.attestation_path={att}", f"data.gate.manifest_files.train={m}"]


def test_prepare_writes_layout_and_manifest(make_cfg, nemo_file, attestation):
    att, m = attestation()  # tokenizer hash mismatches the fixture model -> use override
    cfg = make_cfg(sets=gate_sets(att, m) + ["data.gate.override_unverified=true"])
    ctx = prepare_run(cfg, str(nemo_file), world_size=8)
    man = rm.read(ctx.run_dir)
    assert man["schema"] == rm.STATE_SCHEMA and man["world_size"] == 8 and man["data_gate"]["state"] == "UNVERIFIED"
    assert {"data_gate_unverified", "model_unverified"} <= set(man["flags"])
    for f in ("resolved_config.yaml", "inputs.lock.json", "model_config.derived.yaml"):
        assert (ctx.run_dir / f).is_file()
    assert (ctx.run_dir / "checkpoints").is_dir() and len(man["resolved_config_sha256"]) == 64


def test_gate_required_refuses(make_cfg, nemo_file):
    from indic_transcribe_finetune.errors import GateError
    with pytest.raises(GateError):
        prepare_run(make_cfg(), str(nemo_file))


def test_resume_guards(make_cfg, nemo_file, attestation):
    att, m = attestation()
    sets = gate_sets(att, m) + ["data.gate.override_unverified=true"]
    ctx = prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=8)
    # prepared only, no checkpoint yet: nothing depends on the world size, so a different one is not a refused resume
    assert prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=4, write=False).resume_ckpt is None
    (ctx.run_dir / "checkpoints" / "x-last.ckpt").write_bytes(b"1")
    again = prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=8)
    assert again.resume_ckpt.name == "x-last.ckpt"
    with pytest.raises(PreflightError, match="world size"):
        prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=16)
    with pytest.raises(PreflightError, match="different resolved config"):
        prepare_run(make_cfg(sets=sets + ["optim.lr=0.123"]), str(nemo_file), world_size=8)


def test_cli_train_dry_run_and_slurm_launcher(tmp_path, nemo_file, attestation, capsys):
    from importlib import resources
    if not (resources.files("indic_transcribe_finetune") / "configs" / "base_model" / "core.yaml").is_file():
        pytest.skip("core base config is not part of this single-model repository")
    att, m = attestation()
    out = tmp_path / "o"
    rc = cli.main(["train", "--base", "core", "--regime", "decoder_only", "--preset", "quickstart_80gb",
                   "--cluster", "slurm", "--model", str(nemo_file), "--dry-run",
                   "--set", "run.name=r", "--set", f"run.output_dir={out}", "--set", "data.manifest_filepath=t.json", "--set", "data.validation_manifest=d.json",
                   "--set", "base_model.allow_unpinned=true", "--set", "base_model.sha256=null", "--set", "base_model.revision=null", "--set", "base_model.verify_tokenizer_lock=false", "--set", "data.gate.override_unverified=true",
                   "--set", f"data.gate.attestation_path={att}"])
    assert rc == 0 and (out / "r" / "run_state.json").is_file()


def test_cli_errors_are_exit_1(capsys):
    rc = cli.main(["validate", "--base", "flex", "--regime", "full_ft", "--preset", "quickstart_80gb",
                   "--set", "run.name=r", "--set", "data.manifest_filepath=a", "--set", "data.validation_manifest=d", "--set", "data.mode_share.native=1"])
    assert rc == 1 and "would erase the ITN/romanized" in capsys.readouterr().err


def test_extend_tokenizer_notice(capsys):
    assert cli.main(["extend-tokenizer"]) == 3


def test_launchers_render_no_internal_paths(make_cfg):
    cfg = make_cfg(sets=["cluster.kind=slurm", "cluster.nodes=2", "cluster.gpus_per_node=8",
                         "cluster.time_limit=01:00:00", "cluster.job_name=j", "cluster.partition=gpu"])
    s = render(cfg.cluster, "r", "cfg.yaml", "m.nemo")
    assert "--nodes=2" in s and "--partition=gpu" in s and "train.run" in s and "/projects" not in s
    from omegaconf import OmegaConf
    t = render(OmegaConf.create({"kind": "torchrun", "nnodes": 2, "nproc_per_node": 8}), "r", "cfg.yaml", "m.nemo")
    assert "torchrun --nnodes=2 --nproc_per_node=8" in t


def test_contract_manifest_is_schema_valid(make_cfg, nemo_file, attestation):
    pytest.importorskip("indic_transcribe_contracts")
    from indic_transcribe_finetune.train.prepare import write_contract_manifest
    att, m = attestation()
    sets = gate_sets(att, m) + ["base_model.revision=" + "a" * 40]
    cfg = make_cfg(sets=sets + ["data.gate.override_unverified=true"])
    ctx = prepare_run(cfg, str(nemo_file), world_size=1)
    # UNVERIFIED-without-valid-tokenizer: manifest is written but contract problems are recorded, never hidden
    rt = rm.collect_runtime("3.1.0", False)
    problems = write_contract_manifest(ctx, rt, ctx.gate)
    st = rm.read(ctx.run_dir)
    assert st["contract_valid"] == (not problems)
    doc = __import__("json").loads((ctx.run_dir / "run_manifest.json").read_text())
    assert doc["run_id"].endswith(st["resolved_config_sha256"][:12])
    assert doc["resolved_config_sha256"] == st["resolved_config_sha256"]


def test_contract_manifest_valid_when_inputs_are_real():
    pytest.importorskip("indic_transcribe_contracts")
    from indic_transcribe_contracts.testing.fixtures import golden_run_manifest, golden_attestation
    from indic_transcribe_finetune.data.gate import GateResult
    g = golden_attestation()
    gate = GateResult("PASS", g, "e" * 64, [])
    doc = rm.build_manifest(run_name="run", config_sha256="c" * 64, family="flex", revision="a" * 40,
                            nemo_sha256="b" * 64, tokenizer_hash="d" * 64, prompt_schema_hash="f" * 64,
                            runtime=golden_run_manifest()["runtime"], gate=gate, regime="adapter_linear",
                            output_modes=["native", "itn", "romanized"], flex_modes_unverified=False,
                            checkpoints=[], contracts_sha256="9" * 64)
    from indic_transcribe_finetune.adapters import contracts
    assert contracts.validate_run_manifest(doc) == []


def test_fallback_mode_never_validates_run_manifest(monkeypatch):
    from indic_transcribe_finetune.adapters import contracts
    monkeypatch.setattr(contracts, "_c", None)
    assert contracts.validate_run_manifest({}) and "not installed" in contracts.validate_run_manifest({})[0]


# ------------------------------------------------------------------ multi-GPU launch (torchrun / Slurm ranks)
_RANK_VARS = ("RANK", "LOCAL_RANK", "NODE_RANK", "GROUP_RANK", "WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS",
              "OMPI_COMM_WORLD_RANK")


@pytest.fixture
def as_rank(monkeypatch):
    """Environment of one launched rank (what torchrun / srun export), or of a plain shell with ``kind=None``."""
    def _set(kind=None, rank=0, world=1):
        for k in _RANK_VARS:
            monkeypatch.delenv(k, raising=False)
        if kind == "slurm":
            monkeypatch.setenv("SLURM_PROCID", str(rank))
            monkeypatch.setenv("SLURM_NTASKS", str(world))
        elif kind in ("torchrun", "local"):
            monkeypatch.setenv("RANK", str(rank))
            monkeypatch.setenv("LOCAL_RANK", str(rank))
            monkeypatch.setenv("WORLD_SIZE", str(world))
    _set()
    return _set


def _family():
    from importlib import resources
    cfgs = resources.files("indic_transcribe_finetune") / "configs" / "base_model"
    if not (cfgs / "core.yaml").is_file() and not (cfgs / "flex.yaml").is_file():
        # the realtime repository ships neither Canary model: these Core/Flex tests skip there for exactly that cause
        # (its own copies of the guards are in test_realtime_entry_paths.py)
        pytest.skip("base models 'core' and 'flex' are not part of this single-model repository")
    return "core" if (cfgs / "core.yaml").is_file() else "flex"      # single-model repositories ship one of them


def _train_args(out, nemo_file, att, *extra):
    fam = _family()
    args = ["train", "--base", fam, "--regime", "decoder_only", "--preset", "quickstart_80gb", "--model", str(nemo_file),
            "--set", "run.name=r", "--set", f"run.output_dir={out}", "--set", "data.manifest_filepath=t.json",
            "--set", "data.validation_manifest=d.json", "--set", "base_model.allow_unpinned=true",
            "--set", "base_model.sha256=null", "--set", "base_model.revision=null",
            "--set", "base_model.verify_tokenizer_lock=false", "--set", "data.gate.override_unverified=true",
            "--set", f"data.gate.attestation_path={att}"]
    if fam == "flex":
        args += ["--set", "flex.preservation_exception=uncertified"]
    return args + list(extra)


@pytest.mark.parametrize("kind,sets,world", [
    ("torchrun", ["cluster.nproc_per_node=4", "cluster.nnodes=2"], 8),
    ("local", ["cluster.nproc_per_node=3"], 3),
    ("slurm", ["cluster.nodes=2", "cluster.gpus_per_node=4"], 8)])
def test_launched_ranks_pass_preflight(tmp_path, nemo_file, attestation, as_rank, kind, sets, world):
    """`itf train --launch` then the launcher: every rank re-runs the preflight on the saved (redacted) config. They
    must not be refused as a resume with a changed world size, and only rank zero may write the run files."""
    from omegaconf import OmegaConf
    att, _ = attestation()
    out = tmp_path / "o"
    args = _train_args(out, nemo_file, att, "--cluster", kind, *[x for s in sets for x in ("--set", s)])
    assert cli.main(args + ["--dry-run"]) == 0                      # README order: preflight first ...
    assert cli.main(args + ["--launch"]) == 0                       # ... then write the launcher
    run = out / "r"
    launcher = run / ("train.sbatch" if kind == "slurm" else "train.sh")
    assert launcher.is_file() and "resolved_config.yaml" in launcher.read_text()
    assert rm.read(run)["world_size"] == world
    saved = OmegaConf.load(run / "resolved_config.yaml")           # what `python -m ...train.run --config` loads
    assert OmegaConf.is_dict(saved.tokenizer) and saved.tokenizer.expected_vocab_size == 7152
    before = (run / "run_state.json").read_bytes()
    for rank in range(world - 1, -1, -1):                           # rank zero last: the others must have written nothing
        as_rank(kind, rank, world)
        assert rm.is_rank_zero() == (rank == 0)
        ctx = prepare_run(OmegaConf.load(run / "resolved_config.yaml"), str(nemo_file))
        assert ctx.world_size == world and ctx.resume_ckpt is None
        if rank:
            assert (run / "run_state.json").read_bytes() == before
    assert rm.read(run)["world_size"] == world


def test_world_size_guard_still_protects_a_checkpoint(tmp_path, nemo_file, attestation, as_rank, capsys):
    att, _ = attestation()
    out = tmp_path / "o"
    args = _train_args(out, nemo_file, att, "--cluster", "torchrun", "--set", "cluster.nproc_per_node=4")
    assert cli.main(args + ["--launch"]) == 0
    (out / "r" / "checkpoints" / "x-last.ckpt").write_bytes(b"1")
    assert cli.main(args + ["--launch"]) == 0                                              # same world size: resume
    assert cli.main(args[:-1] + ["cluster.nproc_per_node=2", "--launch"]) == 1             # config (and world) changed
    as_rank("torchrun", 0, 2)                                       # same config started with 2 ranks instead of 4
    from omegaconf import OmegaConf
    with pytest.raises(PreflightError, match="world size changed 4 -> 2"):
        prepare_run(OmegaConf.load(out / "r" / "resolved_config.yaml"), str(nemo_file))


def test_intended_world_size():
    from omegaconf import OmegaConf
    assert rm.intended_world_size(OmegaConf.create({"kind": "torchrun", "nnodes": 2, "nproc_per_node": 8})) == 16
    assert rm.intended_world_size(OmegaConf.create({"kind": "slurm", "nodes": 3, "gpus_per_node": 8})) == 24
    assert rm.intended_world_size(OmegaConf.create({"kind": "local", "nproc_per_node": 1})) == 1


@pytest.mark.parametrize("env,zero", [
    ({}, True), ({"RANK": "0"}, True), ({"RANK": "3"}, False), ({"SLURM_PROCID": "0"}, True), ({"SLURM_PROCID": "5"}, False),
    ({"RANK": "0", "SLURM_PROCID": "5"}, True),             # torchrun's RANK is authoritative inside a Slurm step
    ({"RANK": "4", "LOCAL_RANK": "0"}, False),              # first process of the second torchrun node
    ({"LOCAL_RANK": "2"}, False), ({"NODE_RANK": "1", "LOCAL_RANK": "0"}, False),      # DDP children started by Lightning
    ({"NODE_RANK": "0", "LOCAL_RANK": "0"}, True), ({"OMPI_COMM_WORLD_RANK": "1"}, False)])
def test_is_rank_zero(as_rank, monkeypatch, env, zero):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert rm.is_rank_zero() is zero


def test_non_zero_ranks_never_touch_run_files(tmp_path, make_cfg, nemo_file, attestation, as_rank):
    from indic_transcribe_finetune.train.prepare import write_contract_manifest
    att, m = attestation()
    ctx = prepare_run(make_cfg(sets=gate_sets(att, m) + ["data.gate.override_unverified=true"]), str(nemo_file))
    state = ctx.run_dir / "run_state.json"
    before = state.read_bytes()
    as_rank("torchrun", 3, 4)
    assert rm.update(ctx.run_dir, status="running") == {} and state.read_bytes() == before
    assert rm.write_manifest(ctx.run_dir, {}) and not (ctx.run_dir / "run_manifest.json").exists()
    state.rename(ctx.run_dir / "moved.json")       # rank zero's exp_manager moves the files at start-up: no read either
    assert rm.update(ctx.run_dir, status="running") == {}
    assert write_contract_manifest(ctx, rm.collect_runtime("3.1.0", False), ctx.gate) == []
    (ctx.run_dir / "moved.json").rename(state)
    as_rank("torchrun", 0, 4)
    assert rm.update(ctx.run_dir, status="running")["status"] == "running" and rm.read(ctx.run_dir)["status"] == "running"


def test_atomic_write_survives_concurrent_writers(tmp_path):
    """The old shared `<name>.tmp` made concurrent writers rename each other's temporary file away (FileNotFoundError
    on the loser). Writers here share one pid, so a per-pid temporary name would fail the same way."""
    import threading
    f, errors = tmp_path / "run_state.json", []
    start = threading.Barrier(8)

    def work(i):
        try:
            start.wait()
            for j in range(100):
                rm.write_json_atomic(f, {"writer": i, "n": j, "pad": "x" * 4096})
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert json.loads(f.read_text())["n"] == 99 and [p.name for p in tmp_path.iterdir()] == ["run_state.json"]


def test_atomic_write_leaves_no_temporary_file_on_failure(tmp_path):
    f = tmp_path / "x.json"
    rm.write_json_atomic(f, {"a": 1})
    with pytest.raises(TypeError):
        rm.write_text_atomic(f, object())
    assert json.loads(f.read_text()) == {"a": 1} and [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_run_files_and_launcher_survive_exp_manager_move(tmp_path, nemo_file, attestation, as_rank):
    """NeMo's exp_manager moves every top-level file of the log dir into run_N/ on rank zero at each start."""
    from omegaconf import OmegaConf
    from indic_transcribe_finetune.train.run import restore_run_dir, snapshot_run_dir
    att, _ = attestation()
    out = tmp_path / "o"
    assert cli.main(_train_args(out, nemo_file, att, "--cluster", "torchrun", "--set", "cluster.nproc_per_node=2", "--launch")) == 0
    run = out / "r"
    as_rank("torchrun", 0, 2)
    ctx = prepare_run(OmegaConf.load(run / "resolved_config.yaml"), str(nemo_file))
    rm.update(run, status="running", runtime_status="canonical", parameter_report={"total": 2})
    created = rm.read(run)["created_at"]
    keep = snapshot_run_dir(run)
    (run / "run_0").mkdir()
    for p in [p for p in run.iterdir() if p.is_file()]:            # what exp_manager does
        p.rename(run / "run_0" / p.name)
    restore_run_dir(ctx, keep)
    st = rm.read(run)
    assert (st["status"], st["created_at"], st["runtime_status"], st["parameter_report"], st["world_size"]) == \
        ("running", created, "canonical", {"total": 2}, 2)
    assert (run / "train.sh").read_text() == (run / "run_0" / "train.sh").read_text()
    assert (run / "resolved_config.yaml").is_file() and (run / "inputs.lock.json").is_file()


def test_copied_manifest_with_relative_audio_is_refused_before_training(tmp_path, make_cfg, nemo_file, attestation, capsys):
    """`itdb` writes packed/flat/<split>.jsonl with audio paths relative to the manifest. Copied elsewhere, the first
    validation batch used to die with an audio loading error; now validate and the preflight say what to do."""
    from indic_transcribe_finetune.train.prepare import check_manifest_audio
    flat = tmp_path / "packed" / "flat"
    (flat / "audio" / "ab").mkdir(parents=True)
    (flat / "audio" / "ab" / "x.flac").write_bytes(b"0")
    row = json.dumps({"audio_filepath": "audio/ab/x.flac", "duration": 1.0, "text": "x", "target_lang": "hi"}) + "\n"
    for split in ("train", "dev"):
        (flat / f"{split}.jsonl").write_text(row)
    in_place = [f"data.manifest_filepath={flat / 'train.jsonl'}", f"data.validation_manifest={flat / 'dev.jsonl'}"]
    check_manifest_audio(make_cfg(sets=in_place))                                   # used where itdb wrote them: fine
    copied = tmp_path / "work"
    copied.mkdir()
    (copied / "dev.jsonl").write_text(row)
    moved = [in_place[0], f"data.validation_manifest=[{flat / 'dev.jsonl'},{copied / 'dev.jsonl'}]"]
    with pytest.raises(PreflightError, match=r"work/dev\.jsonl:1: audio_filepath 'audio/ab/x\.flac' is relative .*packed/flat"):
        check_manifest_audio(make_cfg(sets=moved))
    att, m = attestation()
    with pytest.raises(PreflightError, match="is relative"):
        prepare_run(make_cfg(sets=gate_sets(att, m) + moved + ["data.gate.override_unverified=true"]), str(nemo_file))
    assert cli.main(["validate", "--base", _family(), "--regime", "adapter_linear", "--preset", "quickstart_24gb",
                     "--set", "run.name=r", "--set", "flex.preservation_exception=uncertified",
                     "--set", moved[0], "--set", moved[1]]) == 1 and "is relative" in capsys.readouterr().err
    (copied / "audio").symlink_to(flat / "audio")                                   # the documented fix
    check_manifest_audio(make_cfg(sets=moved))
    (copied / "abs.jsonl").write_text(json.dumps({"audio_filepath": str(tmp_path / "nowhere.flac")}) + "\nnot json\n")
    check_manifest_audio(make_cfg(sets=[in_place[0], f"data.validation_manifest={copied / 'abs.jsonl'}"]))   # absolute: NeMo's business


def test_validation_interval_counts_batches_across_epochs(make_cfg):
    """Small data: an epoch shorter than val_check_interval never validated and never wrote a checkpoint, because
    Lightning counts an integer interval inside one epoch unless check_val_every_n_epoch is None."""
    from indic_transcribe_finetune.train.run import trainer_kwargs
    for recipe, steps in (("low", 100), ("mid", 250), ("high", 500)):       # optimizer steps, 2 micro-batches each on this preset
        kw = trainer_kwargs(make_cfg(recipe=recipe))
        assert kw["val_check_interval"] == steps * 2 and kw["check_val_every_n_epoch"] is None
    kw = trainer_kwargs(make_cfg(sets=["train.max_steps=20"]))
    assert kw["val_check_interval"] == 2 * 2 and kw["check_val_every_n_epoch"] is None and kw["max_steps"] == 20
    kw = trainer_kwargs(make_cfg(sets=["train.val_check_interval=0.5"]))        # a fraction of one epoch: Lightning's own meaning
    assert kw["val_check_interval"] == 0.5 and kw["check_val_every_n_epoch"] == 1


def test_tarred_training_gives_nemo_an_integer_batch_limit(make_cfg):
    """data.tarred sets is_tarred, and NeMo's setup_training_data then takes len() of the lhotse iterable dataset unless
    limit_train_batches is an int (GPU run: TypeError 'IterableDatasetWrapper' has no len())."""
    from indic_transcribe_finetune.train.run import trainer_kwargs
    assert "limit_train_batches" not in trainer_kwargs(make_cfg(sets=["train.max_steps=20"]))
    cfg = make_cfg(regime="adapter_linear", preset="quickstart_24gb", sets=[
        "train.max_steps=20", "data.manifest_filepath=null", "data.tarred.manifest_filepath=m__OP_0..3_CL_.json",
        "data.tarred.tarred_audio_filepaths=a__OP_0..3_CL_.tar"])
    kw = trainer_kwargs(cfg)
    assert kw["limit_train_batches"] == 20 * cfg.preset.accum_grad_batches and kw["check_val_every_n_epoch"] is None


# ------------------------------------------------------------------ audit fixes: Flex guard, Slurm trainer, launch, data-gate
def _flex_manifest(path, native, itn, rom):
    rows = [("false", "false")] * native + [("true", "false")] * itn + [("false", "true")] * rom
    path.write_text("".join(json.dumps({"audio_filepath": str(path.parent / "a.flac"), "duration": 1.0, "text": "x",
                                        "target_lang": "hi", "itn": i, "romanized": r}) + "\n" for i, r in rows))
    return path


def _flex_cfg(tmp_path, train, *sets):
    from indic_transcribe_finetune.config.resolve import load_config
    try:
        return load_config("flex", "adapter_linear", "quickstart_24gb", sets=[
            "run.name=fx", f"run.output_dir={tmp_path / 'runs'}", f"data.manifest_filepath={train}",
            "data.validation_manifest=dev.jsonl", *sets])
    except Exception as e:  # noqa: BLE001
        if "unknown base_model 'flex'" in str(e):
            pytest.skip("flex base config is not part of this single-model repository")
        raise


SHARES = ["data.mode_share.native=0.35", "data.mode_share.itn=0.29", "data.mode_share.romanized=0.36"]     # the README line


def test_flex_mode_share_is_checked_against_the_manifest(tmp_path):
    """The native-only guard trusted the typed shares: the README's example line with a native-only manifest passed
    unflagged, which is exactly the silent loss of ITN / romanized the guard exists to prevent."""
    from indic_transcribe_finetune.train.prepare import check_flex_mode_share, measured_mode_share
    native_only = _flex_manifest(tmp_path / "native.jsonl", 100, 0, 0)
    with pytest.raises(PreflightError, match=r"data.mode_share does not describe the training data .*'itn': \(0\.29, 0\.0\)"):
        check_flex_mode_share(_flex_cfg(tmp_path, native_only, *SHARES), [])
    mixed = _flex_manifest(tmp_path / "mixed.jsonl", 35, 29, 36)
    cfg = _flex_cfg(tmp_path, mixed, *SHARES)
    assert measured_mode_share(cfg) == {"itn": 0.29, "native": 0.35, "romanized": 0.36}
    flags = []
    check_flex_mode_share(cfg, flags)
    assert flags == []
    check_flex_mode_share(_flex_cfg(tmp_path, mixed, "data.mode_share.native=0.36", "data.mode_share.itn=0.28",
                                    "data.mode_share.romanized=0.36"), flags)                 # within the 0.02 tolerance
    assert cli.main(["validate", "--base", "flex", "--regime", "adapter_linear", "--preset", "quickstart_24gb", "--set", "run.name=r",
                     "--set", f"data.manifest_filepath={native_only}", "--set", "data.validation_manifest=d.jsonl",
                     *[x for s in SHARES for x in ("--set", s)]]) == 1
    # the documented native-only route is untouched, and stays stamped
    check_flex_mode_share(_flex_cfg(tmp_path, native_only, "flex.preservation_exception=uncertified"), flags)
    # a source that cannot be read (not there yet / not an itdb pack): the run is stamped, never silently trusted
    check_flex_mode_share(_flex_cfg(tmp_path, tmp_path / "absent.jsonl", *SHARES), flags)
    assert flags == ["flex_modes_declared_unverified"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"audio_filepath": "/a.flac", "itn": "yes"}) + "\n")
    with pytest.raises(PreflightError, match=r"bad\.jsonl:1: cannot read the output mode"):
        check_flex_mode_share(_flex_cfg(tmp_path, bad, *SHARES), [])


def test_slurm_cluster_sets_the_trainer_to_the_allocation(make_cfg):
    """Lightning refuses to start when trainer.num_nodes != SLURM_NNODES (num_nodes=1 against --nodes=2)."""
    cfg = make_cfg(cluster="slurm", sets=["cluster.nodes=2", "cluster.gpus_per_node=4"])
    assert (cfg.trainer.num_nodes, cfg.trainer.devices) == (2, 4)
    cfg = make_cfg(cluster="slurm", sets=["cluster.nodes=2", "trainer.num_nodes=3", "trainer.devices=2"])   # explicit values stand
    assert (cfg.trainer.num_nodes, cfg.trainer.devices) == (3, 2)
    cfg = make_cfg(cluster="torchrun", sets=["cluster.nnodes=2", "cluster.nproc_per_node=4"])
    assert (cfg.trainer.num_nodes, cfg.trainer.devices) == (2, -1)
    assert (make_cfg().trainer.num_nodes, make_cfg().trainer.devices) == (1, -1)


def test_launch_without_cluster_fails_before_anything_is_written(tmp_path, nemo_file, attestation, capsys):
    att, _ = attestation()
    out = tmp_path / "o"
    assert cli.main(_train_args(out, nemo_file, att, "--launch")) == 1 and "--launch needs --cluster" in capsys.readouterr().err
    assert not out.exists()                                         # so the corrected command is not refused as a changed config
    assert cli.main(_train_args(out, nemo_file, att, "--cluster", "local", "--launch")) == 0


def test_launcher_never_contains_credentials(make_cfg):
    from indic_transcribe_finetune.errors import ConfigError
    cfg = make_cfg(cluster="slurm", sets=["cluster.extra_env.OMP_NUM_THREADS=4", "cluster.extra_env.NOTE=a b; rm -rf x"])
    s = render(cfg.cluster, "r", "cfg.yaml", "m.nemo")
    assert "export OMP_NUM_THREADS=4" in s and "export NOTE='a b; rm -rf x'" in s           # values are shell-quoted
    for key in ("HF_TOKEN", "WANDB_API_KEY", "MY_PASSWORD"):
        with pytest.raises(ConfigError, match="are not written into the launcher"):
            render(make_cfg(cluster="slurm", sets=[f"cluster.extra_env.{key}=abc"]).cluster, "r", "cfg.yaml", "m.nemo")


def test_baseline_cell_wer_is_a_config_key(make_cfg):
    cfg = make_cfg(sets=["train.monitor=val_macro_wer", "train.baseline_cell_wer.hi|native=0.1"])
    assert dict(cfg.train.baseline_cell_wer) == {"hi|native": 0.1} and dict(make_cfg().train.baseline_cell_wer) == {}


def test_data_gate_checks_what_it_is_given_and_says_what_it_skipped(tmp_path, attestation, nemo_file, capsys):
    att, m = attestation(family="flex")
    assert cli.main(["data-gate", str(att), "--family", "flex"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "model family" in out["checked"] and any("--model" in x for x in out["not_checked"])
    assert cli.main(["data-gate", str(att), "--family", "core"]) == 2                          # a Flex attestation in a Core repo
    assert "model_family 'flex'" in json.loads(capsys.readouterr().out)["reasons"][0]
    assert cli.main(["data-gate", str(att), "--family", "flex", "--manifest", f"train={m}"]) == 0
    assert "train manifest hash" in json.loads(capsys.readouterr().out)["checked"]
    m.write_text("changed\n")
    assert cli.main(["data-gate", str(att), "--family", "flex", "--manifest", f"train={m}"]) == 2
    capsys.readouterr()
    assert cli.main(["data-gate", str(att), "--family", "flex", "--model", str(nemo_file)]) == 2   # hashes of another tokenizer
    assert any("tokenizer_hash differs" in r for r in json.loads(capsys.readouterr().out)["reasons"])
    assert cli.main(["data-gate", str(att), "--manifest", "oops"]) == 1


def test_adapter_only_export_is_refused_for_a_run_that_trained_more(tmp_path, nemo_file, monkeypatch, capsys):
    import argparse
    from indic_transcribe_finetune.export import api
    monkeypatch.setattr(api, "run_context", lambda *a: {"weights": "w.ckpt", "revision": None, "adapter_cfg": {"dim": 8},
                                                        "run": {"regime": regime, "flags": []}})
    monkeypatch.setattr(api, "export_model", lambda *a, **k: {"status": "needs_publish_state_pass"})
    ns = dict(model=str(nemo_file), weights=None, run_dir="run", no_provenance=False, family="core", revision=None,
              license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
    regime = "full_ft"
    from indic_transcribe_finetune.errors import ConfigError
    with pytest.raises(ConfigError, match="would silently drop every other trained weight"):
        cli.cmd_export(argparse.Namespace(format="adapter", **ns))
    cli.cmd_export(argparse.Namespace(format="safetensors", **ns))
    regime = "adapter_linear"
    cli.cmd_export(argparse.Namespace(format="adapter", **ns))


def test_doctor_reports_a_broken_training_environment():
    """A venv where pip back-tracked tensorboard below what protobuf 7 supports installed 'successfully' and passed
    `itf doctor`; training then died at the first import."""
    from indic_transcribe_finetune.compat.env import environment_problems
    ok = environment_problems(importer=lambda m: None, version={"tensorboard": "2.21.0", "protobuf": "7.36.2"}.get)
    assert ok == []

    def boom(mod):
        if mod == "torch.utils.tensorboard":
            raise TypeError("Descriptors cannot be created directly.\nIf this call came from a _pb2.py file ...")
    bad = environment_problems(importer=boom, version={"tensorboard": "2.4.1", "protobuf": "7.36.2"}.get)
    assert bad[0] == "tensorboard 2.4.1 cannot work with protobuf 7.36.2 (tensorboard older than 2.12 needs protobuf 3.x)"
    assert bad[1] == "`import torch.utils.tensorboard` fails: TypeError: Descriptors cannot be created directly."
    assert environment_problems(importer=lambda m: None, version=lambda d: None) == []       # nothing installed: nothing to say


# ------------------------------------------------------------------ laptop findings: checkpoint staging, disk, config hints
def test_checkpoint_is_written_next_to_its_destination(tmp_path, monkeypatch):
    """Lightning staged every checkpoint (about 4.5 GB) in memory and again in $TMPDIR, then moved it; with /tmp on
    another filesystem (tmpfs) that is a second full copy. The file is now streamed into the checkpoint directory."""
    import tempfile
    from indic_transcribe_finetune.train.run import clean_stale_checkpoint_tmp, save_in_place
    elsewhere = tmp_path / "tmpfs"
    elsewhere.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(elsewhere))
    dest = tmp_path / "run" / "checkpoints" / "r--val_wer_avg=0.5000-epoch=0-step=10.ckpt"
    seen = {}

    def saver(obj, path):
        seen["path"] = Path(path)
        Path(path).write_bytes(obj)
    from pathlib import Path
    save_in_place(b"weights", dest, saver)
    assert dest.read_bytes() == b"weights" and seen["path"].parent == dest.parent and seen["path"].name.endswith(".tmp")
    assert list(elsewhere.iterdir()) == [] and [p.name for p in dest.parent.iterdir()] == [dest.name]
    save_in_place(b"newer", dest, saver)                                           # overwrite (the -last checkpoint) is atomic
    assert dest.read_bytes() == b"newer"

    def dies(obj, path):
        Path(path).write_bytes(b"partial")
        raise OSError(28, "No space left on device")
    with pytest.raises(OSError):
        save_in_place(b"x", dest, dies)
    assert dest.read_bytes() == b"newer" and [p.name for p in dest.parent.iterdir()] == [dest.name]   # old file intact, no debris
    (dest.parent / (dest.name + ".0123abcd.tmp")).write_bytes(b"left by a killed process")
    assert clean_stale_checkpoint_tmp(tmp_path / "run") == 1 and [p.name for p in dest.parent.iterdir()] == [dest.name]


def test_disk_space_is_checked_before_training(tmp_path, make_cfg, monkeypatch):
    import tempfile
    from pathlib import Path
    from indic_transcribe_finetune.train.prepare import check_disk_space
    GB = 1024 ** 3
    model = tmp_path / "m.nemo"
    with open(model, "wb") as f:
        f.truncate(5 * GB)                                                         # sparse: the size is what counts
    tmpd = tmp_path / "tmp"
    tmpd.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmpd))
    cfg = make_cfg(sets=[f"run.output_dir={tmp_path / 'out'}"])                   # save_top_k 5 -> 5 best + last + 1 in flight = 35 GB
    monkeypatch.setattr(Path, "stat", Path.stat)                                   # (same filesystem in this test)

    def free(gb):
        return lambda p: int(gb * GB)
    assert check_disk_space(cfg, str(model), 1, free(100)) == []
    w = check_disk_space(cfg, str(model), 1, free(20))
    assert len(w) == 1 and "20.0 GB free" in w[0] and "about 40 GB" in w[0] and "train.save_top_k" in w[0]
    with pytest.raises(PreflightError, match=r"not enough disk space: 12\.0 GB free .* about 15\.2 GB needed"):
        check_disk_space(cfg, str(model), 1, free(12))
    with pytest.raises(PreflightError, match="about 20.5 GB needed"):                # two ranks unpack the model twice
        check_disk_space(cfg, str(model), 2, free(18))
    one = make_cfg(sets=[f"run.output_dir={tmp_path / 'out'}", "train.save_top_k=1"])
    assert check_disk_space(one, str(model), 1, free(21)) == []                   # 5.25 unpack + (1 + last + 1) x 5
    every = make_cfg(sets=[f"run.output_dir={tmp_path / 'out'}", "train.save_top_k=-1"])
    w = check_disk_space(every, str(model), 1, free(100))                         # -1 keeps every checkpoint: unbounded
    assert len(w) == 1 and "keeps every checkpoint" in w[0]


def test_unknown_batch_key_names_the_real_knobs(make_cfg):
    from indic_transcribe_finetune.errors import ConfigError
    with pytest.raises(ConfigError, match=r"unknown config key\(s\) \['train.batch_size'\].*preset\.max_cuts.*preset\.batch_duration.*preset\.accum_grad_batches"):
        make_cfg(sets=["train.batch_size=1"])
    with pytest.raises(ConfigError) as e:
        make_cfg(sets=["train.max_stepz=1"])
    assert "preset.max_cuts" not in str(e.value)
    cfg = make_cfg(sets=["preset.max_cuts=2", "preset.batch_duration=20", "preset.accum_grad_batches=8"])
    assert (cfg.preset.max_cuts, cfg.preset.accum_grad_batches) == (2, 8)


def test_every_flex_route_that_protects_nothing_is_stamped(tmp_path):
    """`teacher_consistency` is not implemented in v1 and used to let a native-only Flex fine-tune through unflagged."""
    from indic_transcribe_finetune.config.validate import validate
    native_only = _flex_manifest(tmp_path / "native.jsonl", 10, 0, 0)
    for exc in ("uncertified", "teacher_consistency"):
        assert validate(_flex_cfg(tmp_path, native_only, f"flex.preservation_exception={exc}"))["flags"] == ["flex_modes_unverified"]


def test_certify_treats_both_flex_stamps_as_unverified(tmp_path):
    for i, flag in enumerate(("flex_modes_unverified", "flex_modes_declared_unverified")):
        run = tmp_path / f"run{i}"
        run.mkdir()
        (run / "run_state.json").write_text(json.dumps({"flags": [flag], "contract_valid": True}))
        rows = "".join(json.dumps({"id": f"{l}{m}{k}", "lang": l, "mode": m, "reference": "a b c", "hypothesis": "a b c", "duration": 5.0}) + "\n"
                       for l in ("hi", "ta") for m in ("native", "itn", "romanized") for k in range(12))
        (tmp_path / "r.jsonl").write_text(rows)
        cli.main(["certify", "--base-results", str(tmp_path / "r.jsonl"), "--ft-results", str(tmp_path / "r.jsonl"), "--family", "flex",
                  "--run-dir", str(run), "--min-utterances", "10", "--min-minutes", "0", "--out", str(tmp_path / f"o{i}")])
        g = json.loads((tmp_path / f"o{i}" / "publish_state.json").read_text())["gates"]["flex_modes"]
        assert g["state"] == "insufficient_evidence", flag


# ------------------------------------------------------------------ independent review of the branch
def test_resume_checkpoint_is_the_newest_step_not_the_first_name(tmp_path):
    """Checkpoint names start with the monitored metric, so a name sort can pick an older `-last` file."""
    d = tmp_path / "checkpoints"
    d.mkdir()
    for n in ("r--val_wer_avg=0.2852-epoch=0-step=20-last.ckpt", "r--val_wer_avg=0.2848-epoch=1-step=30-last.ckpt"):
        (d / n).write_bytes(b"x")
    assert rm.find_resume_ckpt(tmp_path).name.endswith("step=30-last.ckpt")


def test_launched_rank_resumes_from_the_same_checkpoint_while_run_state_is_moved(make_cfg, nemo_file, attestation, as_rank):
    """Rank zero's exp_manager moves run_state.json at start-up; a non-zero rank reading at that instant must still pick
    the checkpoint rank zero resumes from (Lightning restores it on every rank), not start from scratch."""
    att, m = attestation()
    cfg = make_cfg(sets=gate_sets(att, m) + ["data.gate.override_unverified=true"])
    ctx = prepare_run(cfg, str(nemo_file))
    (ctx.run_dir / "checkpoints").mkdir(exist_ok=True)
    ck = ctx.run_dir / "checkpoints" / "t1--val_wer=0.3-epoch=0-step=10-last.ckpt"
    ck.write_bytes(b"x")
    (ctx.run_dir / "run_state.json").rename(ctx.run_dir / "moved.json")
    as_rank("torchrun", 1, 2)
    assert prepare_run(cfg, str(nemo_file), world_size=2).resume_ckpt == ck


def test_model_overrides_cannot_name_a_data_source(make_cfg):
    """model_overrides is merged after the data gate: a source there would be trained on without being bound."""
    from indic_transcribe_finetune.config.validate import validate
    from indic_transcribe_finetune.errors import ConfigError
    for key in ("train_ds.manifest_filepath=other.jsonl", "train_ds.shar_path=/s", "train_ds.input_cfg=/x.yaml",
                "train_ds.tarred_audio_filepaths=/a.tar", "validation_ds.manifest_filepath=test.jsonl"):
        with pytest.raises(ConfigError, match="data sources are set through data"):
            validate(make_cfg(sets=[f"model_overrides.{key}"]))
    validate(make_cfg(sets=["model_overrides.train_ds.num_workers=2"]))        # other dataset keys stay allowed


def test_epoch_count_is_refused_for_an_endless_stream(make_cfg):
    """data.tarred + max_epochs (no max_steps) used to run one optimizer step per epoch (limit_train_batches = accum)."""
    from indic_transcribe_finetune.config.validate import validate
    from indic_transcribe_finetune.errors import ConfigError
    tar = ["data.manifest_filepath=null", "data.tarred.tarred_audio_filepaths=a__OP_0..1_CL_.tar",
           "data.tarred.manifest_filepath=m__OP_0..1_CL_.json"]
    for steps in ([], ["train.max_steps=-1"]):                 # -1 is Lightning's "no step limit"
        with pytest.raises(ConfigError, match="max_steps"):
            validate(make_cfg(sets=tar + ["train.max_epochs=3"] + steps))
    validate(make_cfg(sets=tar + ["train.max_epochs=3", "train.max_steps=100"]))
    validate(make_cfg(sets=["train.max_epochs=3"]))                                  # a flat manifest has epochs


@pytest.mark.parametrize("devices", ["-1", "2", "[0,1]", "'0,1'"])
def test_plain_itf_train_on_a_multi_gpu_box_records_lightnings_world_size(tmp_path, nemo_file, attestation, as_rank,
                                                                        monkeypatch, devices):
    """Without --launch, trainer.devices=-1 makes Lightning re-run the command in N-1 children with WORLD_SIZE=N. The
    parent recorded 1, so on a resume every child was refused ("world size changed 1 -> N")."""
    import torch
    from omegaconf import OmegaConf
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    att, _ = attestation()
    out = tmp_path / "o"
    args = _train_args(out, nemo_file, att, "--set", "trainer.accelerator=gpu", "--set", f"trainer.devices={devices}")
    assert cli.main(args + ["--dry-run"]) == 0                                    # the parent, before Lightning spawns
    assert json.loads((out / "r" / "run_state.json").read_text())["world_size"] == 2
    (out / "r" / "checkpoints" / "x-last.ckpt").write_bytes(b"1")
    as_rank("local", 1, 2)                                                        # the child Lightning starts
    prepare_run(OmegaConf.load(out / "r" / "resolved_config.yaml"), str(nemo_file))   # resumes, not refused


def test_resume_from_a_checkpoint_outside_the_run_stamps_the_run(tmp_path, nemo_file, attestation):
    """run.resume=<any .ckpt> loaded weights from outside the run with no check: a model trained on unverified data
    could continue as a gate-PASS run. Such a run is stamped, the stamp survives later legs, and a run's own
    checkpoint is not stamped."""
    att, _ = attestation()
    out = tmp_path / "o"
    foreign = tmp_path / "elsewhere" / "x-last.ckpt"
    foreign.parent.mkdir()
    foreign.write_bytes(b"1")
    assert cli.main(_train_args(out, nemo_file, att, "--set", f"run.resume={foreign}", "--dry-run")) == 0
    st = json.loads((out / "r" / "run_state.json").read_text())
    assert "resume_external_unverified" in st["flags"] and len(st["run_id"]) == 32
    assert cli.main(_train_args(out, nemo_file, att, "--set", f"run.resume={foreign}", "--dry-run")) == 0
    again = json.loads((out / "r" / "run_state.json").read_text())
    assert again["run_id"] == st["run_id"]                                       # one id for the life of the run
    own = out / "r2" / "checkpoints" / "x-last.ckpt"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"1")
    args = [a if a != "run.name=r" else "run.name=r2" for a in _train_args(out, nemo_file, att, "--set", f"run.resume={own}")]
    assert cli.main(args + ["--dry-run"]) == 0
    assert "resume_external_unverified" not in json.loads((out / "r2" / "run_state.json").read_text())["flags"]


def test_unverified_stamps_stay_for_the_life_of_the_run(tmp_path, nemo_file, attestation):
    from omegaconf import OmegaConf
    att, _ = attestation()
    out = tmp_path / "o"
    assert cli.main(_train_args(out, nemo_file, att, "--dry-run")) == 0
    sf = out / "r" / "run_state.json"
    st = json.loads(sf.read_text())
    sf.write_text(json.dumps({**st, "flags": st["flags"] + ["resume_external_unverified"]}))   # an earlier leg's stamp
    prepare_run(OmegaConf.load(out / "r" / "resolved_config.yaml"), str(nemo_file))
    assert "resume_external_unverified" in json.loads(sf.read_text())["flags"]


def test_model_overrides_cannot_mix_in_ungated_audio(make_cfg):
    """noise_path / rir_path make NeMo's lhotse dataloader mix other audio into every training example; that audio never
    went through the data gate."""
    from indic_transcribe_finetune.config.validate import validate
    from indic_transcribe_finetune.errors import ConfigError
    for key in ("train_ds.noise_path=/noise/cuts.jsonl.gz", "train_ds.rir_path=/rir/cuts.jsonl.gz"):
        with pytest.raises(ConfigError, match="data sources are set through data"):
            validate(make_cfg(sets=[f"model_overrides.{key}"]))
