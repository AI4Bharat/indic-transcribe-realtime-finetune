import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune.config.resolve import (compute_model_overrides, config_hash, load_config, redact)
from indic_transcribe_finetune.config.validate import check_data_source, validate
from indic_transcribe_finetune.errors import ConfigError, PreflightError

BASES = ["core", "flex"]
REGIMES = ["adapter_linear", "decoder_only", "encoder_frozen", "full_ft"]
PRESETS = ["quickstart_24gb", "quickstart_48gb", "quickstart_80gb"]


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("preset", PRESETS)
def test_every_combination_composes(make_cfg, base, regime, preset):
    sets = ["flex.preservation_exception=uncertified"]
    cfg = make_cfg(base, regime, preset, sets=sets)
    v = validate(cfg)
    assert v["data_source"] == "manifest_filepath"
    assert cfg.optim.lr is not None and cfg.train.max_steps


def test_unknown_group_and_top_level_key(make_cfg):
    with pytest.raises(ConfigError):
        load_config("core", "nope", "quickstart_80gb")
    with pytest.raises(ConfigError, match="unknown top-level"):
        make_cfg(sets=["bogus.key=1"])


@pytest.mark.parametrize("extra", [
    ["data.shar_path=s"], ["data.input_cfg=[{type: x}]"],
    ["data.tarred.tarred_audio_filepaths=a", "data.tarred.manifest_filepath=m"],
])
def test_two_data_sources_error(make_cfg, extra):
    cfg = make_cfg(sets=extra)
    with pytest.raises(ConfigError, match="exactly one"):
        check_data_source(cfg.data)


def test_no_data_source_error(make_cfg):
    cfg = make_cfg(sets=["data.manifest_filepath=null"])
    with pytest.raises(ConfigError, match="exactly one"):
        check_data_source(cfg.data)


def test_tarred_needs_both(make_cfg):
    cfg = make_cfg(sets=["data.manifest_filepath=null", "data.tarred.tarred_audio_filepaths=a"])
    with pytest.raises(ConfigError, match="both"):
        check_data_source(cfg.data)


def test_flex_native_only_is_error(make_cfg):
    with pytest.raises(PreflightError, match="would erase the ITN/romanized"):
        validate(make_cfg("flex", sets=["data.mode_share.native=1.0"]))


def test_flex_replay_ok_and_uncertified_flag(make_cfg):
    ok = make_cfg("flex", sets=["data.mode_share.native=0.6", "data.mode_share.itn=0.2",
                                "data.mode_share.romanized=0.2"])
    assert validate(ok)["flags"] == []
    unc = make_cfg("flex", sets=["flex.preservation_exception=uncertified"])
    assert validate(unc)["flags"] == ["flex_modes_unverified"]


def test_flex_frozen_decoder_exception_needs_non_decoder_regime(make_cfg):
    bad = make_cfg("flex", "decoder_only", sets=["flex.preservation_exception=frozen_decoder_with_replay",
                                                   "data.mode_share.itn=0.2", "data.mode_share.romanized=0.2"])
    with pytest.raises(PreflightError, match="does not train the decoder"):
        validate(bad)


def test_core_rejects_itn_mode(make_cfg):
    with pytest.raises(ConfigError, match="not supported by base model family core"):
        validate(make_cfg("core", sets=["data.mode_share.itn=0.5"]))


def test_unknown_language_and_mode(make_cfg):
    with pytest.raises(ConfigError, match="not supported by core"):
        validate(make_cfg(sets=["data.languages=[zz]"]))
    with pytest.raises(ConfigError, match="unknown mode"):
        validate(make_cfg(sets=["data.mode_share.mixed_itn=1"]))


def test_v1_disabled_features(make_cfg):
    with pytest.raises(ConfigError, match="v1.1"):
        validate(make_cfg(sets=["tokenizer.extension.enabled=true"]))
    with pytest.raises(ConfigError, match="LoRA"):
        validate(make_cfg(sets=["lora.enabled=true"]))


def test_target_registry(make_cfg):
    cfg = make_cfg(sets=["model_overrides.decoding._target_=os.system"])
    with pytest.raises(ConfigError, match="registry"):
        validate(cfg)


def test_hash_stable_and_sensitive(make_cfg):
    a, b = make_cfg(), make_cfg()
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(make_cfg(sets=["optim.lr=0.5"]))


def test_redaction():
    assert redact({"logging": {"wandb": {"api_key": "x", "project": "p"}}})["logging"]["wandb"] == \
        {"api_key": "<redacted>", "project": "p"}


def test_redaction_keeps_tokenizer_block(make_cfg):
    """the key `tokenizer` contains the substring `token` but is not a secret (a redacted tokenizer crashed every rank)."""
    plain = redact({"tokenizer": {"model": "core"}, "logging": {"hf_token": "x"}, "auth_token": "y"})
    assert plain["tokenizer"] == {"model": "core"}
    assert plain["logging"]["hf_token"] == "<redacted>" and plain["auth_token"] == "<redacted>"
    from indic_transcribe_finetune.config.resolve import to_plain
    assert redact(to_plain(make_cfg()))["tokenizer"] != "<redacted>"


@pytest.mark.parametrize("key", ["token", "hf_token", "HF_TOKEN", "access-token", "hfToken", "api_key", "apiKey", "WANDB_API_KEY",
                                 "apikey", "secret", "client_secret", "aws_secret_access_key", "password", "db_passwd",
                                 "private_key", "credentials", "google_application_credentials"])
def test_secret_keys_are_redacted(key):
    assert redact({"a": {key: "s3cr3t"}}) == {"a": {key: "<redacted>"}}


@pytest.mark.parametrize("key", ["tokenizer", "tokenizer_hash", "verify_tokenizer_lock", "pretokenize", "max_tokens", "num_tokens",
                                 "token_len", "max_token_len", "bos_token", "pad_token", "spl_tokens", "tokens", "monitor",
                                 "key", "sort_key", "text_key", "keys", "detokenize", "require_zero_unk"])
def test_config_keys_that_only_look_like_secrets_are_kept(key):
    for value in ("x", 7, True, {"model": "core"}, ["a"]):
        assert redact({"a": {key: value}}) == {"a": {key: value}}


def test_redaction_masks_everything_under_a_secret_key_and_is_idempotent():
    doc = {"cluster": {"extra_env": {"HF_TOKEN": "hf_abc", "OMP_NUM_THREADS": 4}},
           "credentials": {"user": "u", "pin": 1234, "enabled": True, "note": None, "empty": "", "list": ["a", 2]}}
    red = redact(doc)
    assert red["cluster"]["extra_env"] == {"HF_TOKEN": "<redacted>", "OMP_NUM_THREADS": 4}
    assert red["credentials"] == {"user": "<redacted>", "pin": "<redacted>", "enabled": True, "note": None, "empty": "",
                                  "list": ["<redacted>", "<redacted>"]}
    assert redact(red) == red and doc["credentials"]["user"] == "u"      # idempotent; the input is not modified


def test_redaction_changes_nothing_in_any_shipped_config():
    """A resolved config without credentials must survive redaction unchanged: launched ranks train from the saved
    (redacted) file, so a key redacted by mistake changes or crashes the run."""
    from importlib import resources
    from indic_transcribe_finetune.config.resolve import to_plain
    root = resources.files("indic_transcribe_finetune") / "configs"
    from indic_transcribe_finetune.config.resolve import FAMILY_GROUPS
    names = lambda g: sorted(p.name[:-5] for p in (root / g).iterdir() if p.name.endswith(".yaml"))  # noqa: E731
    n = 0
    for base in names("base_model"):
        grp = f"{base}/" if base in FAMILY_GROUPS else ""     # the realtime model has its own regime / preset groups
        for regime in names(grp + "regime"):
            for preset in names(grp + "preset"):
                for cluster in [None] + names("cluster"):
                    cfg = load_config(base, regime, preset, cluster=cluster, sets=[
                        "run.name=r", "data.manifest_filepath=t.json", "model_overrides.train_ds.pretokenize=true"])
                    plain = to_plain(cfg)
                    assert redact(plain) == plain
                    n += 1
    assert n >= 4 * 3 * 4


def test_model_overrides_derivation(make_cfg):
    ov = compute_model_overrides(make_cfg())
    assert ov["train_ds"]["manifest_filepath"] == "train.json" and ov["train_ds"]["use_lhotse"]
    assert ov["optim"]["sched"]["min_lr"] == pytest.approx(ov["optim"]["lr"] * 0.1)


def test_validation_manifest_required(make_cfg):
    from indic_transcribe_finetune.errors import PreflightError
    cfg = make_cfg(sets=["data.validation_manifest=null"])
    with pytest.raises(PreflightError, match="validation_manifest"):
        validate(cfg)


def test_nested_typo_rejected(make_cfg):
    with pytest.raises(ConfigError, match="optim.epss"):
        make_cfg(sets=["optim.epss=1e-6"])


def test_optim_eps_is_wired(make_cfg):
    assert compute_model_overrides(make_cfg(sets=["optim.eps=1e-6"]))["optim"]["eps"] == 1e-6


@pytest.mark.parametrize("steps,expect_steps", [(150, 15), (5, 1), (100000, 250)])
def test_val_check_interval_derived_from_max_steps(make_cfg, steps, expect_steps):
    cfg = make_cfg(sets=[f"train.max_steps={steps}"])
    # cadence in OPTIMIZER steps: min(recipe cadence, max(1, max_steps // 10)), recipe cadence is 250 here; Lightning counts
    # an integer interval in batches, so it is multiplied by accum_grad_batches
    assert cfg.train.val_check_interval == expect_steps * cfg.preset.accum_grad_batches


@pytest.mark.parametrize("preset", ["quickstart_24gb", "quickstart_48gb", "quickstart_80gb"])
def test_validation_count_does_not_depend_on_accumulation(make_cfg, preset):
    """A 1,000-step adapter run on the 24 GB preset (4 micro-batches per step) validated every 25 steps, 40 times instead of
    10, and took about 4x longer: the step cadence was handed to Lightning as batches."""
    cfg = make_cfg(regime="adapter_linear", preset=preset, sets=["train.max_steps=1000"])
    assert cfg.train.val_check_interval == 100 * cfg.preset.accum_grad_batches     # every 100 optimizer steps, 10 passes
    assert 1000 // (cfg.train.val_check_interval // cfg.preset.accum_grad_batches) == 10


def test_val_check_interval_explicit_wins(make_cfg):
    assert make_cfg(sets=["train.max_steps=150", "train.val_check_interval=7"]).train.val_check_interval == 7


def test_flat_manifest_training_uses_one_sampler_seed_on_all_ranks(make_cfg, tmp_path):
    """NeMo's default `shard_seed: trng` shuffles differently on every DDP rank; with a map-style (flat manifest)
    dataset that breaks lhotse's every-N-th-batch split (see the lhotse test below)."""
    ov = compute_model_overrides(make_cfg(sets=["run.seed=7"]))
    assert ov["train_ds"]["shard_seed"] == 7 and ov["train_ds"]["seed"] == 7 and "shard_seed" not in ov["validation_ds"]
    for src in ("data.shar_path=/p/shar", "data.input_cfg=/p/input_cfg.yaml"):                # iterable sources: NeMo's default
        assert "shard_seed" not in compute_model_overrides(make_cfg(sets=["data.manifest_filepath=null", src]))["train_ds"]
    flat_mix = tmp_path / "flat_mix.yaml"                                                      # input_cfg of flat manifests: map-style too
    flat_mix.write_text("- {type: nemo, manifest_filepath: a.jsonl, weight: 0.5}\n"
                        "- input_cfg: [{type: nemo, manifest_filepath: b.jsonl}]\n")
    tar_mix = tmp_path / "tar_mix.yaml"
    tar_mix.write_text("- {type: nemo_tarred, manifest_filepath: m__OP_0..1_CL_.json, tarred_audio_filepaths: a__OP_0..1_CL_.tar}\n")
    shar_mix = tmp_path / "shar_mix.yaml"
    shar_mix.write_text("- {type: lhotse_shar, shar_path: s}\n")
    for mix, seeded in ((flat_mix, True), (tar_mix, False), (shar_mix, False)):
        ov = compute_model_overrides(make_cfg(sets=["run.seed=7", "data.manifest_filepath=null", f"data.input_cfg={mix}"]))
        assert (ov["train_ds"].get("shard_seed") == 7) is seeded, mix.name
    user = compute_model_overrides(make_cfg(sets=["model_overrides.train_ds.shard_seed=randomized"]))
    assert user["train_ds"]["shard_seed"] == "randomized"                                      # an explicit override still wins


@pytest.mark.parametrize("world", [2, 5, 7])
def test_lhotse_rank_split_needs_a_shared_seed(make_cfg, world):
    """The mechanism behind the multi-GPU crash at the end of the first epoch, on lhotse itself: with one seed every
    rank gets the same number of batches and the ranks partition the data; with per-process random seeds they do not."""
    pytest.importorskip("lhotse")
    import random
    import warnings
    from lhotse import CutSet, MonoCut, Recording
    from lhotse.audio import AudioSource
    from lhotse.dataset import DynamicCutSampler
    rng = random.Random(0)
    cuts = []
    for i in range(1500):
        d = round(rng.uniform(2, 20), 2)
        rec = Recording(id=f"r{i}", sources=[AudioSource("file", [0], f"/x/{i}.flac")], sampling_rate=16000,
                        num_samples=int(d * 16000), duration=d)
        cuts.append(MonoCut(id=f"c{i}", start=0, duration=d, channel=0, recording=rec))
    cs = CutSet.from_cuts(cuts)
    preset = make_cfg(regime="adapter_linear", preset="quickstart_24gb").preset

    def epoch(seed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return [[c.id for b in DynamicCutSampler(cs, max_duration=preset.batch_duration, max_cuts=preset.max_cuts, shuffle=True,
                                                    seed=seed, rank=r, world_size=world) for c in b] for r in range(world)], \
                   [sum(1 for _ in DynamicCutSampler(cs, max_duration=preset.batch_duration, max_cuts=preset.max_cuts, shuffle=True,
                                                     seed=seed, rank=r, world_size=world)) for r in range(world)]
    seed = compute_model_overrides(make_cfg())["train_ds"]["shard_seed"]
    ids, counts = epoch(seed)
    flat = [i for r in ids for i in r]
    assert len(set(counts)) == 1                                           # every rank leaves the epoch at the same batch
    assert len(flat) == len(set(flat))                                     # no clip is read by two ranks
    assert len(flat) >= 1500 - 4 * world                                   # only the tail of the last round is skipped
    ids, _ = epoch("trng")                                                 # NeMo's default: the ranks overlap heavily
    flat = [i for r in ids for i in r]
    assert len(flat) - len(set(flat)) > 100 and 1500 - len(set(flat)) > 100


def test_default_learning_rate_is_5e_5_and_uncalibrated(make_cfg):
    """Default fine-tuning learning rate (default tier `mid`, `adapter_linear`): 5e-5, marked uncalibrated."""
    cfg = make_cfg(regime="adapter_linear", preset="quickstart_24gb")
    assert cfg.recipe.size_tier == "mid" and cfg.optim.lr == pytest.approx(5e-5) and cfg.recipe.calibrated is False
    for recipe in ("low", "mid", "high"):
        assert make_cfg(recipe=recipe).recipe.calibrated is False
    assert make_cfg(sets=["optim.lr=3e-5"]).optim.lr == pytest.approx(3e-5)          # an explicit value still wins


def test_full_ft_peak_learning_rate_is_the_release_recipe_and_other_modes_keep_theirs(make_cfg):
    """Full fine-tune: peak lr 1e-5 in every tier (the training recipe that produced the released model; not a tuned
    optimum), still uncalibrated. The other modes keep their inferred starting values."""
    lr = lambda regime, recipe="mid": make_cfg(regime=regime, preset="quickstart_80gb", recipe=recipe).optim.lr
    assert [lr("full_ft", t) for t in ("low", "mid", "high")] == pytest.approx([1e-5] * 3)
    assert make_cfg(regime="full_ft", preset="quickstart_80gb").recipe.calibrated is False
    assert [lr(r) for r in ("adapter_linear", "decoder_only", "encoder_frozen")] == pytest.approx([5e-5, 1e-5, 7e-6])
    assert [lr("adapter_linear", t) for t in ("low", "high")] == pytest.approx([1e-4, 2e-5])


def test_bucketing_on_a_flat_source_is_deterministic_per_seed(make_cfg):
    """NeMo's default concurrent_bucketing fills buckets from a thread: with use_bucketing on a map-style source the
    ranks then cut different batch sequences despite one shard_seed. itf turns concurrency off there."""
    ov = compute_model_overrides(make_cfg(sets=["model_overrides.train_ds.use_bucketing=true"]))
    assert ov["train_ds"]["concurrent_bucketing"] is False and ov["train_ds"]["shard_seed"] == ov["train_ds"]["seed"]
    with pytest.raises(Exception, match="concurrent_bucketing"):
        compute_model_overrides(make_cfg(sets=["model_overrides.train_ds.use_bucketing=true",
                                               "model_overrides.train_ds.concurrent_bucketing=true"]))
    assert "concurrent_bucketing" not in compute_model_overrides(make_cfg())["train_ds"]        # no bucketing: untouched
