"""Full fine-tune recipe of Core and Flex: the training recipe that produced the released model, not a tuned optimum.

AdamW (0.9, 0.98), weight decay 1e-3, peak lr 1e-5, cosine to 1e-6 with warmup over half of max_steps, gradient clipping off,
bf16, nothing frozen. The other regimes keep their inferred starting values and the global optimizer defaults."""
import pytest

from indic_transcribe_finetune.config.resolve import compute_model_overrides, optimizer_overrides
from indic_transcribe_finetune.config.validate import validate
from indic_transcribe_finetune.errors import ConfigError
from indic_transcribe_finetune.train.run import trainer_kwargs

FAMILIES = ("core", "flex")
TIERS = ("low", "mid", "high")
OTHER = ("adapter_linear", "decoder_only", "encoder_frozen")


def _cfg(make_cfg, base, regime, recipe="mid", *sets):
    extra = ["adapter.enabled=true"] if regime == "adapter_linear" else []
    return make_cfg(base=base, regime=regime, preset="quickstart_80gb", recipe=recipe, sets=list(sets) + extra)


@pytest.mark.parametrize("base", FAMILIES)
@pytest.mark.parametrize("tier", TIERS)
def test_full_ft_recipe_values(make_cfg, base, tier):
    cfg = _cfg(make_cfg, base, "full_ft", tier)
    o = cfg.optim
    assert o.name == "adamw" and list(o.betas) == [0.9, 0.98]
    assert o.weight_decay == pytest.approx(1e-3) and o.grad_clip == 0
    assert o.lr == pytest.approx(1e-5)
    assert o.sched.name == "CosineAnnealing" and o.sched.warmup_ratio == 0.5 and o.sched.min_lr == pytest.approx(1e-6)
    assert cfg.recipe.calibrated is False
    assert cfg.preset.precision == "bf16-mixed"
    assert list(cfg.regime.trainable) == [".*"] and not list(cfg.regime.optional)         # nothing frozen
    assert cfg.train.batchnorm_stats == "frozen"                                           # the fixes-2 rule stays
    assert cfg.adapter.enabled is False and cfg.lora.enabled is False


@pytest.mark.parametrize("base", FAMILIES)
def test_full_ft_model_overrides_carry_the_schedule(make_cfg, base):
    cfg = _cfg(make_cfg, base, "full_ft", "mid", "train.max_steps=1000")
    s = compute_model_overrides(cfg)["optim"]
    assert s["lr"] == pytest.approx(1e-5) and s["weight_decay"] == pytest.approx(1e-3) and s["betas"] == [0.9, 0.98]
    assert s["sched"] == {"name": "CosineAnnealing", "warmup_ratio": 0.5, "warmup_steps": None, "min_lr": pytest.approx(1e-6),
                          "max_steps": 1000}


@pytest.mark.parametrize("base", FAMILIES)
@pytest.mark.parametrize("regime,lr", [("adapter_linear", 5e-5), ("decoder_only", 1e-5), ("encoder_frozen", 7e-6)])
def test_other_modes_keep_their_values_and_the_global_optimizer_defaults(make_cfg, base, regime, lr):
    cfg = _cfg(make_cfg, base, regime)
    assert cfg.optim.lr == pytest.approx(lr)
    assert cfg.optim.weight_decay == pytest.approx(0.01) and cfg.optim.grad_clip == 1.0
    assert cfg.optim.sched.warmup_ratio == 0.05 and cfg.optim.sched.min_lr is None
    assert optimizer_overrides(cfg)["sched"]["min_lr"] == pytest.approx(lr * 0.1)


def test_user_values_still_win_over_the_recipe(make_cfg):
    cfg = _cfg(make_cfg, "core", "full_ft", "mid", "optim.grad_clip=1.0", "optim.weight_decay=0.01", "optim.lr=2e-5",
               "optim.sched.min_lr=null", "optim.sched.warmup_ratio=0.1")
    assert cfg.optim.grad_clip == 1.0 and trainer_kwargs(cfg)["gradient_clip_val"] == 1.0
    assert cfg.optim.weight_decay == 0.01
    o = optimizer_overrides(cfg)
    assert o["sched"]["min_lr"] == pytest.approx(2e-6) and o["sched"]["warmup_ratio"] == 0.1


def test_clip_zero_switches_clipping_off_and_nonzero_is_passed_through(make_cfg):
    """Lightning treats gradient_clip_val=0.0 as 'off' only through an internal check; None is the documented off value."""
    off = trainer_kwargs(_cfg(make_cfg, "core", "full_ft"))
    assert off["gradient_clip_val"] is None and off["precision"] == "bf16-mixed"
    assert trainer_kwargs(_cfg(make_cfg, "core", "decoder_only"))["gradient_clip_val"] == 1.0
    assert trainer_kwargs(_cfg(make_cfg, "core", "full_ft", "mid", "optim.grad_clip=0.5"))["gradient_clip_val"] == 0.5


@pytest.mark.parametrize("bad", ["-1", "true", "abc"])
def test_grad_clip_must_be_a_non_negative_number(make_cfg, bad):
    cfg = _cfg(make_cfg, "core", "full_ft", "mid", f"optim.grad_clip={bad}")
    with pytest.raises(ConfigError, match="grad_clip"):
        validate(cfg)


def test_the_full_ft_cell_validates(make_cfg):
    validate(_cfg(make_cfg, "core", "full_ft"))


def test_unknown_schedule_name_is_refused(make_cfg):
    with pytest.raises(ConfigError, match="optim.sched.name"):
        validate(_cfg(make_cfg, "core", "full_ft", "mid", "optim.sched.name=Linear"))


def test_recipe_files_label_full_ft_as_the_release_recipe_not_an_optimum():
    from indic_transcribe_finetune.config.resolve import _cfg_dir
    root = _cfg_dir()
    files = [root / "regime" / "full_ft.yaml"] + [root / "recipe" / f"{t}.yaml" for t in TIERS]
    files = [f for f in files if f.is_file()]          # the single-model realtime repository ships its own copies under configs/realtime
    assert files or not (root / "recipe").exists()
    for f in files:
        text = f.read_text()
        assert "not a tuned optimum" in text and "calibrated: false" in text, f
        assert "recipe that produced the released model" in text, f
        if f.parent.name == "recipe":
            assert "inferred starting values, not measured" in text, f


def test_a_peak_below_the_absolute_floor_lowers_the_floor_to_the_peak(make_cfg):
    """NeMo refuses a base lr below min_lr; a near-zero-lr base-parity run must still resolve (and never be raised to 1e-6)."""
    cfg = _cfg(make_cfg, "core", "full_ft", "mid", "optim.lr=1e-30")
    assert optimizer_overrides(cfg)["sched"]["min_lr"] == pytest.approx(1e-30)
    assert optimizer_overrides(_cfg(make_cfg, "core", "full_ft"))["sched"]["min_lr"] == pytest.approx(1e-6)
