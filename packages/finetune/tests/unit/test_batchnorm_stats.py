"""train.batchnorm_stats: BatchNorm running statistics must not drift during fine-tuning unless asked to."""
import pytest

from indic_transcribe_finetune.config.resolve import load_config
from indic_transcribe_finetune.config.validate import BATCHNORM_STATS, check_batchnorm_stats
from indic_transcribe_finetune.errors import ConfigError
from indic_transcribe_finetune.models.freezing import apply_regime

torch = pytest.importorskip("torch")
nn = torch.nn


class Tiny(nn.Module):
    """Layout of the Canary model in miniature: BatchNorm inside the encoder's conv module, LayerNorm in encoder and
    decoder, a residual adapter on the encoder (named like the itf adapters), a BatchNorm in the decoder as well so
    that the frozen-encoder regimes leave one trainable BatchNorm."""

    def __init__(self, width: int = 4):
        super().__init__()
        self.encoder = nn.ModuleDict({"conv": nn.Conv1d(4, 4, 3, padding=1), "batch_norm": nn.BatchNorm1d(4),
                                      "norm": nn.LayerNorm(4), "ff": nn.Linear(4, width), "back": nn.Linear(width, 4),
                                      "adapter_layer": nn.Linear(4, 4)})
        nn.init.zeros_(self.encoder["adapter_layer"].weight)
        self.transf_decoder = nn.ModuleDict({"proj": nn.Linear(4, 4), "bn": nn.BatchNorm1d(4), "norm": nn.LayerNorm(4)})
        self.log_softmax = nn.Linear(4, 4)

    def forward(self, x):                                   # x: (batch, 4, time)
        e = self.encoder
        h = e["batch_norm"](e["conv"](x)).mean(-1)
        h = e["norm"](h + e["back"](e["ff"](h)))
        h = h + e["adapter_layer"](h)
        d = self.transf_decoder
        return self.log_softmax(d["norm"](d["bn"](d["proj"](h))))


def batch():
    return torch.randn(8, 4, 5) * 5 + 3                    # far from the BatchNorm init statistics (mean 0, var 1)


def step(model):
    """One train-mode forward/backward/optimizer step, entered the way Lightning enters training."""
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model(batch()).pow(2).mean().backward()
    opt.step()


def stats(model):
    return {k: v.clone() for k, v in model.state_dict().items() if "running" in k or "num_batches" in k}


def setup(regime, mode, width=4):
    from indic_transcribe_finetune.train.run import pin_batchnorm
    torch.manual_seed(0)
    m = Tiny(width)
    cfg = load_config("core", regime, "quickstart_80gb", sets=[f"train.batchnorm_stats={mode}"])
    apply_regime(m.named_parameters(), cfg.regime)
    pinned = pin_batchnorm(m, all_modules=cfg.train.batchnorm_stats == "frozen")
    return m, pinned


def run(regime, mode, width=4):
    m, pinned = setup(regime, mode, width)
    before = stats(m)
    bn_w = m.encoder["batch_norm"].weight.detach().clone()
    step(m)
    after = stats(m)
    moved = {k.rsplit(".", 1)[0] for k in before if not torch.equal(before[k], after[k])}
    return pinned, moved, not torch.equal(bn_w, m.encoder["batch_norm"].weight.detach())


def test_default_is_frozen():
    assert load_config("core", "full_ft", "quickstart_80gb").train.batchnorm_stats == "frozen"
    assert load_config("flex", "full_ft", "quickstart_80gb").train.batchnorm_stats == "frozen"
    assert set(BATCHNORM_STATS) == {"frozen", "update"}


def test_full_ft_frozen_keeps_every_running_stat_but_trains_affine():
    pinned, moved, affine_trained = run("full_ft", "frozen")
    assert pinned == 2 and moved == set()
    assert affine_trained                      # eval-mode BatchNorm still learns its weight and bias


def test_full_ft_update_lets_stats_drift():
    pinned, moved, _ = run("full_ft", "update")
    assert pinned == 0 and moved == {"encoder.batch_norm", "transf_decoder.bn"}


@pytest.mark.parametrize("regime", ["decoder_only", "encoder_frozen"])
@pytest.mark.parametrize("mode", ["frozen", "update"])
def test_frozen_encoder_regimes_never_move_encoder_stats(regime, mode):
    pinned, moved, affine_trained = run(regime, mode)
    assert "encoder.batch_norm" not in moved and not affine_trained
    # update: the frozen encoder's BatchNorm is pinned (pin_frozen_batchnorm behaviour), the trainable decoder one drifts
    assert (pinned, moved) == ((2, set()) if mode == "frozen" else (1, {"transf_decoder.bn"}))


@pytest.mark.parametrize("mode", ["frozen", "update"])
def test_adapter_linear_moves_no_stats(mode):
    pinned, moved, _ = run("adapter_linear", mode, width=400)   # adapter share of parameters in the regime's range
    assert pinned == 2 and moved == set()                       # every BatchNorm is frozen under adapter_linear


def test_pin_survives_lightning_mode_switching():
    """Lightning toggles modes around validation in two ways: ``model.eval()`` / ``model.train()``, and capturing every
    submodule's ``.training`` flag and assigning it back (``_ModuleMode``). Either must leave BatchNorm in eval mode."""
    m, _ = setup("full_ft", "frozen")
    before = stats(m)
    for _ in range(3):
        step(m)                                      # model.train() path
        captured = {n: x.training for n, x in m.named_modules()}
        m.eval()                                     # validation
        with torch.no_grad():
            m(batch())
        for n, x in m.named_modules():               # Lightning's restore: assigns the captured flags back
            x.training = captured[n]
    step(m)
    assert not m.encoder["batch_norm"].training and m.encoder["norm"].training and m.encoder["conv"].training
    assert all(torch.equal(before[k], v) for k, v in stats(m).items())


def test_pin_survives_direct_training_flag():
    m, _ = setup("full_ft", "frozen")
    before = stats(m)
    for x in m.modules():
        x.training = True                            # bypasses train(): the forward pre-hook still forces eval
    m(batch())
    assert all(torch.equal(before[k], v) for k, v in stats(m).items())


def test_real_lightning_module_mode_restore():
    pytest.importorskip("lightning")
    from lightning.pytorch.utilities.model_helpers import _ModuleMode
    m, _ = setup("full_ft", "frozen")
    before = stats(m)
    mm = _ModuleMode()
    m.train()
    mm.capture(m)
    m.eval()
    mm.restore(m)
    step(m)
    assert not m.encoder["batch_norm"].training
    assert all(torch.equal(before[k], v) for k, v in stats(m).items())


def test_layernorm_and_other_modules_untouched():
    from indic_transcribe_finetune.train.run import has_running_stats
    m, _ = setup("full_ft", "frozen")
    m.train()
    assert all(x.training for n, x in m.named_modules() if not has_running_stats(x))
    assert not m.encoder["norm"]._forward_pre_hooks and not m.transf_decoder["norm"]._forward_pre_hooks
    assert not has_running_stats(nn.LayerNorm(4)) and not has_running_stats(nn.GroupNorm(2, 4))
    assert not has_running_stats(nn.InstanceNorm1d(4))                        # default: no running statistics


def test_other_running_stat_layers_are_pinned():
    from indic_transcribe_finetune.train.run import has_running_stats, pin_batchnorm
    mods = nn.ModuleList([nn.InstanceNorm1d(4, track_running_stats=True), nn.BatchNorm2d(4), nn.SyncBatchNorm(4),
                          nn.BatchNorm1d(4, track_running_stats=False)])
    assert [has_running_stats(x) for x in mods] == [True, True, True, False]
    assert pin_batchnorm(mods) == 3
    x = torch.randn(2, 4, 6) * 3 + 2
    before = mods[0].running_mean.clone()
    mods.train()
    mods[0](x)
    assert torch.equal(before, mods[0].running_mean)


def test_invalid_value_rejected():
    with pytest.raises(ConfigError, match="batchnorm_stats"):
        check_batchnorm_stats(load_config("core", "full_ft", "quickstart_80gb", sets=["train.batchnorm_stats=drift"]))


def test_config_from_an_earlier_version_rejected():
    """A saved resolved config without the key (an earlier version's run, relaunched through train.sh) is refused, so
    the run cannot silently resume under different BatchNorm behaviour."""
    from omegaconf import OmegaConf
    cfg = load_config("core", "full_ft", "quickstart_80gb")
    OmegaConf.set_struct(cfg, False)
    del cfg.train["batchnorm_stats"]
    with pytest.raises(ConfigError, match="earlier version"):
        check_batchnorm_stats(cfg)
