"""Realtime config, regimes, gated adapters, row guard, lookahead sampling, validation plan (no NeMo)."""
import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune.config.resolve import load_config
from indic_transcribe_finetune.config.validate import validate
from indic_transcribe_finetune.errors import ConfigError, ModelValidationError
from indic_transcribe_finetune.models.freezing import apply_regime
from indic_transcribe_finetune.realtime import config as RC, regimes as RG, registry as R
from indic_transcribe_finetune.realtime.train import validation_plan

from rt_helpers import make_rt_nemo, rt_config, rt_sets


def cfg_for(tmp_path, regime="adapter_lang_gated", preset="quickstart_24gb", *extra):
    return load_config("realtime", regime, preset, sets=rt_sets(tmp_path, *extra))


class P:
    def __init__(self, n=1):
        self.n, self.requires_grad = n, True

    def numel(self):
        return self.n


def fake_params():
    ps = [(f"encoder.layers.{i}.{n}", P(12_600)) for i in range(24) for n in ("conv.w", "attn.w")]
    ps += [(f"encoder.layers.{i}.itf_adapters.adapter_layer.down.weight", P(260)) for i in range(24)]
    ps += [("encoder.pre_encode.w", P(4_000)), ("prompt_kernel.0.weight", P(4_500)), ("decoder.prediction.embed.weight", P(4_400)),
           ("decoder.prediction.dec_rnn.w", P(6_600)), ("joint.pred.weight", P(400)), ("joint.enc.weight", P(700)),
           ("joint.joint_net.2.weight", P(4_400)), ("joint.joint_net.2.bias", P(7)), ("ctc_decoder.decoder_layers.0.weight", P(7_100)),
           ("ctc_decoder.decoder_layers.0.bias", P(7))]
    return ps


@pytest.mark.parametrize("regime", RC.REGIMES)
@pytest.mark.parametrize("preset", ["quickstart_24gb", "quickstart_48gb", "quickstart_80gb"])
def test_every_regime_and_preset_resolves_and_validates(tmp_path, regime, preset):
    cfg = cfg_for(tmp_path, regime, preset)
    v = validate(cfg)
    assert cfg.optim.lr > 0 and cfg.optim.grad_clip == 0.5 and cfg.spec_augment.time_masks == 10
    assert not cfg.preset.verified and any("unverified" in w for w in v["warnings"])
    assert any("affected" in w for w in v["warnings"]) == (regime != "adapter_lang_gated")


def test_default_quickstart_regime_is_the_gated_one(tmp_path):
    assert cfg_for(tmp_path).preset.regime_hint == "adapter_lang_gated"
    assert RG.ISOLATING_REGIMES == ("adapter_lang_gated",)


def test_default_learning_rates_follow_the_lead_ruling_and_are_uncalibrated(tmp_path):
    """full_ft: peak 1.5e-4 in every tier (release recipe, Noam); every other realtime value is the Core/Flex value of its
    analogous regime in the same tier (inferred starting values, not measured); nothing is calibrated."""
    import yaml
    from indic_transcribe_finetune.config.resolve import _cfg_dir
    CONFIG_ROOT = _cfg_dir()
    # the Core/Flex tables (as shipped in the Core/Flex recipes; compared with those files when they are present)
    core = {"low": {"lr": {"adapter_linear": 1e-4, "decoder_only": 5e-6, "encoder_frozen": 3e-6, "full_ft": 1e-6}, "warmup_ratio": 0.10},
            "mid": {"lr": {"adapter_linear": 5e-5, "decoder_only": 1e-5, "encoder_frozen": 7e-6, "full_ft": 1e-5}, "warmup_ratio": 0.05},
            "high": {"lr": {"adapter_linear": 2e-5, "decoder_only": 1e-5, "encoder_frozen": 1e-5, "full_ft": 1e-5}, "warmup_ratio": 0.03}}
    for t, want in core.items():
        f = CONFIG_ROOT / "recipe" / f"{t}.yaml"
        if f.is_file():          # the single-model realtime repository does not ship the Core/Flex recipes
            got = yaml.safe_load(f.read_text())["recipe_table"]
            assert {k: v for k, v in got["lr"].items() if k != "full_ft"} == {k: v for k, v in want["lr"].items() if k != "full_ft"}
            assert got["warmup_ratio"] == want["warmup_ratio"]
    core = {t: {"recipe_table": v} for t, v in core.items()}
    analog = {"adapter_lang_gated": "adapter_linear", "adapter_linear": "adapter_linear", "heads_only": "decoder_only",
              "encoder_top_n": "encoder_frozen", "full_ft": "full_ft"}
    for t in ("low", "mid", "high"):
        rt = yaml.safe_load((CONFIG_ROOT / "realtime" / "recipe" / f"{t}.yaml").read_text())
        assert rt["recipe"]["calibrated"] is False
        want = {r: core[t]["recipe_table"]["lr"][a] for r, a in analog.items()}
        want["full_ft"] = 1.5e-4            # peak of the release recipe (Noam schedule), not the Core/Flex value
        assert rt["recipe_table"]["lr"] == want
        assert rt["recipe_table"]["warmup_ratio"] == core[t]["recipe_table"]["warmup_ratio"]
    assert cfg_for(tmp_path).recipe.size_tier == "mid" and cfg_for(tmp_path).optim.lr == 5e-5      # default regime: adapter_lang_gated


@pytest.mark.parametrize("sets,match", [
    (["data.languages=[]"], "data.languages is required"),
    (["data.languages=[hi,hi]"], "duplicates"),
    (["data.languages=[xx]"], "not supported"),
    (["realtime.att_context_probs=[1,0]"], "att_context_probs"),
    (["realtime.encoder_top_n=0"], "encoder_top_n"),
    (["realtime.eval.lookaheads=[5]"], "lookaheads"),
    (["realtime.validation_lookaheads=[47,47]"], "lookaheads"),
    (["train.monitor=val_wer"], "val_wer_avg"),
    (["data.manifest_filepath=null", "data.shar_path=x"], "not supported for the realtime"),
    (["data.mode_share={native: 1.0}"], "mode_share"),
    (["adapter.locations=[encoder,decoder]"], "adapter.locations"),
])
def test_realtime_preflight_errors(tmp_path, sets, match):
    with pytest.raises(ConfigError, match=match):
        validate(cfg_for(tmp_path, "heads_only", "quickstart_48gb", *sets))


def test_non_uniform_lookahead_probs_are_flagged(tmp_path):
    v = validate(cfg_for(tmp_path, "full_ft", "quickstart_80gb", "realtime.att_context_probs=[0,0,0,0,0,0,1]"))
    assert v["flags"] == ["lookahead_specialised"]
    assert validate(cfg_for(tmp_path, "full_ft", "quickstart_80gb"))["flags"] == []


def test_derived_model_config_replaces_release_sections(tmp_path):
    cfg = cfg_for(tmp_path, "heads_only", "quickstart_48gb")
    rel = rt_config()
    out = RC.derive_train_cfg(rel, cfg)
    t = out["train_ds"]
    assert t["manifest_filepath"] == "train.json" and t["tarred_audio_filepaths"] is None and t["is_tarred"] is False
    assert "concat_sampling_technique" not in t and "bucketing_strategy" not in t and t["is_concat"] is False
    assert t["prompt_dictionary"]["hi"] == 6 and t["num_prompts"] == 128 and t["lang_field"] == "target_lang"
    assert t["batch_size"] == cfg.preset.max_cuts and t["batch_duration"] == cfg.preset.batch_duration
    assert out["validation_ds"]["manifest_filepath"] == "dev.json" and out["validation_ds"]["prompt_dictionary"]["ta"] == 39
    assert out["optim"]["sched"] == {"name": "CosineAnnealing", "warmup_ratio": cfg.optim.sched.warmup_ratio, "warmup_steps": None,
                                     "min_lr": pytest.approx(cfg.optim.lr * 0.1), "max_steps": cfg.train.max_steps}
    for k in ("encoder", "decoder", "joint", "aux_ctc", "loss", "tokenizer", "decoding", "model_defaults"):
        assert out[k] == rel[k]
    assert out["spec_augment"]["time_masks"] == 10 and out["spec_augment"]["_target_"]


def test_model_overrides_cannot_touch_architecture_or_loss(tmp_path):
    cfg = cfg_for(tmp_path, "heads_only", "quickstart_48gb", "model_overrides={loss: {warprnnt_numba_kwargs: {fastemit_lambda: 0}}}")
    with pytest.raises(ModelValidationError, match="model_overrides"):
        RC.derive_train_cfg(rt_config(), cfg)
    ok = cfg_for(tmp_path, "heads_only", "quickstart_48gb", "model_overrides={train_ds: {num_workers: 1}}")
    assert RC.derive_train_cfg(rt_config(), ok)["train_ds"]["num_workers"] == 1


def test_prepare_run_realtime_dry(tmp_path):
    from indic_transcribe_finetune import run_manifest as rm
    from indic_transcribe_finetune.train.prepare import prepare_run
    cfg = cfg_for(tmp_path, "adapter_lang_gated", "quickstart_24gb", "data.gate.override_unverified=true")
    ctx = prepare_run(cfg, str(make_rt_nemo(tmp_path / "rt.nemo")), world_size=1)
    st = rm.read(ctx.run_dir)
    assert st["base_model_family"] == "realtime" and st["regime"] == "adapter_lang_gated"
    assert {"data_gate_unverified", "model_unverified"} <= set(st["flags"])
    assert ctx.model_cfg["train_ds"]["manifest_filepath"] == "train.json" and (ctx.run_dir / "model_config.derived.yaml").is_file()


# ---------------------------------------------------------------- regimes on a fake parameter inventory
@pytest.mark.parametrize("regime,layers,modules", [
    ("adapter_linear", [], ["encoder"]),
    ("adapter_lang_gated", [], ["ctc_decoder", "decoder", "encoder", "joint"]),
    ("heads_only", [], ["ctc_decoder", "decoder", "joint"]),
    ("encoder_top_n", [20, 21, 22, 23], ["ctc_decoder", "decoder", "encoder", "joint", "prompt_kernel"]),
    ("full_ft", list(range(24)), None),
])
def test_regime_trains_exactly_what_it_says(tmp_path, regime, layers, modules):
    cfg = cfg_for(tmp_path, regime, "quickstart_80gb")
    ps = fake_params()
    rep = apply_regime(ps, RG.expand_regime(cfg.regime, 24, cfg.realtime.encoder_top_n))
    st = RG.check_structure(ps, regime, 24, cfg.realtime.encoder_top_n)
    assert st["trainable_encoder_layers"] == layers and (modules is None or st["trainable_modules"] == modules)
    d = dict(ps)
    if regime == "adapter_lang_gated":
        assert d["joint.joint_net.2.weight"].requires_grad and not d["joint.pred.weight"].requires_grad
        assert not d["decoder.prediction.dec_rnn.w"].requires_grad and not d["prompt_kernel.0.weight"].requires_grad
    if regime == "heads_only":
        assert not d["prompt_kernel.0.weight"].requires_grad and d["decoder.prediction.dec_rnn.w"].requires_grad
    assert 0 < rep.fraction <= 1


def test_top_n_expansion_and_structure_violation(tmp_path):
    cfg = cfg_for(tmp_path, "encoder_top_n", "quickstart_80gb", "realtime.encoder_top_n=2")
    reg = RG.expand_regime(cfg.regime, 24, 2)
    assert reg.trainable[0] == r"^encoder\.layers\.(22|23)\." and "{" not in "".join(reg.trainable)
    ps = fake_params()
    apply_regime(ps, reg)
    with pytest.raises(ConfigError, match="trainable encoder layers"):
        RG.check_structure(ps, "encoder_top_n", 24, 4)
    with pytest.raises(ConfigError):
        RG.top_layer_indices(24, 25)
    ps = fake_params()
    apply_regime(ps, RG.expand_regime(cfg_for(tmp_path, "adapter_linear").regime, 24, 4))
    dict(ps)["joint.enc.weight"].requires_grad = True
    with pytest.raises(ConfigError):
        RG.check_structure(ps, "adapter_linear", 24, 4)


def test_protected_rows():
    ids = RG.protected_language_ids(["hi", "ta"])
    assert len(ids) == 25 and R.LANGUAGES.index("hi") not in ids
    rows = RG.protected_rows(ids)
    assert len(rows) == 25 * 256 and 6912 not in rows and R.LANGUAGES.index("hi") * 256 not in rows
    assert RG.protected_rows(ids, include_blank=True)[-1] == 6912
    with pytest.raises(ConfigError):
        RG.protected_language_ids(["zz"])


def test_validation_plan_names_carry_the_lookahead():
    assert validation_plan("d/dev.json", [47, 0]) == [("dev_k47", 47), ("dev_k0", 0)]
    plan = validation_plan(["a/dev.json", "b/dev.json"], [47, 0])
    assert [n for n, _ in plan] == ["dev0_k47", "dev1_k47", "dev0_k0", "dev1_k0"] and len({n for n, _ in plan}) == 4


def test_monitored_metric_responds_to_the_small_lookahead():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from indic_transcribe_finetune.train.run import make_macro_wer_callback

    class T:
        callback_metrics = {}
    cb = make_macro_wer_callback()
    vals = []
    for k0 in (0.20, 0.40):
        T.callback_metrics = {"dev_k47_val_wer": torch.tensor(0.10), "dev_k0_val_wer": torch.tensor(k0), "val_wer": torch.tensor(0.10)}
        cb.on_validation_end(T, None)
        vals.append(float(T.callback_metrics["val_wer_avg"]))
    assert vals == [pytest.approx(0.15), pytest.approx(0.25)]


# ---------------------------------------------------------------- lookahead sampler
class FakeEncoder:
    def __init__(self):
        self.training, self.att_context_probs, self.att_context_size = True, None, [96, 47]

    def set_default_att_context_size(self, c):
        self.att_context_size = list(c)


def test_sampler_applies_in_both_modes_and_counts_what_was_applied():
    enc, s = FakeEncoder(), RG.LookaheadSampler(R.ATT_CONTEXT_SIZES, seed=7)
    seen = []
    for step in range(700):
        enc.training = step % 2 == 0                      # eval mode half of the time (what freeze() causes)
        i = s.apply(enc)
        assert enc.att_context_size == list(R.ATT_CONTEXT_SIZES[i]) and enc.att_context_probs[i] == 1.0 and sum(enc.att_context_probs) == 1.0
        seen.append(i)
    summ = s.summary()
    assert summ["counts"] == [seen.count(i) for i in range(7)] and sum(summ["counts"]) == 700
    assert summ["batches_with_encoder_in_eval_mode"] == 350
    assert min(summ["counts"]) > 60 and max(summ["counts"]) < 140            # uniform null: 100 each
    s.restore(enc, None)
    assert enc.att_context_size == [96, 47] and enc.att_context_probs is None
    assert RG.LookaheadSampler(R.ATT_CONTEXT_SIZES, seed=7).draw() == seen[0]


def test_sampler_respects_probs_and_detects_an_encoder_that_ignores_it():
    s = RG.LookaheadSampler(R.ATT_CONTEXT_SIZES, probs=[0, 0, 0, 0, 0, 0, 1], seed=1)
    enc = FakeEncoder()
    assert {s.apply(enc) for _ in range(20)} == {6}
    enc.set_default_att_context_size = lambda c: None
    enc.att_context_size = [96, 47]
    with pytest.raises(RuntimeError, match="did not take"):
        s.apply(enc)
    with pytest.raises(ConfigError):
        RG.LookaheadSampler(R.ATT_CONTEXT_SIZES, probs=[1.0])


# ---------------------------------------------------------------- tiny torch model: gate + row guard = other languages unchanged
def tiny_model(torch, d=4):
    nn = torch.nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x):
            return self.lin(x)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([Layer(), Layer()])
            self.ctc_decoder = nn.Module()
            self.ctc_decoder._active_language_ids = None
            self._full_joint_out = nn.Linear(d, 6913)
            self._full_ctc_conv = nn.Conv1d(d, 6913, 1)
            self._full_pred_embed = nn.Embedding(6913, d)
            self.cfg = OmegaConf.create({"encoder": {"d_model": d}})
            self._active_inference_lang = None

        def forward(self, x, ids):
            self.ctc_decoder._active_language_ids = ids
            try:
                h = x
                for layer in self.encoder.layers:
                    h = layer(h)
            finally:
                self.ctc_decoder._active_language_ids = None
            idx = torch.cat([ids[:, None] * 256 + torch.arange(256)[None], torch.full((len(ids), 1), 6912)], 1)
            out = []
            for lin_w, lin_b in ((self._full_joint_out.weight, self._full_joint_out.bias),
                                 (self._full_ctc_conv.weight[:, :, 0], self._full_ctc_conv.bias)):
                out.append(torch.einsum("btd,bkd->btk", h, lin_w[idx]) + lin_b[idx][:, None])
            return h, out[0], out[1] + self._full_pred_embed.weight[idx].sum(-1)[:, None]

    torch.manual_seed(0)
    return Tiny()


def _train(torch, model, guard, steps=5):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.05, weight_decay=0.1)
    hi, ta = R.LANGUAGES.index("hi"), R.LANGUAGES.index("ta")
    x = torch.randn(4, 3, 4)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        _, j, c = model(x, torch.tensor([hi, hi, hi, ta][:4]) if guard is None else torch.tensor([hi, hi, hi, hi]))
        (j.logsumexp(-1).mean() + c[..., 3].mean()).backward()
        opt.step()
        if guard is not None:
            guard.restore()
    model.eval()


def test_gated_regime_leaves_other_languages_bit_identical_and_ungated_does_not():
    torch = pytest.importorskip("torch")
    from indic_transcribe_finetune.models import itf_adapters
    x = torch.randn(3, 5, 4, generator=torch.Generator().manual_seed(1))
    probe = {l: torch.tensor([R.LANGUAGES.index(l)] * 3) for l in ("hi", "ta", "en")}
    mixed = torch.tensor([R.LANGUAGES.index(l) for l in ("ta", "hi", "en")])
    results = {}
    for gated in (True, False):
        m = tiny_model(torch)
        spec = {"dim": 2, "norm": "pre", "dropout": 0.0, "locations": ["encoder"], **({"gate_languages": ["hi"]} if gated else {})}
        assert itf_adapters.inject(m, spec) == 2
        m.eval()
        with torch.no_grad():
            before = {l: m(x, ids) for l, ids in probe.items()}
            before_mixed = m(x, mixed)
        for n, p in m.named_parameters():
            p.requires_grad = ".adapter_layer." in n or n.startswith("_full_")
        guard = RG.LanguageRowGuard(m, RG.protected_language_ids(["hi"]), include_blank=True) if gated else None
        _train(torch, m, guard)
        with torch.no_grad():
            after = {l: m(x, ids) for l, ids in probe.items()}
            after_mixed = m(x, mixed)
        same = {l: all(torch.equal(a, b) for a, b in zip(before[l], after[l])) for l in probe}
        results[gated] = same
        if gated:
            assert guard.max_drift() == 0.0 and guard.n_rows == 5 * (26 * 256 + 1)
            for a, b in zip(before_mixed, after_mixed):          # row-wise inside ONE mixed batch
                assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2]) and not torch.equal(a[1], b[1])
    assert results[True] == {"hi": False, "ta": True, "en": True}            # target changed, others bit-identical
    assert results[False] == {"hi": False, "ta": False, "en": False}         # null: without gate + guard everything moves


def test_gate_fails_closed_without_language_context_and_follows_a_slice():
    torch = pytest.importorskip("torch")
    from indic_transcribe_finetune.models import itf_adapters
    from indic_transcribe_finetune.realtime import gated
    m = tiny_model(torch)
    itf_adapters.inject(m, {"dim": 2, "norm": "pre", "dropout": 0.0, "locations": ["encoder"], "gate_languages": ["hi", "ta"]})
    layer = m.encoder.layers[0]
    with pytest.raises(RuntimeError, match="language context"):
        layer(torch.zeros(2, 3, 4))
    m.ctc_decoder._active_language_ids = torch.tensor([1, 2, 3])
    with pytest.raises(RuntimeError, match="3 entries for a batch of 2"):
        layer(torch.zeros(2, 3, 4))
    m.ctc_decoder._active_language_ids = None
    m._active_inference_lang = "ta"
    assert gated.current_language_ids(m, 2, "cpu").tolist() == [R.LANGUAGES.index("ta")] * 2
    assert layer.__dict__["_itf_gate"][0].mask(2, "cpu").tolist() == [True, True]
    out = layer((torch.zeros(2, 3, 4), "cache")) if False else layer(torch.zeros(2, 3, 4))
    assert out.shape == (2, 3, 4)
    with pytest.raises(ValueError):
        gated.block_ids(["zz"])


def test_row_guard_restores_weight_decay_drift_and_is_needed():
    torch = pytest.importorskip("torch")
    m = tiny_model(torch)
    guard = RG.LanguageRowGuard(m, RG.protected_language_ids(["hi"]))
    assert not guard.include_blank and guard.n_rows == 5 * 26 * 256
    opt = torch.optim.AdamW(m.parameters(), lr=0.1, weight_decay=0.5)
    hi = R.LANGUAGES.index("hi")
    w0 = m._full_joint_out.weight.detach().clone()
    for _ in range(3):
        opt.zero_grad()
        m(torch.randn(2, 3, 4), torch.tensor([hi, hi]))[1].sum().backward()
        opt.step()
    assert guard.max_drift() > 0                           # rows that got NO gradient still moved: the reason for the guard
    guard.restore()
    w1 = m._full_joint_out.weight.detach()
    assert guard.max_drift() == 0.0 and torch.equal(w1[: hi * 256], w0[: hi * 256]) and torch.equal(w1[(hi + 1) * 256: 6912], w0[(hi + 1) * 256: 6912])
    assert not torch.equal(w1[hi * 256:(hi + 1) * 256], w0[hi * 256:(hi + 1) * 256]) and not torch.equal(w1[6912], w0[6912])


def test_frozen_fingerprint_sees_weight_decay_on_a_shared_tensor_and_not_guarded_training():
    torch = pytest.importorskip("torch")
    m = tiny_model(torch)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("_full_")
    guard = RG.LanguageRowGuard(m, RG.protected_language_ids(["hi"]), include_blank=True)
    fp0 = RG.frozen_fingerprint(m, guard)
    assert any(k.startswith("rows:") for k in fp0) and "encoder.layers.0.lin.weight" in fp0
    _train(torch, m, guard, steps=3)
    assert RG.frozen_fingerprint(m, guard) == fp0                       # target rows trained, nothing fingerprinted moved
    with torch.no_grad():
        m._full_joint_out.weight[0, 0] += 1e-4                          # an unguarded drift of another language's row
    assert RG.frozen_fingerprint(m, guard) != fp0


# ---- full_ft: the training recipe that produced the released model (not a tuned optimum) -------------------------------

def noam_lr(step, peak_cfg_lr, d_model, warmup, min_lr):
    """NeMo NoamAnnealing, copied from its source as an independent oracle."""
    step = max(1, step)
    mult = d_model ** -0.5 * (min(step ** -0.5, step * warmup ** -1.5) if warmup > 0 else step ** -0.5)
    out = peak_cfg_lr * mult
    return max(out, min_lr) if step > warmup else out


@pytest.mark.parametrize("tier", ["low", "mid", "high"])
@pytest.mark.parametrize("preset", ["quickstart_24gb", "quickstart_48gb", "quickstart_80gb"])
def test_realtime_full_ft_recipe_values(tmp_path, tier, preset):
    cfg = load_config("realtime", "full_ft", preset, recipe=tier, sets=rt_sets(tmp_path))
    o = cfg.optim
    assert o.name == "adamw" and list(o.betas) == [0.9, 0.98] and o.weight_decay == pytest.approx(1e-3) and o.grad_clip == 0.5
    assert o.lr == pytest.approx(1.5e-4) and cfg.recipe.calibrated is False
    assert o.sched.name == "NoamAnnealing" and o.sched.warmup_ratio == 0.5 and o.sched.min_lr == pytest.approx(1e-6)
    assert cfg.preset.precision == "bf16-mixed" and list(cfg.regime.trainable) == [".*"]
    validate(cfg)


def test_realtime_loss_settings_are_the_release_values():
    assert R.FASTEMIT_LAMBDA == 0.005 and R.CTC_LOSS_WEIGHT == 0.3
    assert [list(c) for c in R.ATT_CONTEXT_SIZES] == [[96, k] for k in (47, 23, 15, 7, 3, 1, 0)]


def test_realtime_noam_schedule_peaks_at_half_of_max_steps_and_decays_inverse_sqrt(tmp_path):
    cfg = load_config("realtime", "full_ft", "quickstart_80gb", sets=rt_sets(tmp_path, "train.max_steps=8000"))
    ov = RC.compute_model_overrides(cfg, rt_config())["optim"]
    s = ov["sched"]
    assert s["name"] == "NoamAnnealing" and s["warmup_steps"] == 4000 and s["warmup_ratio"] is None and s["d_model"] == 1024
    assert s["min_lr"] == pytest.approx(1e-6) and s["max_steps"] == 8000
    cur = [noam_lr(t, ov["lr"], 1024, 4000, 1e-6) for t in range(0, 8001)]
    assert max(cur) == pytest.approx(1.5e-4, rel=1e-12) and cur.index(max(cur)) == 4000          # peak = 1.5e-4 at 50%
    assert cur[1] < cur[2000] < cur[3999] < cur[4000]                                                # linear warmup
    assert cur[2000] == pytest.approx(1.5e-4 * 2000 / 4000, rel=1e-9)
    for t in (4001, 5000, 8000):
        assert cur[t] == pytest.approx(1.5e-4 * (4000 / t) ** 0.5, rel=1e-9)                       # inverse square root
    assert cur[8000] > 1e-6


def test_realtime_noam_floor_is_min_lr(tmp_path):
    cfg = load_config("realtime", "full_ft", "quickstart_80gb", sets=rt_sets(tmp_path, "train.max_steps=100", "optim.lr=2e-6"))
    ov = RC.compute_model_overrides(cfg, rt_config())["optim"]
    assert noam_lr(100, ov["lr"], 1024, 50, 1e-6) == pytest.approx(2e-6 * 0.5 ** 0.5)       # still above the floor
    assert noam_lr(10_000, ov["lr"], 1024, 50, 1e-6) == 1e-6


def test_realtime_noam_needs_max_steps_and_other_regimes_stay_cosine(tmp_path):
    cfg = load_config("realtime", "full_ft", "quickstart_80gb", sets=rt_sets(tmp_path, "train.max_steps=null", "train.max_epochs=3"))
    with pytest.raises(ConfigError, match="max_steps"):
        RC.compute_model_overrides(cfg, rt_config())
    other = load_config("realtime", "heads_only", "quickstart_48gb", sets=rt_sets(tmp_path))
    assert other.optim.sched.name == "CosineAnnealing" and other.optim.grad_clip == 0.5 and other.optim.weight_decay == pytest.approx(1e-3)
    assert other.optim.lr == pytest.approx(1e-5)


def test_realtime_clip_is_passed_to_the_trainer(tmp_path):
    from indic_transcribe_finetune.train.run import trainer_kwargs
    assert trainer_kwargs(cfg_for(tmp_path, "full_ft", "quickstart_80gb"))["gradient_clip_val"] == 0.5
    assert trainer_kwargs(cfg_for(tmp_path, "full_ft", "quickstart_80gb", "optim.grad_clip=0"))["gradient_clip_val"] is None


def test_realtime_noam_peak_below_the_floor_keeps_the_rate_at_most_the_peak(tmp_path):
    cfg = load_config("realtime", "full_ft", "quickstart_80gb", sets=rt_sets(tmp_path, "train.max_steps=100", "optim.lr=1e-12"))
    ov = RC.compute_model_overrides(cfg, rt_config())["optim"]
    assert ov["sched"]["min_lr"] == pytest.approx(1e-12)
    assert max(noam_lr(t, ov["lr"], 1024, 50, ov["sched"]["min_lr"]) for t in range(0, 20_000)) == pytest.approx(1e-12)


def test_realtime_recipe_files_label_full_ft_as_the_release_recipe():
    from indic_transcribe_finetune.config.resolve import _cfg_dir
    root = _cfg_dir() / "realtime"
    for f in [root / "regime" / "full_ft.yaml"] + [root / "recipe" / f"{t}.yaml" for t in ("low", "mid", "high")]:
        text = f.read_text()
        assert "not a tuned optimum" in text and "recipe that produced the released model" in text and "calibrated: false" in text, f
        if f.parent.name == "recipe":
            assert "inferred starting values, not measured" in text, f
