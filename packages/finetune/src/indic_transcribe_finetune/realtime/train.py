"""Realtime training: restore through the overlay, apply a regime, keep training streaming-consistent.

All NeMo / torch / Lightning imports are lazy. Called from ``train.run.build_model`` when the base family is realtime.
"""
from __future__ import annotations

from omegaconf import OmegaConf, open_dict

from .. import run_manifest as rm
from ..errors import ModelValidationError
from ..models.freezing import apply_regime
from . import registry as R
from .config import att_context_probs
from .regimes import LanguageRowGuard, LookaheadSampler, check_structure, expand_regime, make_callbacks, protected_language_ids


def restore(path: str, trainer=None, strict: bool = True, map_location="cpu"):
    """Restore a Realtime .nemo (the overlay must already be installed: ``compat.plugin.apply``)."""
    from nemo.collections.asr.models import ASRModel
    model = ASRModel.restore_from(str(path), trainer=trainer, strict=strict, map_location=map_location)
    problems = live_model_problems(model)
    if problems:
        raise ModelValidationError("restored model is not the Realtime architecture this toolkit supports: " + "; ".join(problems))
    return model


def live_model_problems(model) -> list[str]:
    """Checks on the INSTANTIATED model (the config checks in identity.py cannot see what NeMo actually built)."""
    p = []
    if not getattr(model, "multisoftmax", False):
        p.append("model.multisoftmax is false (was the overlay installed before restore_from?)")
        return p
    if not hasattr(model, "clear_inference_state"):
        p.append("model class lacks clear_inference_state: an older overlay is installed")
    if tuple(model.tokenizer.langs) != R.LANGUAGES:
        p.append(f"tokenizer language order {list(model.tokenizer.langs)} != {list(R.LANGUAGES)}")
    if (model.vocab_per_lang, model.num_langs) != (R.VOCAB_PER_LANG, R.NUM_LANGS):
        p.append(f"vocab_per_lang/num_langs {model.vocab_per_lang}/{model.num_langs} != {R.VOCAB_PER_LANG}/{R.NUM_LANGS}")
    acs = [list(c) for c in model.encoder.att_context_size_all]
    if acs != [list(c) for c in R.ATT_CONTEXT_SIZES]:
        p.append(f"encoder.att_context_size_all {acs} != {[list(c) for c in R.ATT_CONTEXT_SIZES]}")
    fe = getattr(getattr(model.loss, "_loss", None), "fastemit_lambda", None)
    if fe != R.FASTEMIT_LAMBDA:
        p.append(f"RNNT loss fastemit_lambda {fe!r} != {R.FASTEMIT_LAMBDA}")
    if float(model.ctc_loss_weight) != R.CTC_LOSS_WEIGHT:
        p.append(f"ctc_loss_weight {model.ctc_loss_weight!r} != {R.CTC_LOSS_WEIGHT}")
    if model.cfg.decoding.greedy.get("use_cuda_graph_decoder", None) is not False:
        p.append("decoding.greedy.use_cuda_graph_decoder is not false")
    return p


def set_spec_augment(model, spec: dict) -> bool:
    """Rebuild ``model.spec_augmentation`` when the run config asks for other mask settings than the model has."""
    cur = OmegaConf.to_container(model.cfg.spec_augment, resolve=True)
    want = {**cur, **spec}
    if want == cur:
        return False
    with open_dict(model.cfg):
        model.cfg.spec_augment = OmegaConf.create(want)
    model.spec_augmentation = model.from_config_dict(model.cfg.spec_augment)
    return True


def validation_plan(manifests, lookaheads) -> list[tuple[str, int]]:
    """(loader name, lookahead) for every validation manifest at every lookahead; names are unique and end in
    ``_k<lookahead>`` so the per-loader metric keys (``<name>_val_wer``) identify the operating point."""
    from pathlib import Path
    manifests = [manifests] if isinstance(manifests, str) else list(manifests)
    stems = [Path(str(m)).stem for m in manifests]
    names = [s if stems.count(s) == 1 else f"{s}{i}" for i, s in enumerate(stems)]
    return [(f"{n}_k{int(k)}", int(k)) for k in lookaheads for n in names]


def setup_validation(model, val_cfg, lookaheads) -> list[tuple[str, int]]:
    """One validation dataloader per (manifest, lookahead). Checkpoint selection then sees every listed lookahead:
    with more than one loader NeMo logs ``<name>_val_wer`` per loader and ``val_wer_avg`` is their mean."""
    cfg = OmegaConf.to_container(val_cfg, resolve=True)
    manifests = cfg["manifest_filepath"]
    manifests = [manifests] if isinstance(manifests, str) else list(manifests)
    plan = validation_plan(manifests, lookaheads)
    loaders = []
    for i, (name, k) in enumerate(plan):
        one = OmegaConf.create({**cfg, "manifest_filepath": manifests[i % len(manifests)]})
        loaders.append(model._setup_dataloader_from_config(config=one))
    with open_dict(model.cfg):
        model.cfg.validation_ds = OmegaConf.create(cfg)
    model._validation_dl = loaders
    model._validation_names = [n + "_" for n, _ in plan]      # NeMo logs <name> + "val_wer": the underscore is ours to add
    model._val_dl_idx = 0
    return plan


def make_validation_callback(lookaheads_by_loader):
    """Sets the encoder's attention context for each validation loader and restores the default afterwards."""
    import lightning.pytorch as pl

    class ValidationLookahead(pl.Callback):
        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            k = lookaheads_by_loader[dataloader_idx]
            if list(pl_module.encoder.att_context_size) != [R.LEFT_CONTEXT, k]:
                pl_module.encoder.set_default_att_context_size([R.LEFT_CONTEXT, k])

        def on_validation_end(self, trainer, pl_module):
            pl_module.encoder.set_default_att_context_size(list(R.ATT_CONTEXT_SIZES[0]))

    return ValidationLookahead()


def build_model(ctx, trainer):
    from ..train.run import add_adapters, pin_batchnorm

    cfg = ctx.cfg
    model = restore(ctx.model_info.path, trainer=trainer, strict=bool(cfg.base_model.strict))
    print(f"restored {type(model).__name__} strictly: {len(model.state_dict())} tensors, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters (aliases of the full-vocabulary layers counted once)")
    gated = cfg.regime.name == "adapter_lang_gated"
    if cfg.adapter.enabled:
        acfg = OmegaConf.create({**OmegaConf.to_container(cfg.adapter, resolve=True),
                                 **({"gate_languages": list(cfg.data.languages)} if gated else {})})
        add_adapters(model, acfg)
    n_layers = len(model.encoder.layers)
    regime = expand_regime(cfg.regime, n_layers, int(cfg.realtime.encoder_top_n))
    if gated and not cfg.realtime.train_target_rows:
        regime.trainable = [p for p in regime.trainable if "adapter_layer" in p]
    report = apply_regime(model.named_parameters(), regime)
    structure = check_structure(model.named_parameters(), cfg.regime.name, n_layers, int(cfg.realtime.encoder_top_n))
    report.write(ctx.run_dir / rm.FILES["params"])
    print(report.text())
    print(f"trainable encoder layers: {structure['trainable_encoder_layers'] or 'none'}; modules: {structure['trainable_modules']}")
    # the shared rule (train.batchnorm_stats): the released realtime model has no BatchNorm (its conformer convolutions use
    # LayerNorm), so this pins 0 modules today; it keeps any BatchNorm a future model or adapter brings frozen too
    mode = cfg.train.batchnorm_stats
    pinned = pin_batchnorm(model, all_modules=mode == "frozen")
    print(f"pinned {pinned} BatchNorm modules to eval (train.batchnorm_stats={mode})")
    rm.update(ctx.run_dir, parameter_report={k: getattr(report, k) for k in ("total", "trainable", "fraction")},
              batchnorm={"stats": mode, "pinned": pinned})
    d = OmegaConf.create(ctx.model_cfg)
    if set_spec_augment(model, OmegaConf.to_container(d.spec_augment, resolve=True)):
        print(f"SpecAugment rebuilt from the run config: {OmegaConf.to_container(model.cfg.spec_augment)}")
    model.setup_training_data(d.train_ds)
    val_plan = setup_validation(model, d.validation_ds, [int(k) for k in cfg.realtime.validation_lookaheads])
    print(f"validation loaders (manifest x lookahead): {[n for n, _ in val_plan]}; monitored: {cfg.train.monitor}")
    model.setup_optimization(d.optim)
    guard = None
    if gated or cfg.realtime.protect_unseen_language_rows:
        guard = LanguageRowGuard(model, protected_language_ids(cfg.data.languages), include_blank=gated)
        print(f"row guard: {guard.n_rows:,} output rows of {len(guard.lang_ids)} languages absent from data.languages are restored "
              "after every optimizer step" if guard.items else "row guard: no trainable full-vocabulary layer in this regime")
    rank = int(getattr(trainer, "global_rank", 0) or 0)
    sampler = LookaheadSampler(model.encoder.att_context_size_all, att_context_probs(cfg), seed=int(cfg.run.seed) * 1000 + rank)
    trainer.callbacks.extend(make_callbacks(model, sampler, guard, ctx.run_dir, isolating=gated))
    trainer.callbacks.append(make_validation_callback([k for _, k in val_plan]))
    import lightning.pytorch as pl
    trainer.callbacks.sort(key=lambda c: isinstance(c, pl.callbacks.ModelCheckpoint))   # ModelCheckpoint stays last
    return model
