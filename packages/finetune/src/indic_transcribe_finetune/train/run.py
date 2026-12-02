"""Training entry point wrapping NeMo ``speech_to_text_aed.py`` semantics.

Semantics kept from the lab script: init from a released .nemo (weights restored, tokenizer
embedded), lhotse dataloading, exp_manager checkpointing/resume, ``val_wer_avg`` macro callback
sorted so ModelCheckpoint runs last, Lightning reading the launcher's env (torchrun or Slurm).
All NeMo / torch / lightning imports are lazy: only this module's ``main`` needs them.

NEEDS NeMo/GPU verification: see tests/nemo and tests/gpu.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .. import run_manifest as rm
from ..config.resolve import load_config
from ..models.freezing import apply_regime
from .prepare import RunContext, prepare_run, write_contract_manifest


def make_macro_wer_callback():
    """Callback publishing ``val_wer_avg`` = mean of per-loader ``<name>_val_wer`` (lab behaviour)."""
    import lightning.pytorch as pl

    class MacroAvgWER(pl.Callback):
        def on_validation_end(self, trainer, pl_module):
            cm = trainer.callback_metrics
            vals = [float(v) for k, v in cm.items() if k.endswith("_val_wer")]   # one per named loader
            if not vals and "val_wer" in cm:                                     # single validation loader
                vals = [float(cm["val_wer"])]
            if vals:
                import torch   # self.log() is illegal in on_validation_end; ModelCheckpoint reads callback_metrics
                trainer.callback_metrics["val_wer_avg"] = torch.tensor(sum(vals) / len(vals))

    return MacroAvgWER()


def checkpoint_filename(run_name: str, monitor: str) -> str:
    """ModelCheckpoint template -> ``<run>--<monitor>=0.2983-epoch=0-step=120.ckpt`` (Lightning fills the braces)."""
    return f"{run_name}--{{{monitor}:.4f}}-{{epoch}}-{{step}}"


def trainer_kwargs(cfg) -> dict:
    """Arguments of ``pl.Trainer`` (kept apart from the Lightning import so they are testable on CPU).

    ``check_val_every_n_epoch=None`` makes an integer ``val_check_interval`` count training batches across epochs.
    With Lightning's default (1) the interval counts batches inside one epoch, and an epoch shorter than the interval
    (small data: one hour of audio is about 90 batches of 40 s) means no validation at all, hence no checkpoint, for
    the whole run. A fractional interval (a share of one epoch) keeps Lightning's per-epoch meaning."""
    t = cfg.trainer
    interval = cfg.train.val_check_interval
    extra = {}
    if cfg.data.tarred.get("tarred_audio_filepaths") is not None:
        # NeMo-tar via data.tarred (is_tarred: true): NeMo's setup_training_data calls len() on the lhotse iterable dataset
        # (TypeError: 'IterableDatasetWrapper' has no len()) unless limit_train_batches is an int. The stream is infinite,
        # so one "epoch" is the whole run; validation counts batches across epochs (check_val_every_n_epoch=None).
        extra["limit_train_batches"] = max(1, int(cfg.train.max_steps or 0)) * int(cfg.preset.accum_grad_batches)
    return extra | dict(
        devices=t.devices, num_nodes=t.num_nodes, accelerator=t.accelerator, strategy=t.strategy,
        precision=cfg.preset.precision, max_steps=cfg.train.max_steps or -1,
        max_epochs=cfg.train.max_epochs or -1, accumulate_grad_batches=cfg.preset.accum_grad_batches,
        gradient_clip_val=(float(cfg.optim.grad_clip) if cfg.optim.grad_clip else None), val_check_interval=interval,
        check_val_every_n_epoch=None if isinstance(interval, int) and not isinstance(interval, bool) else 1,
        log_every_n_steps=t.log_every_n_steps, enable_checkpointing=False, logger=False,
        use_distributed_sampler=False)


def save_in_place(checkpoint, path, saver) -> None:
    """Write ``checkpoint`` next to its destination and rename it into place.

    Lightning's default serialises the whole checkpoint into memory, then writes it to a temporary file in ``$TMPDIR``
    and moves that to the checkpoint directory. For this model that is about 4.5 GB of RAM plus 4.5 GB of ``$TMPDIR``
    per save (``/tmp`` is often a RAM-backed tmpfs), and across filesystems the move is a second full copy that is
    not atomic. Here the file is streamed to ``<name>.<random>.tmp`` in the destination directory and renamed, so a
    reader never sees a partial ``.ckpt`` and nothing is staged elsewhere."""
    import os
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        saver(checkpoint, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def make_checkpoint_io():
    import torch
    from lightning.pytorch.plugins.io import TorchCheckpointIO

    class InPlaceCheckpointIO(TorchCheckpointIO):
        def save_checkpoint(self, checkpoint, path, storage_options=None):
            if storage_options is not None or "://" in str(path):      # async / remote saves keep Lightning's path
                return super().save_checkpoint(checkpoint, path, storage_options=storage_options)
            save_in_place(checkpoint, path, torch.save)

    return InPlaceCheckpointIO()


def clean_stale_checkpoint_tmp(run_dir: Path) -> int:
    """Remove ``*.ckpt.<random>.tmp`` files a killed save left behind (rank zero, at start)."""
    n = 0
    for p in (run_dir / rm.FILES["checkpoints"]).glob("*.ckpt.*.tmp"):
        p.unlink(missing_ok=True)
        n += 1
    return n


def build_trainer(ctx: RunContext):
    import lightning.pytorch as pl
    from nemo.utils.exp_manager import exp_manager

    cfg = ctx.cfg
    trainer = pl.Trainer(**trainer_kwargs(cfg), plugins=[make_checkpoint_io()])
    exp = OmegaConf.create({
        "explicit_log_dir": str(ctx.run_dir), "exp_dir": None, "name": cfg.run.name, "version": "",
        "create_wandb_logger": bool(cfg.logging.wandb.enabled),
        "wandb_logger_kwargs": {"project": cfg.logging.wandb.project, "entity": cfg.logging.wandb.entity},
        "resume_if_exists": cfg.run.resume != "never", "resume_ignore_no_checkpoint": True,
        # NeMo's default name is "<name>--{monitor:.4f}-{epoch}": no step, so nothing downstream (run manifest,
        # `itf average --min-step-separation`) could tell checkpoints apart by step
        "checkpoint_callback_params": {"dirpath": str(ctx.run_dir / "checkpoints"), "monitor": cfg.train.monitor,
                                      "filename": checkpoint_filename(cfg.run.name, cfg.train.monitor),
                                      "mode": cfg.train.monitor_mode, "save_top_k": cfg.train.save_top_k,
                                      "always_save_nemo": False, "save_last": True},
        "max_time_per_run": None,
    })
    if rm.is_rank_zero():
        clean_stale_checkpoint_tmp(ctx.run_dir)
    keep = snapshot_run_dir(ctx.run_dir) if rm.is_rank_zero() else None
    exp_manager(trainer, exp)
    if keep is not None:
        restore_run_dir(ctx, keep)
    # lab behaviour: ModelCheckpoint must run after the callback that publishes val_wer_avg
    trainer.callbacks.append(make_macro_wer_callback())
    if cfg.train.monitor == "val_macro_wer":   # macro over (language, mode) validation loaders named <lang>-<mode>
        from ..guards.selection import make_selection_callback
        base = cfg.train.get("baseline_cell_wer")
        trainer.callbacks.append(make_selection_callback(OmegaConf.to_container(base) if base else None))
    trainer.callbacks.sort(key=lambda c: isinstance(c, pl.callbacks.ModelCheckpoint))   # NeMoModelCheckpoint subclasses it
    return trainer


def snapshot_run_dir(run_dir: Path) -> dict:
    """What must survive ``exp_manager``: on global rank zero it moves every file at the top of the log dir (run
    state, resolved config, the launcher itself) into a new ``run_N/`` at each start, fresh or resumed."""
    sf = run_dir / rm.FILES["state"]
    return {"state": rm.read(run_dir) if sf.is_file() else None,
            "run_dirs": {p.name for p in run_dir.glob("run_*") if p.is_dir()}}


def restore_run_dir(ctx: RunContext, keep: dict) -> None:
    """Re-write the run files with the state they had (status, created_at, parameter report, contract result) and
    put the launcher back, so `bash train.sh` / `sbatch train.sbatch` still resumes the run from the same path."""
    import shutil

    from .prepare import write_run_files
    d = ctx.run_dir
    if not (d / rm.FILES["state"]).is_file():
        write_run_files(ctx, ctx.gate, ctx.world_size, ctx.data_source, prev=keep["state"] or {})
    for moved in sorted(p for p in d.glob("run_*") if p.is_dir() and p.name not in keep["run_dirs"]):
        for name in rm.LAUNCHERS + (rm.FILES["manifest"],):
            if (moved / name).is_file() and not (d / name).exists():
                shutil.copy2(moved / name, d / name)


def build_model(ctx: RunContext, trainer):
    if ctx.cfg.base_model.family == "realtime":
        from ..realtime.train import build_model as build_realtime
        return build_realtime(ctx, trainer)
    from nemo.collections.asr.models import EncDecMultiTaskModel

    from ..compat.patches import set_max_token_len

    cfg = ctx.cfg
    model = EncDecMultiTaskModel.restore_from(ctx.model_info.path, trainer=trainer,
                                              strict=bool(cfg.base_model.strict))
    set_max_token_len(model)
    if cfg.adapter.enabled:
        add_adapters(model, cfg.adapter)
    report = apply_regime(model.named_parameters(), cfg.regime)
    if rm.is_rank_zero():
        report.write(ctx.run_dir / rm.FILES["params"])
    print(report.text())
    mode = cfg.train.batchnorm_stats
    pinned = pin_batchnorm(model, all_modules=mode == "frozen")
    print(f"pinned {pinned} BatchNorm modules to eval (train.batchnorm_stats={mode}"
          + (": running statistics stay the released ones)" if mode == "frozen" else
             ": only those with all parameters frozen; trainable ones update their running statistics)"))
    rm.update(ctx.run_dir, parameter_report={k: getattr(report, k) for k in ("total", "trainable", "fraction")},
              batchnorm={"stats": mode, "pinned": pinned})
    d = OmegaConf.create(ctx.model_cfg)
    model.setup_training_data(d.train_ds)
    model.setup_multiple_validation_data(d.validation_ds)
    model.setup_optimization(d.optim)
    return model


def has_running_stats(m) -> bool:
    """True for a normalisation layer that keeps running statistics: every BatchNorm variant (``BatchNorm1d/2d/3d``,
    ``SyncBatchNorm``, lazy ones) and an ``InstanceNorm`` built with ``track_running_stats=True``. LayerNorm and
    GroupNorm keep none and are never touched."""
    from torch.nn.modules.batchnorm import _NormBase
    return isinstance(m, _NormBase) and bool(m.track_running_stats) and getattr(m, "running_mean", None) is not None


def _pinned_train(self, mode: bool = True):
    return self                     # stays in eval mode whatever model.train() asks


def _keep_eval(module, args):
    module.training = False         # also when something sets ``.training`` directly (Lightning restores modes that way)


def pin_batchnorm(model, all_modules: bool = True) -> int:
    """Keep BatchNorm modules in eval mode for the whole run. Returns how many were pinned.

    BatchNorm running statistics are buffers, not parameters: in train mode every forward pass moves them toward the
    statistics of the current batch (momentum 0.1, so they track the last few dozen batches), whatever the learning
    rate, and a frozen parameter does not stop it. The released model's statistics were accumulated over its full
    multilingual training mixture. Fine-tuning on one language replaces them with that language's statistics within
    a few hundred steps, and every other language, and the target language itself, is then decoded with normalisation
    the weights were never trained with. ``all_modules=True`` (``train.batchnorm_stats: frozen``, the default) pins
    every layer with running statistics; the affine weight and bias still train. ``all_modules=False`` (``update``)
    pins only those whose parameters are all frozen, the behaviour of stock NeMo training for trainable ones.

    A pinned module ignores ``train()`` (Lightning's and NeMo's switches back to training after validation) and is
    forced back to eval mode before each forward pass, so no path that sets ``.training`` can re-enable updates."""
    import types
    n = 0
    for m in model.modules():
        if has_running_stats(m) and (all_modules or not any(p.requires_grad for p in m.parameters())):
            m.eval()
            m.train = types.MethodType(_pinned_train, m)
            m.register_forward_pre_hook(_keep_eval)
            n += 1
    return n


def add_adapters(model, acfg) -> None:
    """Residual bottleneck adapters on encoder and/or decoder layers (D-20); see models/itf_adapters.py
    (NeMo 3.1.0 Canary modules have no native adapter mixin)."""
    from ..models import itf_adapters
    n = itf_adapters.add_adapters(model, acfg)
    print(f"added {n} itf adapters ({list(acfg.locations)}, dim={acfg.dim})")


def run_training(ctx: RunContext):
    from ..compat import plugin

    cfg = ctx.cfg
    if rm.is_rank_zero():
        from .prepare import check_disk_space
        for w in check_disk_space(cfg, ctx.model_info.path, ranks=max(1, ctx.world_size // max(1, int(cfg.trainer.num_nodes)))):
            print("warning:", w, file=sys.stderr)
    runtime = plugin.apply(allow_untested=cfg.runtime.allow_untested, flags=tuple(cfg.runtime.capabilities),
                           canonical=str(cfg.runtime.canonical.nemo), compatible=tuple(cfg.runtime.compatible_nemo))
    rt = rm.collect_runtime(runtime.nemo_version, cfg.runtime.allow_untested)
    rm.update(ctx.run_dir, status="running", runtime_status=runtime.status, capabilities=runtime.flags())
    write_contract_manifest(ctx, rt, ctx.gate)
    import lightning.pytorch as pl
    pl.seed_everything(cfg.run.seed, workers=True)
    trainer = build_trainer(ctx)
    model = build_model(ctx, trainer)
    try:
        trainer.fit(model, ckpt_path=str(ctx.resume_ckpt) if ctx.resume_ckpt else None)
    except BaseException:
        rm.update(ctx.run_dir, status="failed")
        write_contract_manifest(ctx, rt, ctx.gate)
        raise
    rm.update(ctx.run_dir, status="completed")
    write_contract_manifest(ctx, rt, ctx.gate, finalise=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m indic_transcribe_finetune.train.run")
    ap.add_argument("--config", required=True, help="resolved_config.yaml produced by `itf train`/`itf resolve`")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    cfg = OmegaConf.load(a.config)
    ctx = prepare_run(cfg, a.model)
    run_training(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
