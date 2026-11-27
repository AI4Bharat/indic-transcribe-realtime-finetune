"""Realtime GPU smoke for one regime: N training steps, then save, restore and decode parity.

    python tests/gpu/rt_smoke.py --model indic_transcribe_rt.nemo --train train.jsonl --dev dev.jsonl \
        --fixtures fixtures.jsonl --languages hi,ta --regime adapter_lang_gated --out OUT

Checks: finite loss; only the parameters (and, for guarded tensors, only the rows) the regime promises changed, and no
buffer (BatchNorm running statistics included) changed;
peak GPU memory; the lookahead draws; the validation metric keys; .nemo (and adapter) export; clean-process reload
with decode parity for RNNT and CTC, offline and streaming; for the gated regime the logits-equality proof.
Writes OUT/smoke.json. Not collected by pytest (needs a released model and audio).
"""
import argparse
import json
import math
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("model", "train", "dev", "fixtures", "regime", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--languages", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--preset", default="quickstart_80gb")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--skip-parity", action="store_true")
    a = ap.parse_args(argv)

    import lightning.pytorch as pl
    import torch

    from indic_transcribe_finetune import run_manifest as rm
    from indic_transcribe_finetune.compat import plugin
    from indic_transcribe_finetune.config.resolve import load_config
    from indic_transcribe_finetune.export.api import export_model, run_context
    from indic_transcribe_finetune.realtime import registry as R
    from indic_transcribe_finetune.realtime.regimes import FULL_VOCAB_PARAM_PREFIXES, protected_language_ids, protected_rows
    from indic_transcribe_finetune.train.prepare import prepare_run
    from indic_transcribe_finetune.train.run import build_model, build_trainer

    langs = a.languages.split(",")
    out = Path(a.out)
    cfg = load_config("realtime", a.regime, a.preset, sets=[
        f"run.name={a.regime}", f"run.output_dir={out / 'runs'}", f"data.manifest_filepath={a.train}",
        f"data.validation_manifest={a.dev}", f"data.languages=[{','.join(langs)}]", f"train.max_steps={a.steps}",
        f"train.val_check_interval={a.steps}", "data.gate.override_unverified=true", "trainer.devices=1",
        "trainer.log_every_n_steps=1", "run.resume=never", *a.sets])
    ctx = prepare_run(cfg, a.model)
    res = {"regime": a.regime, "steps": a.steps, "flags": ctx.flags, "preset": {k: cfg.preset[k] for k in ("max_cuts", "batch_duration", "precision")}}
    rt = plugin.apply(flags=tuple(cfg.runtime.capabilities), allow_untested=cfg.runtime.allow_untested)
    res["runtime"] = {"nemo": rt.nemo_version, "status": rt.status, "capabilities": rt.flags(), "torch": torch.__version__}
    pl.seed_everything(cfg.run.seed, workers=True)
    trainer = build_trainer(ctx)
    model = build_model(ctx, trainer)
    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    # buffers (BatchNorm running statistics among them) are not parameters: train mode can move them at any learning rate
    from torch.nn.modules.batchnorm import _BatchNorm
    bufs_before = {n: b.detach().cpu().clone() for n, b in model.named_buffers()}
    res["batchnorm_modules"] = sum(isinstance(m, _BatchNorm) for m in model.modules())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    rec = {"loss": [], "val_keys": [], "contexts": [], "encoder_training": []}

    class Rec(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            rec["loss"].append(float(outputs["loss"]))

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            rec["contexts"].append([int(x) for x in pl_module.encoder.att_context_size])
            rec["encoder_training"].append(bool(pl_module.encoder.training))

        def on_validation_end(self, trainer, pl_module):
            rec["val_keys"] = sorted(k for k in trainer.callback_metrics if "wer" in k)
            rec["val"] = {k: float(v) for k, v in trainer.callback_metrics.items() if "wer" in k}

    trainer.callbacks.insert(0, Rec())
    torch.cuda.reset_peak_memory_stats()
    trainer.fit(model)
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    cm = {k: float(v) for k, v in trainer.callback_metrics.items() if "wer" in k}
    per = [v for k, v in cm.items() if k.endswith("_val_wer")]
    rec["val"], rec["val_keys"] = cm, sorted(cm)
    res["monitor_is_mean_over_lookaheads"] = len(per) == len(cfg.realtime.validation_lookaheads) and \
        abs(cm.get("val_wer_avg", -1) - sum(per) / max(len(per), 1)) < 1e-6
    res.update(rec)
    res["loss_finite"] = bool(rec["loss"]) and all(math.isfinite(x) for x in rec["loss"])
    after = {n: p.detach().cpu() for n, p in model.named_parameters()}
    changed = sorted(n for n in before if not torch.equal(before[n], after[n]))
    bufs_after = {n: b.detach().cpu() for n, b in model.named_buffers()}
    res["buffers_changed"] = sorted(n for n in bufs_before if n not in bufs_after or not torch.equal(bufs_before[n], bufs_after[n]))
    res["n_trainable_tensors"], res["n_changed_tensors"] = len(trainable), len(changed)
    res["changed_but_frozen"] = [n for n in changed if n not in trainable]
    res["trainable_unchanged"] = len(trainable - set(changed))
    gated = a.regime == "adapter_lang_gated"
    allowed = set(range(R.VOCAB_SIZE + 1)) - set(protected_rows(protected_language_ids(langs), include_blank=gated))
    rows = {}
    for n in changed:
        if n.startswith(FULL_VOCAB_PARAM_PREFIXES):
            diff = (before[n] != after[n]).reshape(before[n].shape[0], -1).any(1).nonzero().flatten().tolist()
            rows[n] = {"changed_rows": len(diff), "outside_allowed": len(set(diff) - allowed), "blank_changed": R.VOCAB_SIZE in diff}
    res["full_vocab_rows"] = rows
    res["only_expected_changed"] = not res["changed_but_frozen"] and not res["buffers_changed"] and all(v["outside_allowed"] == 0 for v in rows.values()) \
        and (not gated or not any(v["blank_changed"] for v in rows.values()))
    res["run_state_realtime"] = rm.read(ctx.run_dir).get("realtime")
    res["parameter_report"] = rm.read(ctx.run_dir).get("parameter_report")
    del before, after
    model.cpu()
    torch.cuda.empty_cache()

    rc = run_context(ctx.run_dir, a.model, "realtime")
    ckpt, spec = rc["weights"], rc["adapter_cfg"]
    res["checkpoint"] = ckpt
    export_model("nemo", a.model, ckpt, out / "export_nemo", family="realtime", allow_missing_licenses=True, run=rc["run"], adapter_cfg=spec)
    kinds = [("nemo", out / "export_nemo" / "model.nemo")]
    if spec:
        export_model("adapter", a.model, ckpt, out / "export_adapter", family="realtime", allow_missing_licenses=True, run=rc["run"], adapter_cfg=spec)
        kinds.append(("adapter", out / "export_adapter"))
    res["parity"] = {}
    if not a.skip_parity:
        from indic_transcribe_finetune.realtime.parity import parity_report
        for kind, path in kinds:
            rep = parity_report(a.model, path, kind, fixtures=a.fixtures, source_weights=ckpt, adapter_spec=spec)
            res["parity"][kind] = {"state": rep["state"], "reasons": rep["reasons"][:6], "decode": rep["decode"]}
    if gated:
        from indic_transcribe_finetune.realtime import decode as D
        from indic_transcribe_finetune.realtime.equality import GATE, equality_report
        clips = [json.loads(x) for x in Path(a.fixtures).read_text(encoding="utf-8").splitlines() if x.strip()][:3]
        eq = equality_report(D.load_model(a.model), D.load_model(str(out / "export_nemo" / "model.nemo")), clips, langs)
        (out / "equality.json").write_text(json.dumps(eq, indent=2))
        res["equality"] = {GATE: eq[GATE], "target_control_identical": {l: v["identical"] for l, v in eq["target_control"].items()},
                           "n_other_languages": len(eq["other_languages"]), "warnings": eq["warnings"]}
    (out / "smoke.json").write_text(json.dumps(res, indent=2, default=str))
    print("SMOKE", json.dumps({k: res[k] for k in ("regime", "loss", "loss_finite", "peak_mem_gb", "only_expected_changed", "batchnorm_modules", "buffers_changed", "n_changed_tensors",
                                                   "n_trainable_tensors", "val", "monitor_is_mean_over_lookaheads", "contexts", "parity")}, default=str))
    if gated:
        print("EQUALITY", json.dumps(res["equality"]))
    print("RUNSTATE", json.dumps(res["run_state_realtime"], default=str)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
