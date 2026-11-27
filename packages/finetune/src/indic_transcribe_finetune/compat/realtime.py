"""Realtime runtime: install the multisoftmax overlay on stock NeMo and probe that it took effect.

The overlay (``indic_transcribe_rt_shim``, packages/rt_shim in this repository) registers subclasses under the stock
NeMo dotted paths that the released ``.nemo`` config names. Nothing here runs at import time.
"""
from __future__ import annotations

OVERLAY = "indic_transcribe_rt_shim"
CAPABILITY = "multisoftmax_overlay"
FLAGS = (CAPABILITY,)
MODEL_MODULE = "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt"
MODEL_CLASS = "EncDecHybridRNNTCTCBPEModelWithPrompt"


def apply_overlay() -> None:
    import importlib
    try:
        shim = importlib.import_module(OVERLAY)
    except ModuleNotFoundError as e:
        if e.name == OVERLAY:
            raise RuntimeError(f"the Realtime overlay package {OVERLAY!r} is not installed: "
                               "pip install -e packages/rt_shim (scripts/install.sh does this)") from e
        raise
    shim.install()
    from ..models import itf_adapters
    model_cls = getattr(importlib.import_module(MODEL_MODULE), MODEL_CLASS)
    itf_adapters.apply_init_patch(model_cls)       # configs carrying `itf_adapters` rebuild their adapters on restore


def probe_overlay() -> list[str]:
    """Problems (empty = the overlay is active). Checks behaviour-bearing attributes, not a version string."""
    import importlib
    import inspect
    p = []
    try:
        shim = importlib.import_module(OVERLAY)
    except Exception as e:  # noqa: BLE001
        return [f"{OVERLAY} not importable: {type(e).__name__}: {e}"]
    if not getattr(shim, "is_installed", lambda: False)():
        p.append("overlay imported but not installed")
    mods = importlib.import_module("nemo.collections.asr.modules")
    for name in ("RNNTDecoder", "RNNTJoint", "ConvASRDecoder"):
        if "multisoftmax" not in inspect.signature(getattr(mods, name).__init__).parameters:
            p.append(f"nemo.collections.asr.modules.{name} does not accept multisoftmax")
    by_module = getattr(importlib.import_module(MODEL_MODULE), MODEL_CLASS)
    by_package = getattr(importlib.import_module("nemo.collections.asr.models"), MODEL_CLASS)
    if by_module is not by_package:
        p.append(f"{MODEL_CLASS} resolves to different classes by module path and by package name")
    for attr in ("set_inference_language", "clear_inference_state", "set_inference_prompt_langs"):
        if not hasattr(by_module, attr):
            p.append(f"{MODEL_CLASS}.{attr} missing")
    if not getattr(by_module.__init__, "__itf_patched__", False):
        p.append(f"{MODEL_CLASS}.__init__ does not rebuild itf adapters")
    return p


def apply(allow_untested: bool = False):
    """``plugin.apply`` for the realtime capability set."""
    from . import plugin
    return plugin.apply(allow_untested=allow_untested, flags=FLAGS)


#: what to do when the numba RNNT loss cannot run (see docs/finetune/realtime.md, Install)
RNNT_LOSS_FIX = ("NeMo's RNNT loss runs numba kernels on the GPU and needs a numba / numba-cuda / NVVM combination that "
                 "matches your CUDA runtime. Install the pins from constraints-realtime.txt "
                 "(pip install -c constraints-realtime.txt numba numba-cuda), then run `itf doctor` again.")


def rnnt_loss_check(device: str | None = None) -> dict:
    """One tiny forward and backward of the RNNT loss exactly as the model builds it (257 classes, FastEmit).
    Training cannot work if this fails, and without it the failure shows up only at the first training step."""
    try:
        import torch
        from nemo.collections.asr.losses.rnnt import RNNTLoss

        from ..realtime import registry as R
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            return {"ok": False, "skipped": True, "error": "no CUDA GPU visible: the RNNT loss was not exercised", "fix": ""}
        loss = RNNTLoss(num_classes=R.VOCAB_PER_LANG, loss_name="default",
                        loss_kwargs={"fastemit_lambda": R.FASTEMIT_LAMBDA, "clamp": -1.0})
        g = torch.Generator().manual_seed(0)
        lp = torch.randn(2, 20, 6, R.VOCAB_PER_LANG + 1, generator=g).to(device).requires_grad_(True)
        tgt = torch.randint(0, R.VOCAB_PER_LANG, (2, 5), generator=g).to(device)
        n_in, n_tgt = torch.tensor([20, 20], device=device), torch.tensor([5, 5], device=device)
        v = loss(log_probs=lp, targets=tgt, input_lengths=n_in, target_lengths=n_tgt)
        v.backward()
        ok = bool(torch.isfinite(v)) and bool(torch.isfinite(lp.grad).all()) and float(lp.grad.abs().sum()) > 0
        return {"ok": ok, "loss": float(v), "error": "" if ok else "loss or gradient is not finite", "fix": "" if ok else RNNT_LOSS_FIX}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "fix": RNNT_LOSS_FIX}
