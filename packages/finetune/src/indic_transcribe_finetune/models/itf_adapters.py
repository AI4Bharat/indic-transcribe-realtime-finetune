"""Residual bottleneck adapters for the Canary AED model, injected with forward hooks.

NeMo 3.1.0's ``ConformerEncoder`` / ``TransformerDecoder`` have no adapter mixin, so ``model.add_adapter``
is unavailable for Canary. Instead every ``ConformerLayer`` (encoder) and ``TransformerDecoderBlock``
(decoder) gets a child ``itf_adapters.adapter_layer`` (NeMo's own ``adapter_layer`` attribute is left alone) (LayerNorm -> Linear -> ReLU -> Dropout -> Linear, last
Linear zero-initialised so the adapted model starts identical to the base) whose output is added to the layer
output by a forward hook. The injection spec is stored in ``model.cfg.itf_adapters``; the compat plugin
re-injects it when a model whose config carries that section is constructed (``restore_from`` of an exported
adapter ``.nemo``), BEFORE the state dict is loaded. Parameter names:
``encoder.layers.N.itf_adapters.adapter_layer.*`` / ``transf_decoder._decoder.layers.N.itf_adapters.adapter_layer.*``.
"""
from __future__ import annotations

SECTION = "itf_adapters"


def _make_adapter(d_model: int, dim: int, norm: str, dropout: float):
    import torch.nn as nn

    class LinearAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.down = nn.Linear(d_model, dim)
            self.act = nn.ReLU()
            self.drop = nn.Dropout(dropout)
            self.up = nn.Linear(dim, d_model)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
            self.pre = norm == "pre"

        def forward(self, x):
            h = self.norm(x) if self.pre else x
            h = self.up(self.drop(self.act(self.down(h))))
            return x + (h if self.pre else self.norm(h))

    return LinearAdapter()


def _hook(module, args, out):
    ad = module.itf_adapters["adapter_layer"]
    if isinstance(out, tuple):
        return (ad(out[0]),) + tuple(out[1:])
    return ad(out)


def inject(model, spec: dict) -> int:
    """Add adapters per ``spec`` = {dim, norm, dropout, locations}. Idempotent per model. Returns #adapters."""
    import torch.nn as nn

    if getattr(model, "_itf_adapters_injected", False):
        return 0
    dim, norm, drop = int(spec["dim"]), str(spec.get("norm", "pre")), float(spec.get("dropout", 0.05))
    n = 0
    targets = []
    if "encoder" in spec["locations"]:
        targets += [(l, model.cfg.encoder.d_model) for l in model.encoder.layers]
    if "decoder" in spec["locations"]:
        h = model.cfg.transf_decoder.config_dict.hidden_size
        targets += [(l, h) for l in model.transf_decoder._decoder.layers]
    hook, gate = _hook, None
    if spec.get("gate_languages"):      # realtime: adapters act only on rows of these languages
        from ..realtime.gated import LanguageGate, gated_hook
        hook, gate = gated_hook, LanguageGate(model, list(spec["gate_languages"]))
    for layer, d in targets:
        layer.itf_adapters = nn.ModuleDict({"adapter_layer": _make_adapter(d, dim, norm, drop)})
        if gate is not None:
            layer.__dict__["_itf_gate"] = [gate]
        layer.register_forward_hook(hook)
        n += 1
    model._itf_adapters_injected = True
    return n


def add_adapters(model, acfg) -> int:
    from omegaconf import OmegaConf, open_dict
    spec = {"dim": int(acfg.dim), "norm": str(acfg.norm), "dropout": float(acfg.dropout),
            "locations": list(acfg.locations)}
    if acfg.get("gate_languages"):
        spec["gate_languages"] = list(acfg.gate_languages)
    n = inject(model, spec)
    with open_dict(model.cfg):
        model.cfg[SECTION] = OmegaConf.create(spec)
    # new modules default to cpu/fp32 params; follow the base model's device
    model.to(next(model.parameters()).device)
    return n


def apply_init_patch(M=None):
    """Wrap ``M.__init__`` (default ``EncDecMultiTaskModel``) so configs carrying ``itf_adapters`` rebuild their adapters."""
    if M is None:
        from nemo.collections.asr.models import EncDecMultiTaskModel as M
    if getattr(M.__init__, "__itf_patched__", False):
        return
    orig = M.__init__

    def __init__(self, cfg, trainer=None):
        orig(self, cfg, trainer=trainer)
        spec = self.cfg.get(SECTION)
        if spec:
            from omegaconf import OmegaConf
            inject(self, OmegaConf.to_container(spec))

    __init__.__itf_patched__ = True
    M.__init__ = __init__
