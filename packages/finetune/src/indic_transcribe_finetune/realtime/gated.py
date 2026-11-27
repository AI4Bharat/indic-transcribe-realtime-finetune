"""Language-gated adapters: an adapter changes a row of the batch only when that row's language is a target language.

For every other language the adapter output is discarded with ``torch.where`` (not multiplied by zero), so the
layer output is the frozen model's output bit for bit. Together with training only the target languages' output
rows (``LanguageRowGuard(..., include_blank=True)``) this makes the fine-tuned model identical to the base model
on all non-target languages by construction; ``realtime/equality.py`` measures it.

The per-row language (vocabulary block index) is read from the model's language context, the same one the
multisoftmax layers need, so a gated model fails closed when no language is set.
"""
from __future__ import annotations

from . import registry as R

SPEC_KEY = "gate_languages"


def block_ids(langs) -> list[int]:
    unknown = sorted(set(langs) - set(R.LANGUAGES))
    if unknown or not list(langs):
        raise ValueError(f"gate languages must be a non-empty subset of {list(R.LANGUAGES)}; got {list(langs)}")
    return sorted(R.LANGUAGES.index(l) for l in set(langs))


def current_language_ids(model, batch_size: int, device):
    """Vocabulary block index per batch row, from the active slice or the active language context."""
    import torch
    lang = getattr(model, "_active_inference_lang", None)
    if lang is not None:
        return torch.full((batch_size,), R.LANGUAGES.index(lang), dtype=torch.long, device=device)
    ids = getattr(model.ctc_decoder, "_active_language_ids", None)
    if ids is None:
        raise RuntimeError("language-gated adapters need a language context for the batch and none is set: use the "
                           "model's training/validation steps, set_inference_prompt_langs, set_inference_language, "
                           "or realtime.decode (which set it).")
    ids = torch.as_tensor(ids, dtype=torch.long, device=device).flatten()
    if ids.numel() != batch_size:
        raise RuntimeError(f"language-gated adapters: language context has {ids.numel()} entries for a batch of {batch_size}")
    return ids


class LanguageGate:
    def __init__(self, model, langs):
        self._model = [model]            # list: keeps the model out of the module registry (no cycle)
        self.languages = sorted(set(langs), key=R.LANGUAGES.index)
        self.ids = block_ids(langs)

    def mask(self, batch_size: int, device):
        import torch
        ids = current_language_ids(self._model[0], batch_size, device)
        return torch.isin(ids, torch.tensor(self.ids, dtype=torch.long, device=device))


def gated_hook(module, args, out):
    import torch
    x = out[0] if isinstance(out, tuple) else out
    m = module.__dict__["_itf_gate"][0].mask(x.size(0), x.device)
    y = torch.where(m.view(-1, *([1] * (x.dim() - 1))), module.itf_adapters["adapter_layer"](x), x) if bool(m.any()) else x
    return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y
