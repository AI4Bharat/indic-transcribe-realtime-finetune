"""Realtime regime helpers: last-N-encoder-layer expansion, structural checks, lookahead sampling and the
unseen-language row guard. Only ``LanguageRowGuard`` and the callbacks touch torch / Lightning (imported lazily)."""
from __future__ import annotations

import random
import re
from typing import Iterable

from omegaconf import OmegaConf

from ..errors import ConfigError
from . import registry as R

TOP_N_PLACEHOLDER = "{top_n_layers}"
_LAYER = re.compile(r"^encoder\.layers\.(\d+)\.")
#: (attribute on the model, parameter names) of the three full-vocabulary layers: one row per vocabulary entry + blank
FULL_VOCAB_LAYERS = (("_full_joint_out", ("weight", "bias")), ("_full_ctc_conv", ("weight", "bias")),
                     ("_full_pred_embed", ("weight",)))


#: module-path names of the same three layers as they appear in ``named_parameters()``
FULL_VOCAB_PARAM_PREFIXES = ("joint.joint_net.2.", "ctc_decoder.decoder_layers.0.", "decoder.prediction.embed.")
#: regimes that leave every non-target language bit-identical to the base model (see docs/finetune/realtime.md)
ISOLATING_REGIMES = ("adapter_lang_gated",)


def top_layer_indices(n_layers: int, top_n: int) -> list[int]:
    if not 1 <= int(top_n) <= int(n_layers):
        raise ConfigError(f"realtime.encoder_top_n={top_n} must be between 1 and the encoder depth {n_layers}")
    return list(range(n_layers - int(top_n), n_layers))


def expand_regime(regime, n_layers: int, top_n: int):
    """Copy of ``regime`` with ``{top_n_layers}`` replaced by the alternation of the last ``top_n`` layer indices."""
    out = OmegaConf.create(OmegaConf.to_container(regime, resolve=True))
    alt = "|".join(str(i) for i in top_layer_indices(n_layers, top_n)) if any(
        TOP_N_PLACEHOLDER in p for p in out.trainable) else ""
    out.trainable = [p.replace(TOP_N_PLACEHOLDER, alt) for p in out.trainable]
    return out


def trainable_encoder_layers(named_params: Iterable) -> list[int]:
    """Encoder layer indices that own at least one trainable NON-adapter parameter."""
    idx = set()
    for name, p in named_params:
        m = _LAYER.match(name)
        if m and p.requires_grad and ".adapter_layer." not in name:
            idx.add(int(m.group(1)))
    return sorted(idx)


def check_structure(named_params: Iterable, regime_name: str, n_layers: int, top_n: int) -> dict:
    """What actually trains, checked against what the regime promises (beyond the fraction range). Raises ConfigError."""
    params = list(named_params)
    layers = trainable_encoder_layers(params)
    by_prefix = sorted({n.split(".")[0] for n, p in params if p.requires_grad})
    want_layers = {"adapter_lang_gated": [], "adapter_linear": [], "heads_only": [], "encoder_top_n": top_layer_indices(n_layers, top_n),
                   "full_ft": list(range(n_layers))}[regime_name]
    if layers != want_layers:
        raise ConfigError(f"regime {regime_name}: trainable encoder layers {layers} != expected {want_layers}")
    want_prefix = {"adapter_lang_gated": ["ctc_decoder", "decoder", "encoder", "joint"] if any(
        n.split(".")[0] != "encoder" for n, p in params if p.requires_grad) else ["encoder"],
                   "adapter_linear": ["encoder"], "heads_only": ["ctc_decoder", "decoder", "joint"],
                   "encoder_top_n": ["ctc_decoder", "decoder", "encoder", "joint", "prompt_kernel"]}.get(regime_name)
    if want_prefix is not None and by_prefix != want_prefix:
        raise ConfigError(f"regime {regime_name}: trainable top-level modules {by_prefix} != expected {want_prefix}")
    allowed = {"adapter_linear": (), "adapter_lang_gated": FULL_VOCAB_PARAM_PREFIXES}.get(regime_name)
    if allowed is not None:
        stray = [n for n, p in params if p.requires_grad and ".adapter_layer." not in n and not n.startswith(allowed)]
        if stray:
            raise ConfigError(f"regime {regime_name}: unexpected trainable parameters, e.g. {stray[:3]}")
    return {"trainable_encoder_layers": layers, "trainable_modules": by_prefix}


def protected_language_ids(train_langs: Iterable[str]) -> list[int]:
    """Indices (vocabulary blocks) of the languages NOT in the training data."""
    train = set(train_langs)
    unknown = sorted(train - set(R.LANGUAGES))
    if unknown:
        raise ConfigError(f"data.languages has codes the model does not know: {unknown}; known: {list(R.LANGUAGES)}")
    return [i for i, l in enumerate(R.LANGUAGES) if l not in train]


def protected_rows(lang_ids: Iterable[int], vocab_per_lang: int = R.VOCAB_PER_LANG, include_blank: bool = False) -> list[int]:
    """Row indices of the given languages' vocabulary blocks, plus the shared blank row (the last one) on request."""
    rows = [i * vocab_per_lang + j for i in lang_ids for j in range(vocab_per_lang)]
    return rows + [len(R.LANGUAGES) * vocab_per_lang] if include_blank else rows


class LanguageRowGuard:
    """Keeps the output rows of protected languages bit-identical during training.

    Under per-language vocabularies a batch sends gradient only to the rows of its own languages, but decoupled
    weight decay still shrinks every row of a trainable tensor. ``restore()`` (called after each optimizer step)
    writes the saved rows back. Shared parameters (LSTM, joint projections, prompt projection, encoder) are not
    covered, and the shared blank row only with ``include_blank``: on its own this guards per-language slices, it is
    NOT a no-forgetting guarantee. Only the language-gated regime, which freezes everything shared and guards the
    blank row too, leaves other languages unchanged.
    """

    def __init__(self, model, lang_ids: Iterable[int], vocab_per_lang: int = R.VOCAB_PER_LANG, include_blank: bool = False):
        import torch
        self.lang_ids = list(lang_ids)
        self.include_blank = include_blank
        self.items = []
        rows = protected_rows(self.lang_ids, vocab_per_lang, include_blank)
        for attr, names in FULL_VOCAB_LAYERS:
            mod = getattr(model, attr)
            for n in names:
                p = getattr(mod, n, None)
                if p is None or not p.requires_grad or not rows:
                    continue
                if p.shape[0] != len(R.LANGUAGES) * vocab_per_lang + 1:
                    raise ConfigError(f"{attr}.{n} has {p.shape[0]} rows, expected {len(R.LANGUAGES) * vocab_per_lang + 1}")
                idx = torch.tensor(rows, dtype=torch.long, device=p.device)
                self.items.append((f"{attr}.{n}", p, idx, p.detach()[idx].clone()))     # saved on the parameter's device

    @property
    def n_rows(self) -> int:
        return sum(int(idx.numel()) for _, _, idx, _ in self.items)

    def max_drift(self) -> float:
        """Largest absolute deviation of a protected value from its saved copy (0.0 right after ``restore``)."""
        return max((float((p.detach()[idx.to(p.device)] - saved.to(p.device)).abs().max()) for _, p, idx, saved in self.items),
                   default=0.0)

    def restore(self) -> None:
        import torch
        with torch.no_grad():
            for _, p, idx, saved in self.items:
                p.index_copy_(0, idx.to(p.device), saved.to(device=p.device, dtype=p.dtype))


def frozen_fingerprint(model, guard: "LanguageRowGuard | None" = None) -> dict:
    """sha256 of everything a language-isolating run must leave untouched: every frozen parameter and buffer, and the
    guarded rows of the trainable full-vocabulary tensors. Compared at the start and the end of training."""
    import hashlib

    def h(t):
        return hashlib.sha256(t.detach().to("cpu").contiguous().view(-1).numpy().tobytes()).hexdigest()
    seen, out = set(), {}
    for name, p in model.named_parameters():
        seen.add(name)
        if not p.requires_grad:
            out[name] = h(p)
    for name, b in model.named_buffers():
        if name not in seen and b.is_floating_point():
            out["buffer:" + name] = h(b)
    for name, p, idx, _ in (guard.items if guard is not None else ()):
        out["rows:" + name] = h(p.detach()[idx.to(p.device)])
    return out


class LookaheadSampler:
    """Draws one attention context per training batch and counts the draws.

    NeMo's encoder samples a context itself in training mode (``random.choices`` on the global RNG). Here the draw
    is made with a private, seeded RNG and handed to the encoder as a one-hot ``att_context_probs``, so the
    distribution is the same but the choice is recorded and does not depend on what else consumes the global RNG.
    """

    def __init__(self, contexts, probs=None, seed: int = 0):
        self.contexts = [list(c) for c in contexts]
        self.probs = list(probs) if probs is not None else [1.0 / len(self.contexts)] * len(self.contexts)
        if len(self.probs) != len(self.contexts):
            raise ConfigError(f"{len(self.probs)} context probabilities for {len(self.contexts)} contexts")
        self.rng = random.Random(seed)
        self.counts = [0] * len(self.contexts)
        self.eval_mode_batches = 0

    def draw(self) -> int:
        return self.rng.choices(range(len(self.contexts)), weights=self.probs)[0]

    def apply(self, encoder) -> int:
        """Draw a context and make the encoder use it for the next forward IN BOTH MODES: in training mode NeMo samples
        from ``att_context_probs`` (set one-hot here), in eval mode (``freeze()`` puts modules there) it uses the
        default context (set here too). The count records what the encoder reports afterwards, not the intention."""
        i = self.draw()
        encoder.att_context_probs = self.one_hot(i)
        encoder.set_default_att_context_size(list(self.contexts[i]))
        applied = [int(x) for x in encoder.att_context_size]
        if applied != self.contexts[i]:
            raise RuntimeError(f"encoder did not take attention context {self.contexts[i]} (it reports {applied})")
        self.counts[i] += 1
        self.eval_mode_batches += 0 if encoder.training else 1
        return i

    def restore(self, encoder, probs=None) -> None:
        encoder.att_context_probs = probs
        encoder.set_default_att_context_size(list(self.contexts[0]))

    def one_hot(self, i: int) -> list[float]:
        return [1.0 if j == i else 0.0 for j in range(len(self.contexts))]

    def summary(self) -> dict:
        return {"contexts": self.contexts, "probs": self.probs, "counts": list(self.counts),
                "counts_are": "contexts the encoder reported after each draw was applied",
                "batches_with_encoder_in_eval_mode": self.eval_mode_batches}


def make_callbacks(model, sampler: LookaheadSampler, guard: LanguageRowGuard | None, run_dir=None, isolating: bool = False):
    """Lightning callbacks: per-batch lookahead draw, row restore after each batch, summary into run_state.json."""
    import lightning.pytorch as pl

    class RealtimeTraining(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            self._probs_before = pl_module.encoder.att_context_probs
            self._frozen = frozen_fingerprint(pl_module, guard) if isolating and trainer.is_global_zero else None

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            sampler.apply(pl_module.encoder)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            sampler.restore(pl_module.encoder, self._probs_before)     # validation must not inherit the last draw
            if guard is not None:
                guard.restore()

        def on_train_end(self, trainer, pl_module):
            sampler.restore(pl_module.encoder, self._probs_before)
            if guard is not None:
                guard.restore()
            isolation = None
            if self._frozen is not None:        # checked at the END of training: nothing shared may have moved
                now = frozen_fingerprint(pl_module, guard)
                moved = sorted(k for k in self._frozen if now.get(k) != self._frozen[k])
                isolation = {"checked": "end of training", "n_fingerprinted": len(self._frozen), "moved": moved[:20],
                             "unchanged": not moved and set(now) == set(self._frozen)}
            if run_dir is not None and trainer.is_global_zero:
                from .. import run_manifest as rm
                rm.update(run_dir, realtime={"isolation": isolation,"lookahead_sampling": sampler.summary(), "rank": 0,
                                             "blank_row_protected": bool(guard and guard.include_blank),
                                             "protected_language_ids": guard.lang_ids if guard else [],
                                             "protected_rows": guard.n_rows if guard else 0})

    return [RealtimeTraining()]
