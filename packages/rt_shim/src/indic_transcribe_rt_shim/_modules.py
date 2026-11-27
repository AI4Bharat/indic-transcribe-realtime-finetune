# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (c) 2026, Bodhan AI. This file is derived from NVIDIA NeMo (Apache-2.0) and adds or adapts the
# per-language output vocabulary ("multisoftmax") logic; the origin files are named in the docstring below.
"""Multisoftmax variants of RNNTDecoder, RNNTJoint and ConvASRDecoder for STOCK NeMo.

PROVENANCE: multisoftmax logic adapted from the Indic-Transcribe NeMo 3.1.0 fork
(nemo/collections/asr/modules/{rnnt.py,conv_asr.py}); RNNTJoint.forward is derived from stock
NeMo 3.1.0 rnnt.py (see _joint_forward.py). Design differs from the fork in one respect: instead
of re-implementing joint_after_projection/predict, the per-language gather is done by *class-swapping*
the final joint Linear / prediction-net Embedding / CTC conv for subclasses that read a language
context (`_active_language_ids`) from their owning module. State-dict keys are unchanged.
"""
import contextlib
from collections import OrderedDict
from typing import Optional

import torch
from nemo.collections.asr.modules import conv_asr as _conv_asr
from nemo.collections.asr.modules import rnnt as _rnnt
from nemo.core.classes import typecheck
from nemo.core.neural_types import AcousticEncodedRepresentation, LabelsType, NeuralType

StockRNNTDecoder = _rnnt.RNNTDecoder
StockRNNTJoint = _rnnt.RNNTJoint
StockConvASRDecoder = _conv_asr.ConvASRDecoder


class _LiftedEmbedding(torch.nn.Embedding):
    """Prediction-net embedding: lifts language-local ids to the language's rows of the global table."""

    def forward(self, y):
        owner = self._ms_owner[0]
        if owner.multisoftmax and not owner._inference_sliced:
            if owner._active_language_ids is None:
                raise RuntimeError(_NO_CONTEXT.format(what="prediction network"))
            y = owner._labels_to_global(y)
        return super().forward(y)


class _GatedLinear(torch.nn.Linear):
    """Joint output layer: scores only the active language's block (+ shared blank row)."""

    def forward(self, inp):
        j = self._ms_owner[0]
        language_ids = j._active_language_ids
        if j.multisoftmax and not j._inference_sliced:
            if language_ids is None:
                raise RuntimeError(_NO_CONTEXT.format(what="RNNT joint"))
            if language_ids.numel() != inp.size(0):
                raise RuntimeError(f"multisoftmax RNNT joint: language context has {language_ids.numel()} entries but the "
                                   f"batch has {inp.size(0)} rows (stale context from an earlier decode?).")
            idx = j.lang_offsets[language_ids].unsqueeze(1) + j.local_arange  # [B, V_local]
            idx = torch.cat([idx, idx.new_full((idx.size(0), 1), j._vocab_size)], dim=1)  # [B, V_local+1]
            w = self.weight[idx].to(inp.dtype)  # [B, V_local+1, H]
            res = torch.einsum('btuh,bkh->btuk', inp, w)
            if self.bias is not None:
                res = res + self.bias[idx].to(res.dtype)[:, None, None, :]
            return res
        return super().forward(inp)


_NO_CONTEXT = ("multisoftmax {what} called without a language context. Scoring all languages' vocabularies at once is "
               "never what a caller wants, so this fails instead: pass language_ids, set a context "
               "(model.decoding.set_lang_context / set_inference_prompt_langs), or slice one language with "
               "model.set_inference_language(lang).")


def _swap(module, cls, owner):
    module.__class__ = cls
    module.__dict__['_ms_owner'] = [owner]  # list: keeps owner out of the module registry (no cycle)


class RNNTDecoderMS(StockRNNTDecoder):
    def __init__(self, *args, multisoftmax: bool = False, vocab_per_lang: Optional[int] = None,
                 num_langs: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.multisoftmax = bool(multisoftmax)
        self.vocab_per_lang = vocab_per_lang
        self.num_langs = num_langs
        self._active_language_ids = None
        self._inference_sliced = False
        if self.multisoftmax:
            if not vocab_per_lang or not num_langs:
                raise ValueError("multisoftmax=True requires `vocab_per_lang` and `num_langs`")
            if self.vocab_size != vocab_per_lang * num_langs:
                raise ValueError(f"multisoftmax expects vocab_size ({self.vocab_size}) == {vocab_per_lang} * {num_langs}")
            self.register_buffer('lang_offsets', torch.arange(num_langs, dtype=torch.long) * vocab_per_lang,
                                 persistent=False)
            _swap(self.prediction["embed"], _LiftedEmbedding, self)

    def _labels_to_global(self, y):
        """Lift language-local label ids [B, U] to global ids; local blank/pad -> shared blank row."""
        lang_ids = self._active_language_ids
        if y.size(0) != lang_ids.size(0):
            raise RuntimeError(
                f"multisoftmax prediction network got labels for batch size {y.size(0)} but the active "
                f"language context has {lang_ids.size(0)} entries (use the greedy_batch strategy)."
            )
        offsets = self.lang_offsets[lang_ids.to(self.lang_offsets.device)].to(y.device)
        return torch.where(y >= self.vocab_per_lang, torch.full_like(y, self.blank_idx), y + offsets.unsqueeze(1))


class RNNTJointMS(StockRNNTJoint):
    def __init__(self, *args, multisoftmax: bool = False, vocab_per_lang: Optional[int] = None,
                 num_langs: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.multisoftmax = bool(multisoftmax)
        self.vocab_per_lang = vocab_per_lang
        self.num_langs = num_langs
        self._active_language_ids = None
        self._inference_sliced = False
        if self.multisoftmax:
            if not vocab_per_lang or not num_langs:
                raise ValueError("multisoftmax=True requires `vocab_per_lang` and `num_langs`")
            if self._vocab_size != vocab_per_lang * num_langs:
                raise ValueError(f"multisoftmax expects num_classes ({self._vocab_size}) == {vocab_per_lang} * {num_langs}")
            self.register_buffer('lang_offsets', torch.arange(num_langs, dtype=torch.long) * vocab_per_lang,
                                 persistent=False)
            self.register_buffer('local_arange', torch.arange(vocab_per_lang, dtype=torch.long), persistent=False)
            _swap(self.joint_net[-1], _GatedLinear, self)

    @contextlib.contextmanager
    def _lang_ctx(self, ids):
        prev = self._active_language_ids
        if ids is not None:
            self._active_language_ids = ids
        try:
            yield
        finally:
            self._active_language_ids = prev

    @property
    def input_types(self):
        t = dict(super().input_types)
        t["language_ids"] = NeuralType(tuple('B'), LabelsType(), optional=True)
        return t

    @property
    def disabled_deployment_input_names(self):
        return set(super().disabled_deployment_input_names) | {"language_ids"}

    # `forward` (with `language_ids`) is attached in _joint_forward.py


class ConvASRDecoderMS(StockConvASRDecoder):
    @property
    def input_types(self):
        return OrderedDict(
            {
                "encoder_output": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
                "language_ids": NeuralType(tuple('B'), LabelsType(), optional=True),
            }
        )

    @property
    def disabled_deployment_input_names(self):
        return set(["language_ids"])

    def __init__(self, feat_in, num_classes, init_mode="xavier_uniform", vocabulary=None, add_blank=True,
                 multisoftmax=False, vocab_per_lang=None, num_langs=None):
        super().__init__(feat_in, num_classes, init_mode=init_mode, vocabulary=vocabulary, add_blank=add_blank)
        self.multisoftmax = bool(multisoftmax)
        self._inference_sliced = False
        self._active_language_ids = None
        if self.multisoftmax:
            if not vocab_per_lang or not num_langs:
                raise ValueError("multisoftmax=True requires `vocab_per_lang` and `num_langs`")
            self.register_buffer('lang_offsets', torch.arange(num_langs, dtype=torch.long) * vocab_per_lang,
                                 persistent=False)
            self.register_buffer('local_arange', torch.arange(vocab_per_lang, dtype=torch.long), persistent=False)

    # body = stock ConvASRDecoder.forward + fork multisoftmax gather
    @typecheck()
    def forward(self, encoder_output, language_ids=None):
        if self.is_adapter_available():
            encoder_output = encoder_output.transpose(1, 2)
            encoder_output = self.forward_enabled_adapters(encoder_output)
            encoder_output = encoder_output.transpose(1, 2)

        if language_ids is None and self.multisoftmax and not self._inference_sliced:
            ctx = self._active_language_ids  # set by the model's step context / streaming helper
            if ctx is not None:
                if ctx.numel() != encoder_output.size(0):
                    raise RuntimeError(
                        f"multisoftmax CTC head: the active language context has {ctx.numel()} entries but the batch "
                        f"has {encoder_output.size(0)} rows (stale context from an earlier decode?). Pass "
                        "language_ids, or call model.clear_inference_state() / set_inference_prompt_langs first."
                    )
                language_ids = ctx
        if self.multisoftmax and not self._inference_sliced:
            if language_ids is None:
                raise RuntimeError(_NO_CONTEXT.format(what="CTC head"))
            if language_ids.numel() != encoder_output.size(0):
                raise RuntimeError(f"multisoftmax CTC head: {language_ids.numel()} language ids for a batch of "
                                   f"{encoder_output.size(0)} rows.")
        logits = self.decoder_layers(encoder_output).transpose(1, 2)  # [B, T, V_total + 1]
        if self.multisoftmax and not self._inference_sliced:
            idx = self.lang_offsets[language_ids].unsqueeze(1) + self.local_arange  # [B, V_local]
            idx = torch.cat([idx, idx.new_full((idx.size(0), 1), self._num_classes - 1)], dim=1)
            logits = torch.gather(logits, 2, idx.unsqueeze(1).expand(-1, logits.size(1), -1))
        if self.temperature != 1.0:
            return torch.nn.functional.log_softmax(logits / self.temperature, dim=-1)
        return torch.nn.functional.log_softmax(logits, dim=-1)
