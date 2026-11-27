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
"""PromptStreamingMixin additions: per-stream language prompts (needed by the streaming script).

PROVENANCE: fork's nemo/collections/asr/parts/mixins/mixins.py (`prompt_index_for_lang`,
`set_inference_prompt_langs`, per-stream branch of `_apply_prompt_to_encoded`). Stock NeMo only
supports one prompt for the whole batch.
"""
from typing import List, Optional

import torch
from nemo.collections.asr.parts.mixins.mixins import PromptStreamingMixin as M
from nemo.utils import logging


def prompt_index_for_lang(self, lang: Optional[str], strict: bool = False) -> int:
    prompt_dict = self.cfg.model_defaults.get('prompt_dictionary', {}) or {}
    if lang is not None and lang in prompt_dict:
        return int(prompt_dict[lang])
    if strict or 'auto' not in prompt_dict:
        raise ValueError(f"Unknown target language {lang!r}; not a key of model_defaults.prompt_dictionary.")
    unknown = getattr(self, '_inference_unknown_langs', None)
    if unknown is None:
        unknown = self._inference_unknown_langs = set()
    if lang not in unknown:
        unknown.add(lang)
        logging.warning(f"Language {lang!r} not in prompt_dictionary; using 'auto' prompt.")
    return int(prompt_dict['auto'])


def set_inference_prompt_langs(self, langs: List[Optional[str]], strict: bool = False):
    indices = [self.prompt_index_for_lang(lang, strict=strict) for lang in langs]
    if self.num_prompts is not None and indices and max(indices) >= self.num_prompts:
        raise ValueError(f"Prompt index {max(indices)} is out of range for num_prompts={self.num_prompts}.")
    self._inference_prompt_indices = torch.tensor(indices, dtype=torch.long)


_orig_set_prompt = M.set_inference_prompt


def set_inference_prompt(self, target_lang: str):
    _orig_set_prompt(self, target_lang)
    self._inference_prompt_indices = None


def _apply_prompt_to_encoded(self, encoded):
    per_stream = getattr(self, '_inference_prompt_indices', None)
    if not self.concat or (per_stream is None and not hasattr(self, '_inference_prompt_index')):
        return encoded
    encoded = encoded.transpose(1, 2)  # (B, D, T) -> (B, T, D)
    batch_size, time_steps, _ = encoded.shape
    prompt = torch.zeros(batch_size, time_steps, self.num_prompts, dtype=encoded.dtype, device=encoded.device)
    if per_stream is not None:
        if len(per_stream) != batch_size:
            raise ValueError(f"{len(per_stream)} per-stream prompt languages set but batch has {batch_size} streams.")
        idx = per_stream.to(device=encoded.device)
    else:
        idx = torch.full((batch_size,), self._inference_prompt_index, dtype=torch.long, device=encoded.device)
    prompt.scatter_(2, idx.view(batch_size, 1, 1).expand(-1, time_steps, -1), 1.0)
    out_dtype = encoded.dtype
    encoded = self.prompt_kernel(torch.cat([encoded, prompt], dim=-1)).to(out_dtype)
    return encoded.transpose(1, 2)


def install():
    M.prompt_index_for_lang = prompt_index_for_lang
    M.set_inference_prompt_langs = set_inference_prompt_langs
    M.set_inference_prompt = set_inference_prompt
    M._apply_prompt_to_encoded = _apply_prompt_to_encoded
