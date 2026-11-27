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
"""Prompt-index dataset that also emits language-local token ids and tokenizer-language ids.

PROVENANCE: fork's nemo/collections/asr/data/audio_to_text_lhotse_prompt_index.py (multisoftmax
branch of __init__/__getitem__), expressed as a subclass of the stock
LhotseSpeechToTextBpeDatasetWithPromptIndex. __getitem__ re-states the stock body (NeMo 3.1.0 =
3.0.0) plus the fork's local-id shift.
"""
import torch
from lhotse.dataset.collation import collate_vectors
from nemo.collections.asr.data import audio_to_text_lhotse_prompt_index as _m
from nemo.collections.common.tokenizers.aggregate_tokenizer import AggregateTokenizer

Stock = _m.LhotseSpeechToTextBpeDatasetWithPromptIndex


class LhotseSpeechToTextBpeDatasetWithPromptIndexMS(Stock):
    def __init__(self, tokenizer, cfg):
        super().__init__(tokenizer=tokenizer, cfg=cfg)
        self.multisoftmax = bool(cfg.get('multisoftmax', False))
        if self.multisoftmax:
            if not isinstance(tokenizer, AggregateTokenizer):
                raise ValueError("multisoftmax=true requires an aggregate tokenizer (tokenizer.type=agg)")
            self.lang_to_index = {lang: i for i, lang in enumerate(tokenizer.langs)}
            self.lang_offsets = dict(tokenizer.token_id_offset)

    def __getitem__(self, cuts):
        if not self.multisoftmax:
            return super().__getitem__(cuts)
        audio, audio_lens, cuts = self.load_audio(cuts)
        tokens = [torch.as_tensor(self.tokenizer(c.supervisions[0].text, c.supervisions[0].language)) for c in cuts]
        prompt_indices = torch.tensor([self._get_prompt_index_for_cut(c) for c in cuts], dtype=torch.long)
        langs = [c.supervisions[0].language for c in cuts]
        for lang in langs:
            if lang not in self.lang_to_index:
                raise ValueError(f"Sample language '{lang}' is not a tokenizer language: {sorted(self.lang_to_index)}")
        tokens = [t - self.lang_offsets[lang] for t, lang in zip(tokens, langs)]  # language-local ids
        language_ids = torch.tensor([self.lang_to_index[l] for l in langs], dtype=torch.long)
        token_lens = torch.tensor([t.size(0) for t in tokens], dtype=torch.long)
        tokens = collate_vectors(tokens, padding_value=0)
        return audio, audio_lens, tokens, token_lens, prompt_indices, language_ids
