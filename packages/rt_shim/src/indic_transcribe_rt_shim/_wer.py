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
"""WER.update with multisoftmax language context.

PROVENANCE: behaviour of the fork's nemo/collections/asr/metrics/wer.py (`lang_ids` argument), but
implemented as a wrapper around the stock method: reference targets (language-local ids) are
shifted to global aggregate ids so stock `decode_ids_to_str` works, and the decoding object gets the
language context for hypothesis detokenization. No stock code is copied.
"""
from nemo.collections.asr.metrics.wer import WER

_orig_update = WER.update


def update(self, predictions, predictions_lengths, targets, targets_lengths, predictions_mask=None,
           input_ids=None, lang_ids=None, **kwargs):
    dec = self.decoding
    if lang_ids is None:
        lang_ids = getattr(dec, '_step_lang_ids', None)
    if lang_ids is None or not hasattr(dec, 'set_lang_context'):
        return _orig_update(self, predictions, predictions_lengths, targets, targets_lengths,
                            predictions_mask, input_ids, **kwargs)
    lang_ids = lang_ids.to(targets.device).long()
    targets = targets + (lang_ids * dec._vocab_per_lang).unsqueeze(1)
    dec.set_lang_context(lang_ids)
    try:
        return _orig_update(self, predictions, predictions_lengths, targets, targets_lengths,
                            predictions_mask, input_ids, **kwargs)
    finally:
        dec.set_lang_context(None)


def install():
    if WER.update is not update:
        WER.update = update
