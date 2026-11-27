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
"""Multisoftmax RNNT / CTC BPE decoding objects for STOCK NeMo.

PROVENANCE: classes RNNTBPEDecodingMultisoftmax / CTCBPEDecodingMultisoftmax are copied from the
Indic-Transcribe NeMo 3.1.0 fork (nemo/collections/asr/parts/submodules/{rnnt,ctc}_decoding.py);
only their constructor call changed. The fork adds an optional `blank_id` argument to the stock
RNNTBPEDecoding / CTCBPEDecoding constructors; stock has none, so `_init_rnnt_bpe` / `_init_ctc_bpe`
re-state the stock __init__ bodies (NeMo 3.1.0; same in 3.0.0) with blank_id = vocab_per_lang.
"""
from typing import List, Union

import torch
from nemo.collections.asr.parts.submodules import ctc_beam_decoding, rnnt_beam_decoding, tdt_beam_decoding
from nemo.collections.asr.parts.submodules.ctc_decoding import AbstractCTCDecoding, CTCBPEDecoding
from nemo.collections.asr.parts.submodules.rnnt_decoding import AbstractRNNTDecoding, RNNTBPEDecoding
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis, NBestHypotheses
from nemo.collections.asr.parts.utils.tokenizer_utils import extract_punctuation_from_vocab
from nemo.collections.common.tokenizers.aggregate_tokenizer import DummyTokenizer
from nemo.collections.common.tokenizers.tokenizer_spec import TokenizerSpec
from nemo.utils import logging


def _init_rnnt_bpe(self, decoding_cfg, decoder, joint, tokenizer, blank_id):
    if hasattr(tokenizer, 'supported_punctuation'):
        supported_punctuation = tokenizer.supported_punctuation
    else:
        supported_punctuation = extract_punctuation_from_vocab(tokenizer.vocab)
    self.tokenizer = tokenizer
    super(RNNTBPEDecoding, self).__init__(
        decoding_cfg=decoding_cfg, decoder=decoder, joint=joint, blank_id=blank_id,
        supported_punctuation=supported_punctuation,
    )
    if isinstance(self.decoding, rnnt_beam_decoding.BeamRNNTInfer) or isinstance(
        self.decoding, tdt_beam_decoding.BeamTDTInfer
    ):
        self.decoding.set_decoding_type('subword')


def _init_ctc_bpe(self, decoding_cfg, tokenizer, blank_id):
    self.tokenizer = tokenizer
    if hasattr(tokenizer, 'supported_punctuation'):
        supported_punctuation = tokenizer.supported_punctuation
    else:
        supported_punctuation = extract_punctuation_from_vocab(tokenizer.vocab)
    super(CTCBPEDecoding, self).__init__(
        decoding_cfg=decoding_cfg, blank_id=blank_id, supported_punctuation=supported_punctuation
    )
    if isinstance(self.decoding, ctc_beam_decoding.AbstractBeamCTCInfer):
        if hasattr(self.tokenizer.tokenizer, 'get_vocab'):
            vocab_dict = self.tokenizer.tokenizer.get_vocab()
            if isinstance(self.tokenizer.tokenizer, DummyTokenizer):
                vocab = vocab_dict
            else:
                vocab = list(vocab_dict.keys())
            self.decoding.set_vocabulary(vocab)
            self.decoding.set_tokenizer(tokenizer)
        else:
            logging.warning("Could not resolve the vocabulary of the tokenizer !")
        self.decoding.set_decoding_type('subword')


class RNNTBPEDecodingMultisoftmax(RNNTBPEDecoding):
    """
    Multi-softmax RNNT decoding for aggregate tokenizers.

    Hypotheses live in the per-language local id space (0..vocab_per_lang-1, blank = vocab_per_lang).
    Before detokenization, local ids are offset back to the global aggregate id space using a
    per-batch language context set via `set_lang_context` (one tokenizer-language index per sample,
    in batch row order), after which the standard aggregate `ids_to_text` machinery applies.
    """

    def __init__(self, decoding_cfg, decoder, joint, tokenizer: TokenizerSpec, vocab_per_lang: int):
        self._vocab_per_lang = vocab_per_lang
        self._ctx_lang_ids = None
        # Module handles for propagating the language context into greedy decoding: the joint's
        # gather path and the prediction network's local->global embedding shift both read it.
        self._decoder_module = decoder
        self._joint_module = joint
        _init_rnnt_bpe(self, decoding_cfg, decoder, joint, tokenizer, vocab_per_lang)

    def set_lang_context(self, lang_ids):
        """
        Sets (or clears, with None) the per-sample tokenizer-language indices for the next decode
        (batch row order). Also propagates the context to the joint and prediction networks, whose
        multisoftmax paths are driven by it during greedy decoding.
        """
        if lang_ids is None:
            self._ctx_lang_ids = None
            tensor_ids = None
        else:
            tensor_ids = torch.as_tensor(
                lang_ids if not isinstance(lang_ids, torch.Tensor) else lang_ids.detach(), dtype=torch.long
            ).flatten()
            self._ctx_lang_ids = [int(i) for i in tensor_ids]
        self._joint_module._active_language_ids = tensor_ids
        self._decoder_module._active_language_ids = tensor_ids

    def decode_hypothesis(self, hypotheses_list: List[Hypothesis]) -> List[Union[Hypothesis, NBestHypotheses]]:
        if self._ctx_lang_ids is None or len(self._ctx_lang_ids) < len(hypotheses_list):
            raise RuntimeError(
                "RNNTBPEDecodingMultisoftmax requires a language context; call set_lang_context(lang_ids) "
                "with one tokenizer-language index per sample before decoding."
            )
        for ind, hyp in enumerate(hypotheses_list):
            prediction = hyp.y_sequence
            if type(prediction) != list:
                prediction = prediction.tolist()

            offset = self._ctx_lang_ids[ind] * self._vocab_per_lang
            # Remove blanks and lift local ids to the global aggregate id space
            prediction = [p + offset for p in prediction if p != self.blank_id]

            hyp.text = self.decode_tokens_to_str_with_strip_punctuation(prediction)

            if self.compute_hypothesis_token_set:
                hyp.tokens = self.decode_ids_to_tokens(prediction)

        return hypotheses_list

    def decode_ids_to_str_lang(self, tokens: List[int], lang_idx: int) -> str:
        """Decodes local-space token ids of a known language into a string."""
        offset = int(lang_idx) * self._vocab_per_lang
        return self.decode_ids_to_str([t + offset for t in tokens])



class CTCBPEDecodingMultisoftmax(CTCBPEDecoding):
    """
    Multi-softmax CTC decoding for aggregate tokenizers.

    Decoder outputs live in the per-language local id space (0..vocab_per_lang-1,
    blank = vocab_per_lang). Blank/repeat collapsing therefore runs unchanged in the parent with
    `blank_id = vocab_per_lang`; only detokenization needs the language: local ids are offset back
    to the global aggregate id space using a per-batch language context set via `set_lang_context`
    (one tokenizer-language index per sample, in batch row order).
    """

    def __init__(self, decoding_cfg, tokenizer: TokenizerSpec, vocab_per_lang: int):
        self._vocab_per_lang = vocab_per_lang
        self._ctx_lang_ids = None
        self._current_offset = 0
        _init_ctc_bpe(self, decoding_cfg, tokenizer, vocab_per_lang)

    def set_lang_context(self, lang_ids):
        """Sets (or clears, with None) the per-sample tokenizer-language indices for the next decode."""
        self._ctx_lang_ids = None if lang_ids is None else [int(i) for i in lang_ids]

    def decode_hypothesis(
        self, hypotheses_list: List[Hypothesis], fold_consecutive: bool
    ) -> List[Union[Hypothesis, NBestHypotheses]]:
        if self._ctx_lang_ids is None or len(self._ctx_lang_ids) < len(hypotheses_list):
            raise RuntimeError(
                "CTCBPEDecodingMultisoftmax requires a language context; call set_lang_context(lang_ids) "
                "with one tokenizer-language index per sample before decoding."
            )
        results = []
        for ind in range(len(hypotheses_list)):
            self._current_offset = self._ctx_lang_ids[ind] * self._vocab_per_lang
            try:
                results.extend(super().decode_hypothesis(hypotheses_list[ind : ind + 1], fold_consecutive))
            finally:
                self._current_offset = 0
        return results

    def decode_tokens_to_str_with_strip_punctuation(self, tokens: List[int]) -> str:
        # Lift local ids to the global aggregate id space before detokenization
        return super().decode_tokens_to_str_with_strip_punctuation([t + self._current_offset for t in tokens])

    def decode_ids_to_str(self, tokens: List[int]) -> str:
        # Global aggregate ids: route each token to its language's sub-tokenizer
        return self.tokenizer.ids_to_text(tokens)

    def decode_ids_to_tokens(self, tokens: List[int]) -> List[str]:
        return super().decode_ids_to_tokens([t + self._current_offset for t in tokens])

    def decode_ids_to_str_lang(self, tokens: List[int], lang_idx: int) -> str:
        """Decodes local-space token ids of a known language into a string."""
        offset = int(lang_idx) * self._vocab_per_lang
        return self.decode_ids_to_str([t + offset for t in tokens])


# --- cache-aware streaming: per-sample CTC decode calls --------------------------------------------
# PROVENANCE: inference/ms_patch/sitecustomize.py of the release (same team). NeMo's
# conformer_stream_step decodes CTC one row at a time (batch of 1, in row order, B times per step),
# so the language of "the next call" must be tracked.
_orig_ctc_dpt = CTCBPEDecodingMultisoftmax.ctc_decoder_predictions_tensor


def _ctc_decoder_predictions_tensor(self, decoder_outputs, *a, **kw):
    ids = getattr(self, '_stream_ids', None)
    # rotate only while the installed context IS the stream context; an explicit set_lang_context() wins
    if ids is not None and len(ids) > 1 and decoder_outputs.size(0) == 1 and self._ctx_lang_ids == [int(i) for i in ids]:
        i = self._stream_k
        self._stream_k = (i + 1) % len(ids)
        self.set_lang_context([int(ids[i])])
        try:
            return _orig_ctc_dpt(self, decoder_outputs, *a, **kw)
        finally:
            self.set_lang_context(list(ids))
    return _orig_ctc_dpt(self, decoder_outputs, *a, **kw)


CTCBPEDecodingMultisoftmax.ctc_decoder_predictions_tensor = _ctc_decoder_predictions_tensor
