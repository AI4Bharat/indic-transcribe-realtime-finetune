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
"""EncDecHybridRNNTCTCBPEModelWithPrompt with multisoftmax, as a subclass of the STOCK class.

PROVENANCE: multisoftmax parts of the fork's hybrid_rnnt_ctc_bpe_models_prompt.py
(_build_decoding_objects, set_inference_language / reset_inference_language, loss num_classes from
rnnt_models.py / hybrid_rnnt_ctc_models.py). NOT ported: the fork's OOM/failed-batch skip protocol
in training_step, predict_step language plumbing, and BLEU (null-object here, as in the fork's validation).
Training/validation steps are the STOCK ones, run inside a language-context manager.
"""
import contextlib

import torch
from omegaconf import OmegaConf, open_dict
from nemo.collections.asr.losses.ctc import CTCLoss
from nemo.collections.asr.losses.rnnt import RNNTLoss
from nemo.collections.asr.models import hybrid_rnnt_ctc_bpe_models_prompt as _stock_mod
from nemo.utils import logging

from ._decoding import CTCBPEDecodingMultisoftmax, RNNTBPEDecodingMultisoftmax

Stock = _stock_mod.EncDecHybridRNNTCTCBPEModelWithPrompt


class _NullBLEU:
    """BLEU has no language-context plumbing; the fork skips it under multisoftmax."""

    def update(self, *a, **k):
        pass

    def compute(self, return_all_metrics=False, prefix=""):
        z = torch.tensor(0.0)
        return {prefix + k: z for k in ('bleu_num', 'bleu_denom', 'bleu_pred_len', 'bleu_target_len', 'bleu')}

    def __init__(self, device_fn=None):
        self._device_fn = device_fn

    def _compute_bleu(self, *a, **k):      # called by the stock multi_validation_epoch_end; the result is logged with
        # sync_dist, so it must live on the model's device (a CPU tensor breaks the DDP all_reduce)
        return torch.zeros((), device=self._device_fn() if self._device_fn else None)

    def reset(self):
        pass


class EncDecHybridRNNTCTCBPEModelWithPrompt(Stock):
    def __init__(self, cfg, trainer=None):
        self.multisoftmax = bool(cfg.get('multisoftmax', False))
        self._active_inference_lang = None
        self._stream_lang_ids = None
        self._stream_langs_fresh = False
        self.vocab_per_lang = None
        self.num_langs = None
        if self.multisoftmax:
            j = cfg.joint
            if not j.get('vocab_per_lang') or not j.get('num_langs'):
                raise ValueError("multisoftmax=true needs joint/decoder/aux_ctc.decoder.{vocab_per_lang,num_langs} in the config")
            self.vocab_per_lang, self.num_langs = int(j.vocab_per_lang), int(j.num_langs)
        super().__init__(cfg=cfg, trainer=trainer)
        if self.multisoftmax:
            # Handles to full-vocabulary layers. Registered as sub-modules on purpose: the released
            # checkpoints store them as `_full_joint_out.*`, `_full_ctc_conv.*`, `_full_pred_embed.*`.
            self._full_joint_out = self.joint.joint_net[-1]
            self._full_ctc_conv = self.ctc_decoder.decoder_layers[0]
            self._full_pred_embed = self.decoder.prediction["embed"]

    # ------------------------------------------------------------------ decoding objects
    def initialize_prompt_feature(self):
        if not self.multisoftmax:
            return super().initialize_prompt_feature()
        super(Stock, self).initialize_prompt_feature()  # mixin: concat, num_prompts, prompt_kernel
        logging.info("Model with prompt feature (multisoftmax) has been initialized")
        # losses operate in the per-language local space (blank = vocab_per_lang)
        loss_name, loss_kwargs = self.extract_rnnt_loss_cfg(self.cfg.get("loss", None))
        self.loss = RNNTLoss(num_classes=self.vocab_per_lang, loss_name=loss_name, loss_kwargs=loss_kwargs,
                             reduction=self.cfg.get("rnnt_reduction", "mean_batch"))
        self.ctc_loss = CTCLoss(num_classes=self.vocab_per_lang, zero_infinity=True,
                                reduction=self.cfg.aux_ctc.get("ctc_reduction", "mean_batch"))
        self._build_decoding_objects()
        self.cur_decoder = "rnnt"

    def _build_decoding_objects(self):
        m = _stock_mod
        active = self._active_inference_lang
        if active is not None:
            tok = self.tokenizer.tokenizers_dict[active]
            self.decoding = m.RNNTBPEDecoding(decoding_cfg=self.cfg.decoding, decoder=self.decoder, joint=self.joint, tokenizer=tok)
        else:
            self.decoding = RNNTBPEDecodingMultisoftmax(
                decoding_cfg=self.cfg.decoding, decoder=self.decoder, joint=self.joint,
                tokenizer=self.tokenizer, vocab_per_lang=self.vocab_per_lang)
        self.wer = m.WER(decoding=self.decoding, batch_dim_index=0, use_cer=self.cfg.get('use_cer', False),
                         log_prediction=self.cfg.get('log_prediction', True), dist_sync_on_step=True)
        self._bleu = _NullBLEU(lambda: self.device)
        if self.joint.fuse_loss_wer:
            self.joint.set_loss(self.loss)
            self.joint.set_wer(self.wer)
        ctc_cfg = self.cfg.aux_ctc.get('decoding', None)
        if ctc_cfg is None:
            ctc_cfg = OmegaConf.structured(m.CTCBPEDecodingConfig)
            with open_dict(self.cfg.aux_ctc):
                self.cfg.aux_ctc.decoding = ctc_cfg
        if active is not None:
            self.ctc_decoding = m.CTCBPEDecoding(ctc_cfg, tokenizer=self.tokenizer.tokenizers_dict[active])
        else:
            self.ctc_decoding = CTCBPEDecodingMultisoftmax(ctc_cfg, tokenizer=self.tokenizer, vocab_per_lang=self.vocab_per_lang)
        self.ctc_wer = m.WER(decoding=self.ctc_decoding, use_cer=self.cfg.aux_ctc.get('use_cer', False),
                             dist_sync_on_step=True, log_prediction=self.cfg.get("log_prediction", False))

    def change_decoding_strategy(self, decoding_cfg=None, decoder_type=None, verbose=True):
        super().change_decoding_strategy(decoding_cfg=decoding_cfg, decoder_type=decoder_type, verbose=verbose)
        if self.multisoftmax:
            cur = self.cur_decoder
            self._build_decoding_objects()
            self.cur_decoder = cur

    # ------------------------------------------------------------------ dataloader
    def _setup_dataloader_from_config(self, config):
        if self.multisoftmax and config.get("use_lhotse") and config.get('initialize_prompt_feature', True):
            config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            config = self._ms_dataloader_config(config)
        return super()._setup_dataloader_from_config(config)

    @staticmethod
    def _ms_dataloader_config(config):
        """Dataloader config for the multisoftmax dataset. The stock prompt-index dataset falls back to prompt mode
        ``unified`` when ``default_prompt_mode`` is absent (as in transcribe()'s temporary config): a random half of
        the rows then get the ``auto`` prompt instead of their language. The language prompt is made the default."""
        with open_dict(config):
            config['multisoftmax'] = True
            if config.get('default_prompt_mode') is None:
                config['default_prompt_mode'] = 'langID'
        return config

    # ------------------------------------------------------------------ train / val under a language context
    @contextlib.contextmanager
    def _step_language_ctx(self, language_ids):
        mods = (self.decoder, self.joint, self.ctc_decoder)
        decs = (self.wer.decoding, self.ctc_wer.decoding)
        for m in mods:
            m._active_language_ids = language_ids
        for d in decs:
            d._step_lang_ids = language_ids
        try:
            yield
        finally:
            for m in mods:
                m._active_language_ids = None
            for d in decs:
                d._step_lang_ids = None
                if hasattr(d, 'set_lang_context'):
                    d.set_lang_context(None)

    def _split_language_ids(self, batch):
        if len(batch) != 6:
            raise ValueError(
                f"multisoftmax step expects a 6-tuple batch (audio, audio_len, tokens, token_len, prompt_indices, "
                f"language_ids) but got {len(batch)} elements: the dataloader was not built by this model "
                "(setup_training_data / setup_validation_data with use_lhotse=true)."
            )
        *rest, language_ids = batch
        return tuple(rest), language_ids.to(rest[0].device)

    def training_step(self, batch, batch_nb):
        if not self.multisoftmax:
            return super().training_step(batch, batch_nb)
        # a model left sliced by transcribe()/set_inference_language would compute the loss on detached
        # single-language copies of the output layers: the real parameters would get no gradient
        self.clear_inference_state()
        batch, language_ids = self._split_language_ids(batch)
        with self._step_language_ctx(language_ids):
            return super().training_step(batch, batch_nb)

    def validation_pass(self, batch, batch_idx, dataloader_idx):
        if not self.multisoftmax:
            return super().validation_pass(batch, batch_idx, dataloader_idx)
        self.clear_inference_state()
        batch, language_ids = self._split_language_ids(batch)
        with self._step_language_ctx(language_ids):
            return super().validation_pass(batch, batch_idx, dataloader_idx)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if not self.multisoftmax:
            return super().predict_step(batch, batch_idx, dataloader_idx)
        self.clear_inference_state()
        batch, language_ids = self._split_language_ids(batch)
        with self._step_language_ctx(language_ids):
            # the stock predict_step decodes outside WER, so the decoding objects need the context themselves
            self.decoding.set_lang_context(language_ids)
            self.ctc_decoding.set_lang_context(language_ids)
            try:
                return super().predict_step(batch, batch_idx, dataloader_idx)
            finally:
                self.decoding.set_lang_context(None)
                self.ctc_decoding.set_lang_context(None)

    # ------------------------------------------------------------------ streaming: languages scoped to one stream step
    def _install_stream_languages(self, ids):
        t = torch.tensor(ids, dtype=torch.long, device=next(self.parameters()).device)
        self.decoding.set_lang_context(t)  # joint + prediction net + detokenisation
        self.ctc_decoder._active_language_ids = t
        self.ctc_decoding._stream_ids = ids
        self.ctc_decoding._stream_k = 0
        self.ctc_decoding.set_lang_context(ids)

    def _remove_stream_languages(self):
        self.decoding.set_lang_context(None)
        self.ctc_decoding.set_lang_context(None)
        self.ctc_decoding._stream_ids = None
        self.ctc_decoding._stream_k = 0
        self.ctc_decoder._active_language_ids = None

    @staticmethod
    def _is_session_start(args, kwargs) -> bool:
        """True for the first step of a stream session: no previous hypotheses (RNNT) and no previous predictions (CTC),
        whether the stock arguments are passed by keyword or by position."""
        import inspect
        bound = inspect.signature(Stock.conformer_stream_step).bind_partial(None, *args, **kwargs).arguments
        return bound.get("previous_hypotheses") is None and bound.get("previous_pred_out") is None

    def conformer_stream_step(self, *args, **kwargs):
        """The per-stream languages given to ``set_inference_prompt_langs`` exist as a decoding context only for the
        duration of one stream step. Nothing is left installed afterwards, so a later offline forward or decode that
        sets no language fails closed instead of silently using the last streaming batch's languages."""
        if not self.multisoftmax or self._active_inference_lang is not None:
            return super().conformer_stream_step(*args, **kwargs)
        ids = self._stream_lang_ids
        if ids is None:
            raise RuntimeError("multisoftmax streaming needs the language of every stream: call "
                               "model.set_inference_prompt_langs([...]) for this batch (or set_inference_language(lang) "
                               "for single-language streaming) before conformer_stream_step.")
        sig = kwargs.get("processed_signal", args[0] if args else None)
        if sig is not None and sig.size(0) != len(ids):
            raise RuntimeError(f"multisoftmax streaming: {len(ids)} stream languages were set but the batch has "
                               f"{sig.size(0)} streams. Call set_inference_prompt_langs for this batch.")
        # A stream session starts with a step that has no previous hypotheses (RNNT) and no previous predictions (CTC).
        # The languages of one set_inference_prompt_langs() call serve exactly one session: a new session of the same
        # batch size without a new call would otherwise decode with the previous batch's languages, silently.
        if self._is_session_start(args, kwargs):
            if not self._stream_langs_fresh:
                raise RuntimeError("multisoftmax streaming: a new stream session started but set_inference_prompt_langs() "
                                   "was not called for it; the languages of the previous session are never reused. Call "
                                   "model.set_inference_prompt_langs([...]) before the first conformer_stream_step of every batch.")
            self._stream_langs_fresh = False
        self._install_stream_languages(ids)
        try:
            return super().conformer_stream_step(*args, **kwargs)
        finally:
            self._remove_stream_languages()

    def clear_inference_state(self):
        """Drop every inference-time language state: the single-language slice, per-stream prompts and the
        per-stream decoding context. Training and validation call this first; call it yourself after streaming
        decodes if the model is reused for anything else."""
        if not self.multisoftmax:
            return
        self.reset_inference_language()
        self._inference_prompt_indices = None
        for m in (self.decoder, self.joint, self.ctc_decoder):
            m._active_language_ids = None
        for d in (self.decoding, self.ctc_decoding):
            if hasattr(d, 'set_lang_context'):
                d.set_lang_context(None)
            d._step_lang_ids = None
        self.ctc_decoding._stream_ids = None
        self.ctc_decoding._stream_k = 0
        self._stream_lang_ids = None
        self._stream_langs_fresh = False

    # ------------------------------------------------------------------ inference helpers
    def set_inference_language(self, lang: str):
        """Slice the language's block (+ shared blank) out of the full output layers -> plain 257-class model."""
        if not self.multisoftmax:
            raise ValueError("set_inference_language() requires multisoftmax=true")
        if lang not in self.tokenizer.tokenizers_dict:
            raise ValueError(f"Unknown language '{lang}'. Available: {sorted(self.tokenizer.tokenizers_dict)}")
        if self._active_inference_lang == lang:
            return
        off = self.tokenizer.token_id_offset[lang]
        v, vt = self.vocab_per_lang, self.tokenizer.vocab_size

        def rows(w):
            return torch.cat([w[off:off + v], w[vt:vt + 1]])

        full = self._full_joint_out
        s = torch.nn.Linear(full.in_features, v + 1, bias=full.bias is not None, device=full.weight.device, dtype=full.weight.dtype)
        with torch.no_grad():
            s.weight.copy_(rows(full.weight))
            if full.bias is not None:
                s.bias.copy_(rows(full.bias))
        self.joint.joint_net[-1] = s
        self.joint._inference_sliced = True

        conv = self._full_ctc_conv
        sc = torch.nn.Conv1d(conv.in_channels, v + 1, kernel_size=1, bias=conv.bias is not None, device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            sc.weight.copy_(rows(conv.weight))
            if conv.bias is not None:
                sc.bias.copy_(rows(conv.bias))
        self.ctc_decoder.decoder_layers[0] = sc
        self.ctc_decoder._inference_sliced = True
        self.ctc_decoder._num_classes = v + 1

        emb = self._full_pred_embed
        se = torch.nn.Embedding(v + 1, emb.embedding_dim, padding_idx=v if emb.padding_idx is not None else None,
                                device=emb.weight.device, dtype=emb.weight.dtype)
        with torch.no_grad():
            se.weight.copy_(rows(emb.weight))
        self.decoder.prediction["embed"] = se
        self.decoder._inference_sliced = True
        self.decoder.blank_idx = v
        self.decoder.vocab_size = v
        self._active_inference_lang = lang
        self._build_decoding_objects()

    def reset_inference_language(self):
        if not self.multisoftmax or self._active_inference_lang is None:
            return
        self.joint.joint_net[-1] = self._full_joint_out
        self.joint._inference_sliced = False
        self.ctc_decoder.decoder_layers[0] = self._full_ctc_conv
        self.ctc_decoder._inference_sliced = False
        self.ctc_decoder._num_classes = self.tokenizer.vocab_size + 1
        self.decoder.prediction["embed"] = self._full_pred_embed
        self.decoder._inference_sliced = False
        self.decoder.blank_idx = self.tokenizer.vocab_size
        self.decoder.vocab_size = self.tokenizer.vocab_size
        self._active_inference_lang = None
        self._build_decoding_objects()

    # ------------------------------------------------------------------ alias invariant of the full-vocabulary layers
    def _alias_pairs(self):
        """(alias prefix, module-path prefix) of the three full-vocabulary layers: one tensor, two state-dict names."""
        return (("_full_joint_out", f"joint.joint_net.{len(self.joint.joint_net) - 1}"),
                ("_full_ctc_conv", "ctc_decoder.decoder_layers.0"), ("_full_pred_embed", "decoder.prediction.embed"))

    def state_dict(self, *args, **kwargs):
        """Always the FULL layers under both names, even while sliced to one language. Lightning collects the state
        dict before ``on_save_checkpoint`` runs, so resetting there is too late for a checkpoint written while sliced."""
        sd = super().state_dict(*args, **kwargs)
        if self.multisoftmax and self._active_inference_lang is not None:
            prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
            for alias, path in self._alias_pairs():
                for k in [k for k in sd if k.startswith(prefix + alias + ".")]:
                    sd[prefix + path + k[len(prefix + alias):]] = sd[k]
        return sd

    def load_state_dict(self, state_dict, *args, **kwargs):
        """One source of truth on load: the two names of a full-vocabulary tensor must agree. A state that carries
        only one of them (a name-filtered or de-duplicated file) gets the twin filled in, so load order can never
        leave a stale copy behind; twins that differ are refused."""
        if self.multisoftmax:
            self.reset_inference_language()
            state_dict = dict(state_dict)
            for alias, path in self._alias_pairs():
                for a in [k for k in list(state_dict) if k.startswith(alias + ".") or k.startswith(path + ".")]:
                    b = (path + a[len(alias):]) if a.startswith(alias + ".") else (alias + a[len(path):])
                    if b not in state_dict:
                        state_dict[b] = state_dict[a]
                    elif state_dict[a].shape != state_dict[b].shape or not torch.equal(state_dict[a], state_dict[b]):
                        raise RuntimeError(f"state dict is inconsistent: {a} and {b} name the same full-vocabulary tensor "
                                           "but hold different values (a partial export merged into a base state?).")
        return super().load_state_dict(state_dict, *args, **kwargs)

    def on_validation_start(self):
        self.clear_inference_state()
        return super().on_validation_start() if hasattr(super(), "on_validation_start") else None

    def on_validation_end(self):
        self.clear_inference_state()
        return super().on_validation_end() if hasattr(super(), "on_validation_end") else None

    def on_save_checkpoint(self, checkpoint):
        if self.multisoftmax and self._active_inference_lang is not None:
            self.reset_inference_language()
        return super().on_save_checkpoint(checkpoint)

    def save_to(self, save_path):
        if self.multisoftmax and self._active_inference_lang is not None:
            self.reset_inference_language()
        return super().save_to(save_path)

    def transcribe(self, audio, *args, **kwargs):
        if self.multisoftmax:
            tl = kwargs.get('target_lang')
            oc = kwargs.get('override_config')
            tl = tl or (getattr(oc, 'target_lang', None) if oc is not None else None)
            if tl in (None, 'auto'):
                raise ValueError("multisoftmax models need an explicit target_lang (a tokenizer language)")
            self._check_transcribe_input(audio, tl)
            previous = self._active_inference_lang
            modes = [(m, m.training) for m in self.modules()]
            self.set_inference_language(tl)
            try:
                return super().transcribe(audio, *args, **kwargs)
            finally:      # never leave the model sliced behind the caller's back, nor (when stock transcribe raises
                # half-way) with the encoder in training mode: later decodes would run with dropout
                for m, was_training in modes:
                    m.training = was_training
                if previous is None:
                    self.reset_inference_language()
                else:
                    self.set_inference_language(previous)
        return super().transcribe(audio, *args, **kwargs)

    @staticmethod
    def _check_transcribe_input(audio, target_lang):
        """transcribe() is a single-language API. A list of file paths fails inside stock NeMo (no language reaches
        the aggregate tokenizer), and a manifest with rows of other languages would be decoded with ``target_lang``'s
        vocabulary: both are refused here with the way out."""
        import json
        items = [audio] if isinstance(audio, str) else list(audio) if isinstance(audio, (list, tuple)) else []
        paths = [a for a in items if isinstance(a, str)]
        manifests = [a for a in paths if a.endswith((".json", ".jsonl"))]
        if paths and len(manifests) != len(paths):
            raise ValueError("transcribe() of this model does not take audio file paths: pass a JSON-lines manifest whose rows "
                             "have audio_filepath, duration, text and target_lang, or numpy arrays; the fine-tuning toolkit's "
                             "`itf rt-transcribe` decodes a list of files in one language.")
        for m in manifests:
            with open(m, encoding="utf-8") as f:
                langs = {(json.loads(x).get("target_lang") or json.loads(x).get("lang")) for x in f if x.strip()}
            other = sorted(str(l) for l in langs if l != target_lang)
            if other:
                raise ValueError(f"transcribe(target_lang={target_lang!r}) got a manifest with rows of {other}: every row would be "
                                 "decoded with one language's vocabulary. Split the manifest by language.")

    def set_inference_prompt_langs(self, langs, strict=False):
        """Per-stream prompts (+ per-stream decoding language for cache-aware streaming)."""
        super().set_inference_prompt_langs(langs, strict=strict)
        if not self.multisoftmax:
            return
        # per-stream languages take precedence over an earlier single-language slice: keeping the slice would
        # decode every stream with that one language's vocabulary
        self.reset_inference_language()
        tl = list(self.tokenizer.langs)
        bad = [l for l in langs if l not in tl]
        if bad:
            raise ValueError(f"manifest langs not in tokenizer.langs: {sorted(set(map(str, bad)))}")
        # only remembered here; installed for the duration of each conformer_stream_step (see there)
        self._stream_lang_ids = [tl.index(l) for l in langs]
        self._stream_langs_fresh = True      # consumed by the first step of the next stream session


# keep the stock dotted path in saved configs / `target`
EncDecHybridRNNTCTCBPEModelWithPrompt.__module__ = Stock.__module__
EncDecHybridRNNTCTCBPEModelWithPrompt.__qualname__ = Stock.__qualname__
