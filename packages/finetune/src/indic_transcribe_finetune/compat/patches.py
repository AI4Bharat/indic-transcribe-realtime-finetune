"""Reproduction of the lab NeMo-fork behaviours on stock NeMo 3.x (D-2). All NeMo imports lazy.

Each ``apply_*`` is idempotent and marks what it touched with ``__itf_patched__`` so the
capability probes can verify it. Written against the NeMo 3.0.0 source layout; NEEDS
verification on 3.1.0 / the cluster container (see tests/nemo).
"""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

CMT_MODULE = "nemo.collections.common.tokenizers.canary_multilingual_tokenizer"
ROMANIZED_TRUE = "<|romanized|>"
ROMANIZED_FALSE = "<|noromanized|>"
#: lab fork: dataset filter threshold = decoder max_seq - 14 (room for prompt/special tokens)
MAX_TOKEN_LEN_MARGIN = 14


def _mark(obj):
    obj.__itf_patched__ = True
    return obj


# 1. aggregate_tokenizer ---------------------------------------------------------------
def apply_aggregate_tokenizer():
    """Register CanaryMultilingualTokenizer under the dotted path the .nemo config references."""
    if CMT_MODULE in sys.modules and hasattr(sys.modules[CMT_MODULE], "CanaryMultilingualTokenizer"):
        return sys.modules[CMT_MODULE].CanaryMultilingualTokenizer
    src = Path(__file__).with_name("cmt_tokenizer.py")
    spec = importlib.util.spec_from_file_location(CMT_MODULE, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[CMT_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(CMT_MODULE, None)
        raise
    return mod.CanaryMultilingualTokenizer


# 2. romanized_prompt_slot -------------------------------------------------------------
def apply_romanized_prompt_slot():
    """canary2 gains a ``romanized`` slot after ``itn``; absent slot defaults to <|noromanized|>."""
    from lhotse import MonoCut
    from lhotse.cut import Cut, MixedCut
    from lhotse.utils import ifnone

    from nemo.collections.common.data.prompt_fn import registered_prompt_format_fn
    from nemo.collections.common.prompts import canary2 as c2
    from nemo.collections.common.prompts.formatter import Modality
    from nemo.collections.common.tokenizers.canary_tokenizer import CANARY_EOS, CANARY_SPECIAL_TOKENIZER, CanaryTokenizer

    F = c2.Canary2PromptFormatter
    if getattr(F, "__itf_patched__", False):
        return
    tmpl = copy.deepcopy(F.TEMPLATE)
    old = tmpl["user"]["template"]
    if "|itn||timestamp|" not in old:
        raise RuntimeError(f"unexpected canary2 user template, cannot add romanized slot: {old!r}")
    tmpl["user"]["template"] = old.replace("|itn||timestamp|", "|itn||romanized||timestamp|")
    slots = tmpl["user"]["slots"]
    new_slots = {}
    for k, v in slots.items():
        new_slots[k] = v
        if k == "itn":
            new_slots["romanized"] = Modality.TextLiteral(
                *({"romanized", ROMANIZED_TRUE} | {"noromanized", ROMANIZED_FALSE} | c2.BOOL_TRUE | c2.BOOL_FALSE))
    tmpl["user"]["slots"] = new_slots
    F.TEMPLATE = tmpl

    orig_map = c2.map_manifest_values_to_special_tokens

    def map_values(slot_values):
        sv = dict(slot_values)
        if "romanized" in sv and sv["romanized"] not in (ROMANIZED_TRUE, ROMANIZED_FALSE):
            sv["romanized"] = ROMANIZED_TRUE if sv["romanized"] in ("yes", "1", "True", "true", "romanized") else ROMANIZED_FALSE
        return orig_map(sv)

    c2.map_manifest_values_to_special_tokens = map_values
    # encode_turn resolves the module-level name at call time, so the rebinding above is live.

    def canary2(cut, prompt):
        if isinstance(cut, MixedCut):
            cut = cut._first_non_padding_cut
        if not isinstance(cut, MonoCut):
            raise TypeError(f"Expected a single-channel cut (MonoCut/MixedCut), got: {cut=}")
        missing = {"source_lang", "target_lang"} - set(cut.custom)
        if missing:
            raise RuntimeError(f"cut {cut.id} is missing manifest keys: {sorted(missing)}")
        optional = {"decodercontext": "", "emotion": "<|emo:undefined|>", "itn": "<|noitn|>",
                    "romanized": ROMANIZED_FALSE, "timestamp": "<|notimestamp|>",
                    "diarize": "<|nodiarize|>", "pnc": "<|pnc|>"}
        slots = {s: cut.custom[s] for s in ("source_lang", "target_lang")}
        slots[prompt.PROMPT_LANGUAGE_SLOT] = CANARY_SPECIAL_TOKENIZER
        for k, v in optional.items():
            slots[k] = cut.custom[k] if k in cut.custom else v
        # lang fallback (fork): supervision language, else custom lang, else target_lang
        lang = ifnone(cut.supervisions[0].language, cut.custom.get("lang", cut.custom.get("target_lang")))
        text = " ".join(s.text for s in cut.supervisions if s.text is not None)
        ans = prompt.encode_dialog([
            dict(role="user", slots=slots),
            dict(role="assistant", slots={"text": text, prompt.PROMPT_LANGUAGE_SLOT: lang}),
        ])
        eos = prompt.tokenizer.eos if isinstance(prompt.tokenizer, CanaryTokenizer) \
            else prompt.tokenizer.token_to_id(CANARY_EOS)
        assert eos > -1 and ans["answer_ids"][-1].item() == eos, "answer_ids must end with EOS"
        ans["answer_ids"] = ans["answer_ids"][:-1]
        return ans

    registered_prompt_format_fn(Cut, F)(canary2)
    c2.canary2 = canary2
    _mark(F)


# 3. lang_fallback ---------------------------------------------------------------------
def apply_lang_fallback():
    """tokenize(): supervision.language missing -> cut.custom['lang']."""
    from lhotse.cut import Cut
    from nemo.collections.common.data.lhotse import dataloader as dl

    if getattr(dl.tokenize, "__itf_patched__", False):
        return
    orig = dl.tokenize

    def tokenize(example, tokenizer):
        if isinstance(example, Cut):
            lang = (example.custom or {}).get("lang")
            if lang:
                for s in example.supervisions:
                    if s.language is None:
                        s.language = lang
        return orig(example, tokenizer)

    dl.tokenize = _mark(tokenize)


# 4. max_token_len_filter --------------------------------------------------------------
def apply_max_token_len_filter():
    """Drop cuts whose prompt+answer exceeds ``ds.max_token_len`` (set from decoder max_seq - 14).

    The lab fork passed the limit to PromptedAudioToTextLhotseDataset; here the dataset's
    ``__getitem__`` filters its CutSet. Filtered counts are logged (bounded, never silent).
    At least one cut is always kept so a batch is never empty.
    """
    from nemo.collections.asr.data import audio_to_text_lhotse_prompted as m
    from nemo.collections.common.data.prompt_fn import apply_prompt_format_fn
    from nemo.utils import logging

    D = m.PromptedAudioToTextLhotseDataset
    if getattr(D, "__itf_patched__", False):
        return
    orig = D.__getitem__
    D.max_token_len = None
    D.n_dropped_long = 0

    def getitem(self, cuts):
        limit = self.max_token_len
        if limit:
            def n_tokens(c):
                if hasattr(c, "input_ids"):
                    return len(c.input_ids)
                return len(apply_prompt_format_fn(c, self.prompt)["input_ids"])
            keep = [c for c in cuts if n_tokens(c) <= limit]
            dropped = len(cuts) - len(keep)
            if dropped:
                self.n_dropped_long += dropped
                logging.warning(f"max_token_len={limit}: dropped {dropped} cut(s) (total {self.n_dropped_long})")
                cuts = type(cuts).from_cuts(keep if keep else [cuts[0]])
        return orig(self, cuts)

    D.__getitem__ = getitem
    _mark(D)


def set_max_token_len(model) -> int:
    """Set the dataset limit from the model's decoder (fork rule: max_seq - 14)."""
    from nemo.collections.asr.data import audio_to_text_lhotse_prompted as m
    limit = int(model.transf_decoder.max_sequence_length) - MAX_TOKEN_LEN_MARGIN
    m.PromptedAudioToTextLhotseDataset.max_token_len = limit
    return limit


# 5. casefold_validation_wer -----------------------------------------------------------
def apply_casefold_validation_wer():
    """Validation WER/CER lower-cases hypothesis and reference (affects checkpoint selection)."""
    from nemo.collections.asr.metrics import wer

    if getattr(wer.edit_distance, "__itf_patched__", False):
        return
    orig = wer.edit_distance

    def edit_distance(ref, hyp, *a, **kw):
        return orig([x.lower() for x in ref], [x.lower() for x in hyp], *a, **kw)

    wer.edit_distance = _mark(edit_distance)


# 6. multisoftmax_overlay (realtime family) ----------------------------------------------
def apply_multisoftmax_overlay():
    from .realtime import apply_overlay
    apply_overlay()


APPLIERS = {
    "multisoftmax_overlay": apply_multisoftmax_overlay,
    "aggregate_tokenizer": apply_aggregate_tokenizer,
    "romanized_prompt_slot": apply_romanized_prompt_slot,
    "lang_fallback": apply_lang_fallback,
    "max_token_len_filter": apply_max_token_len_filter,
    "casefold_validation_wer": apply_casefold_validation_wer,
}
