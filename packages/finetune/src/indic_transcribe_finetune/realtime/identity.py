"""Identity checks of a Realtime ``model_config.yaml`` against the local registry (no torch, no NeMo).

A fine-tune must not change the architecture, the language order, the per-language vocabulary size, the language
prompt indices, the seven attention contexts or the loss settings. ``config_problems`` lists every deviation.
"""
from __future__ import annotations

from typing import Any

from . import registry as R


def is_realtime_config(cfg: dict) -> bool:
    return str(cfg.get("target", "")).rsplit(".", 1)[-1] == R.EXPECTED_ARCH and bool(cfg.get("multisoftmax"))


def _get(d: Any, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def config_problems(cfg: dict) -> list[str]:
    p = []
    if str(cfg.get("target", "")).rsplit(".", 1)[-1] != R.EXPECTED_ARCH:
        p.append(f"target {cfg.get('target')!r} is not {R.EXPECTED_ARCH}")
    if cfg.get("multisoftmax") is not True:
        p.append("multisoftmax is not true: not a per-language-vocabulary model")
    langs = list((_get(cfg, "tokenizer", "langs") or {}).keys())
    if tuple(langs) != R.LANGUAGES:
        p.append(f"tokenizer.langs order {langs} != released order {list(R.LANGUAGES)} (the order is the vocabulary layout)")
    if _get(cfg, "tokenizer", "type") != "agg":
        p.append(f"tokenizer.type {_get(cfg, 'tokenizer', 'type')!r} != 'agg'")
    for sec, key in (("decoder", "vocab_size"), ("joint", "num_classes")):
        v = _get(cfg, sec, key)
        if v != R.VOCAB_SIZE:
            p.append(f"{sec}.{key} {v!r} != {R.VOCAB_SIZE}")
    v = _get(cfg, "aux_ctc", "decoder", "num_classes")
    if v != R.VOCAB_SIZE:
        p.append(f"aux_ctc.decoder.num_classes {v!r} != {R.VOCAB_SIZE}")
    for name, sec in (("decoder", _get(cfg, "decoder")), ("joint", _get(cfg, "joint")),
                      ("aux_ctc.decoder", _get(cfg, "aux_ctc", "decoder"))):
        sec = sec or {}
        if sec.get("multisoftmax") is not True or sec.get("vocab_per_lang") != R.VOCAB_PER_LANG \
                or sec.get("num_langs") != R.NUM_LANGS:
            p.append(f"{name}: expected multisoftmax=true, vocab_per_lang={R.VOCAB_PER_LANG}, num_langs={R.NUM_LANGS}; got "
                     f"{sec.get('multisoftmax')!r}, {sec.get('vocab_per_lang')!r}, {sec.get('num_langs')!r}")
    acs = _get(cfg, "encoder", "att_context_size")
    if [list(x) for x in (acs or [])] != [list(x) for x in R.ATT_CONTEXT_SIZES]:
        p.append(f"encoder.att_context_size {acs} != released {[list(x) for x in R.ATT_CONTEXT_SIZES]}")
    if _get(cfg, "encoder", "att_context_style") != R.ATT_CONTEXT_STYLE:
        p.append(f"encoder.att_context_style {_get(cfg, 'encoder', 'att_context_style')!r} != {R.ATT_CONTEXT_STYLE!r}")
    if _get(cfg, "encoder", "att_context_probs") is not None:
        p.append("encoder.att_context_probs is set in the model config (the release samples the contexts uniformly)")
    pd = _get(cfg, "model_defaults", "prompt_dictionary") or {}
    bad = {l: pd.get(l) for l in R.LANGUAGES if pd.get(l) != R.PROMPT_INDEX[l]}
    if bad:
        p.append(f"model_defaults.prompt_dictionary differs from the released language prompt indices for {bad}")
    if _get(cfg, "model_defaults", "num_prompts") != R.NUM_PROMPTS:
        p.append(f"model_defaults.num_prompts {_get(cfg, 'model_defaults', 'num_prompts')!r} != {R.NUM_PROMPTS}")
    fe = _get(cfg, "loss", "warprnnt_numba_kwargs", "fastemit_lambda")
    if fe != R.FASTEMIT_LAMBDA:
        p.append(f"loss.warprnnt_numba_kwargs.fastemit_lambda {fe!r} != released {R.FASTEMIT_LAMBDA}")
    cw = _get(cfg, "aux_ctc", "ctc_loss_weight")
    if cw != R.CTC_LOSS_WEIGHT:
        p.append(f"aux_ctc.ctc_loss_weight {cw!r} != released {R.CTC_LOSS_WEIGHT}")
    if _get(cfg, "decoding", "greedy", "use_cuda_graph_decoder") is not False:
        p.append("decoding.greedy.use_cuda_graph_decoder must be false: a captured CUDA graph keeps the language ids "
                 "of the batch it was captured on")
    return p


def nemo_is_realtime(path) -> bool:
    """True when the .nemo at ``path`` is a Realtime model (read from its config; False if unreadable)."""
    import tarfile

    import yaml

    from ..models.loader import _norm, _safe_members
    try:
        with tarfile.open(path, "r:*") as tf:
            m = next((m for m in _safe_members(tf) if _norm(m.name) == "model_config.yaml"), None)
            return m is not None and is_realtime_config(yaml.safe_load(tf.extractfile(m).read()) or {})
    except Exception:  # noqa: BLE001
        return False
