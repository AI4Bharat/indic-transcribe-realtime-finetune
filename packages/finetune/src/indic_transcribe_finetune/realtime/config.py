"""Realtime config checks and the NeMo model-config sections derived from a run config (no torch, no NeMo)."""
from __future__ import annotations

import copy

from omegaconf import DictConfig, OmegaConf

from ..errors import ConfigError, ModelValidationError
from . import registry as R

REGIMES = ("adapter_lang_gated", "adapter_linear", "heads_only", "encoder_top_n", "full_ft")
#: data sources exercised for this family; SHAR and lhotse input_cfg are not (the prompt-index dataset needs the
#: language on the supervision and in the manifest field, which has only been checked for NeMo manifests)
DATA_SOURCES = ("manifest_filepath", "tarred")
#: sections of the released model config that user ``model_overrides`` may touch
MUTABLE_SECTIONS = ("train_ds", "validation_ds", "optim")
_PROMPT_KEYS = ("prompt_dictionary", "num_prompts", "subsampling_factor", "prompt_mode_field", "default_prompt_mode",
                "unified_auto_ratio")


def att_context_probs(cfg: DictConfig) -> list[float] | None:
    """Validated ``realtime.att_context_probs`` (None = uniform over the seven contexts)."""
    probs = cfg.realtime.get("att_context_probs")
    if probs is None:
        return None
    probs = [float(x) for x in probs]
    if len(probs) != len(R.ATT_CONTEXT_SIZES) or any(x < 0 for x in probs) or abs(sum(probs) - 1.0) > 1e-6:
        raise ConfigError(f"realtime.att_context_probs must be {len(R.ATT_CONTEXT_SIZES)} non-negative numbers summing to 1 "
                          f"(one per context {[list(c) for c in R.ATT_CONTEXT_SIZES]}); got {probs}")
    return probs


def eval_lookaheads(values, all_lookaheads: bool = False) -> list[int]:
    if all_lookaheads:
        return list(R.LOOKAHEADS)
    out = [int(v) for v in (values or R.default_lookaheads())]
    bad = [v for v in out if v not in R.LOOKAHEADS]
    if bad or not out or len(set(out)) != len(out):
        raise ConfigError(f"lookaheads must be distinct values from {list(R.LOOKAHEADS)} (right context in 80 ms frames); got {out}")
    return out


def eval_decoders(values) -> list[str]:
    out = [str(v) for v in (values or R.DECODERS)]
    bad = [v for v in out if v not in R.DECODERS]
    if bad or not out or len(set(out)) != len(out):
        raise ConfigError(f"decoders must be distinct values from {list(R.DECODERS)}; got {out}")
    return out


def validate_realtime(cfg: DictConfig, data_source: str) -> tuple[list[str], list[str]]:
    """Realtime-only preflight. Returns (flags, warnings); raises ConfigError."""
    flags, warnings = [], []
    if cfg.regime.name not in REGIMES:
        raise ConfigError(f"regime {cfg.regime.name!r} is not a realtime regime; available: {list(REGIMES)}")
    if data_source not in DATA_SOURCES:
        raise ConfigError(f"data source {data_source!r} is not supported for the realtime model in v1; use one of "
                          f"{list(DATA_SOURCES)} (NeMo JSONL manifest, or NeMo tarred shards)")
    if any(cfg.data.get("mode_share") or {}):
        raise ConfigError("data.mode_share does not apply to the realtime model (it has one output mode)")
    langs = list(cfg.data.get("languages") or [])
    if not langs:
        raise ConfigError("data.languages is required for the realtime model: list every language present in the "
                          f"training data (codes from {list(R.LANGUAGES)}). It scopes output-row protection and certification.")
    if len(set(langs)) != len(langs):
        raise ConfigError(f"data.languages has duplicates: {langs}")
    if list(cfg.adapter.locations) != ["encoder"]:
        raise ConfigError(f"adapter.locations must be [encoder] for the realtime model; got {list(cfg.adapter.locations)}")
    n = cfg.realtime.encoder_top_n
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ConfigError(f"realtime.encoder_top_n must be a positive integer; got {n!r}")
    probs = att_context_probs(cfg)
    if probs is not None and len(set(probs)) > 1:
        flags.append("lookahead_specialised")
        warnings.append(f"realtime.att_context_probs={probs} is not uniform: the model will be specialised to some lookaheads; "
                        "evaluate ALL seven before claiming anything about the others")
    eval_lookaheads(cfg.realtime.validation_lookaheads)
    if cfg.regime.name != "adapter_lang_gated":
        warnings.append(f"regime {cfg.regime.name} changes parameters shared by all 27 languages: every language is affected, "
                        "and nothing may be claimed about the others without the forgetting certification on them "
                        "(only adapter_lang_gated leaves other languages unchanged)")
    eval_lookaheads(cfg.realtime.eval.lookaheads)
    eval_decoders(cfg.realtime.eval.decoders)
    if cfg.train.monitor != "val_wer_avg":
        raise ConfigError("train.monitor must be val_wer_avg for the realtime model: the mean RNNT WER over every "
                          "validation manifest at every lookahead in realtime.validation_lookaheads (full-utterance decode "
                          "under the chunked mask; a proxy for streaming, which `itf eval` measures)")
    if not cfg.realtime.protect_unseen_language_rows and cfg.regime.name != "adapter_linear" and cfg.optim.weight_decay:
        warnings.append("realtime.protect_unseen_language_rows=false with weight decay: output rows of languages absent "
                        "from the data will shrink although they receive no gradient")
    return flags, warnings


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v


def compute_model_overrides(cfg: DictConfig, model_config: dict) -> dict:
    """train_ds / validation_ds / optim for NeMo, built from the run config. The language-prompt keys are copied
    from the released config; dataset paths and sampling keys of the release are never reused."""
    d, p = cfg.data, cfg.preset
    rel_train, rel_val = model_config.get("train_ds") or {}, model_config.get("validation_ds") or {}
    tarred = d.tarred.tarred_audio_filepaths is not None
    train_ds = {k: rel_train[k] for k in _PROMPT_KEYS if k in rel_train}
    train_ds.update({
        "use_lhotse": True, "sample_rate": int(model_config.get("sample_rate", 16000)), "lang_field": "target_lang",
        "manifest_filepath": _plain(d.tarred.manifest_filepath if tarred else d.manifest_filepath),
        "tarred_audio_filepaths": _plain(d.tarred.tarred_audio_filepaths) if tarred else None,
        "is_tarred": tarred, "shard_manifests": False, "is_concat": False, "defer_setup": False,
        "skip_missing_manifest_entries": True,
        "max_duration": p.max_duration, "min_duration": rel_train.get("min_duration", 0.025),
        "batch_duration": p.batch_duration, "batch_size": p.max_cuts, "shuffle": True, "num_workers": 4,
        "pin_memory": True, "seed": cfg.run.seed})
    val = {k: rel_val[k] for k in _PROMPT_KEYS if k in rel_val}
    val.update({"use_lhotse": True, "sample_rate": int(model_config.get("sample_rate", 16000)), "lang_field": "target_lang",
                "manifest_filepath": _plain(d.validation_manifest), "batch_size": int(cfg.realtime.validation_batch_size),
                "shuffle": False, "num_workers": 2, "pin_memory": True, "use_start_end_token": True, "use_bucketing": False})
    optim = {"name": cfg.optim.name, "lr": cfg.optim.lr, "betas": list(cfg.optim.betas), "eps": cfg.optim.eps,
             "weight_decay": cfg.optim.weight_decay,
             "sched": {"name": cfg.optim.sched.name, "warmup_ratio": cfg.optim.sched.warmup_ratio, "warmup_steps": None,
                       "min_lr": cfg.optim.lr * cfg.optim.sched.min_lr_ratio, "max_steps": cfg.train.max_steps}}
    from ..config.resolve import _map_style
    if _map_style(train_ds):
        # Same rule as the Core/Flex runtime (config.resolve.compute_model_overrides, which explains the failure): a flat
        # manifest is split across DDP ranks by lhotse, which needs ONE shuffle seed on every rank; NeMo's default
        # shard_seed is a different true-random seed per process. Tarred sources are per-rank streams: left alone.
        train_ds["shard_seed"] = int(cfg.run.seed)
    ov = {"train_ds": train_ds, "validation_ds": val, "optim": optim}
    user = _plain(cfg.model_overrides) if cfg.get("model_overrides") else {}
    bad = [k for k in user if k not in MUTABLE_SECTIONS]
    if bad:
        raise ModelValidationError(f"model_overrides may only change {list(MUTABLE_SECTIONS)} for the realtime model; got {bad}. "
                                   "Architecture, tokenizers, losses and decoding come from the .nemo; SpecAugment is set with "
                                   "the top-level spec_augment section.")
    out = OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(ov), OmegaConf.create(user)), resolve=True)
    tds = out["train_ds"]
    if _map_style(tds) and tds.get("use_bucketing"):
        # concurrent bucketing fills buckets from a background thread: every rank cuts a different batch sequence
        if (user.get("train_ds") or {}).get("concurrent_bucketing"):
            raise ConfigError("model_overrides.train_ds.concurrent_bucketing=true with use_bucketing on a flat (map-style) "
                              "source gives every DDP rank a different batch sequence; leave concurrent_bucketing unset")
        tds["concurrent_bucketing"] = False
    return out


def derive_train_cfg(model_config: dict, cfg: DictConfig) -> dict:
    """The NeMo model config used for training: the released config with train_ds / validation_ds / optim REPLACED
    (not merged: the release's sampler and Noam keys must not leak in) and spec_augment taken from the run config."""
    out = copy.deepcopy(model_config)
    frozen = {k: copy.deepcopy(v) for k, v in out.items() if k not in MUTABLE_SECTIONS + ("spec_augment", "test_ds")}
    out.update(compute_model_overrides(cfg, model_config))
    out.pop("test_ds", None)
    sa = dict(out.get("spec_augment") or {})
    sa.update(_plain(cfg.spec_augment))
    out["spec_augment"] = sa
    assert all(out.get(k) == v for k, v in frozen.items()), "immutable section changed"
    return out
