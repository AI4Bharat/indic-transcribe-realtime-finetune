"""Preflight validation of a resolved config. Pure Python; raises ConfigError/PreflightError."""
from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from ..adapters import contracts
from ..errors import ConfigError, PreflightError

SOURCES = ("manifest_filepath", "tarred", "shar_path", "input_cfg")
#: train.batchnorm_stats values (train.run.pin_batchnorm)
BATCHNORM_STATS = ("frozen", "update")
#: static registry for ``_target_`` (D-24). Anything else hard-fails.
TARGET_REGISTRY = frozenset({"itf.callbacks.MacroAvgWER", "itf.callbacks.RunManifestCallback"})
#: keys that name what a dataset reads; set through ``data.*`` only, where the data gate binds them to the attestation
#: noise_path / rir_path: audio NeMo mixes into training examples (augmentation), also never bound by the gate
DATA_SOURCE_KEYS = ("manifest_filepath", "tarred_audio_filepaths", "shar_path", "input_cfg", "cuts_path", "noise_path", "rir_path")


def check_no_data_source_overrides(cfg) -> None:
    """``model_overrides`` is merged into the NeMo dataset config after the data gate has checked ``data.*``: a data
    source given there would be trained on without ever being bound to the attestation. Refuse it."""
    mo = cfg.get("model_overrides") or {}
    bad = [f"model_overrides.{ds}.{k}" for ds in ("train_ds", "validation_ds")
           for k in DATA_SOURCE_KEYS if (mo.get(ds) or {}).get(k) is not None]
    if bad:
        raise ConfigError(f"{', '.join(bad)}: data sources are set through data.* (data.manifest_filepath, data.tarred.*, "
                          "data.shar_path, data.input_cfg, data.validation_manifest), where the data gate checks them")


def _walk_targets(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "_target_":
                yield path, v
            else:
                yield from _walk_targets(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk_targets(v, f"{path}[{i}]")


def check_targets(cfg: DictConfig) -> None:
    plain = OmegaConf.to_container(cfg, resolve=False)
    for path, tgt in _walk_targets(plain):
        if tgt not in TARGET_REGISTRY:
            raise ConfigError(f"{path}._target_ = {tgt!r} is not in the static registry "
                              f"{sorted(TARGET_REGISTRY)} (security.hydra_target_policy=registry_only)")


def _is_set(data, key) -> bool:
    v = data.get(key)
    if key == "tarred":
        return bool(v) and any(x is not None for x in v.values())
    return v is not None


SCHEDULES = ("CosineAnnealing", "NoamAnnealing")


def check_optimizer(cfg: DictConfig) -> None:
    """optim.grad_clip is a non-negative number (0 = no gradient clipping); the schedule is one the toolkit builds."""
    gc = cfg.optim.grad_clip
    if isinstance(gc, bool) or not isinstance(gc, (int, float)) or gc < 0:
        raise ConfigError(f"optim.grad_clip must be a number >= 0 (0 switches gradient clipping off); got {gc!r}")
    if cfg.optim.sched.name not in SCHEDULES:
        raise ConfigError(f"optim.sched.name {cfg.optim.sched.name!r} is not one of {list(SCHEDULES)}")
    ml = cfg.optim.sched.get("min_lr")
    if ml is not None and (isinstance(ml, bool) or not isinstance(ml, (int, float)) or ml < 0):
        raise ConfigError(f"optim.sched.min_lr must be a number >= 0 or null; got {ml!r}")
    if cfg.optim.sched.name == "NoamAnnealing" and not (cfg.train.max_steps and 0 < float(cfg.optim.sched.warmup_ratio or 0) < 1):
        raise ConfigError("NoamAnnealing needs train.max_steps and optim.sched.warmup_ratio strictly between 0 and 1")


def check_data_source(data: DictConfig) -> str:
    """Exactly one of manifest_filepath | tarred | shar_path | input_cfg (else ConfigError)."""
    set_ = [k for k in SOURCES if _is_set(data, k)]
    if len(set_) != 1:
        raise ConfigError(f"exactly one data source must be set among {list(SOURCES)}; found {set_ or 'none'}")
    if set_[0] == "tarred":
        t = data.tarred
        if t.get("tarred_audio_filepaths") is None or t.get("manifest_filepath") is None:
            raise ConfigError("data.tarred needs both tarred_audio_filepaths and manifest_filepath")
    return set_[0]


def check_run_length(cfg, src: str) -> None:
    """Tarred and SHAR sources are infinite streams (NeMo repeats them), so an epoch never ends: with ``data.tarred``
    itf caps one epoch at max_steps x accum batches (train.run.trainer_kwargs), and without max_steps that cap is ONE
    optimizer step per epoch; SHAR / packed input_cfg runs would never stop. Such a run needs train.max_steps."""
    if (cfg.train.get("max_steps") or 0) > 0 or not cfg.train.get("max_epochs"):
        return                  # max_steps -1 is Lightning's "no step limit": the same as unset here
    streamed = src in ("tarred", "shar_path")
    if src == "input_cfg":
        from ..data.gate import input_cfg_entries
        try:
            streamed = any(e.get("tarred_audio_filepaths") or e.get("shar_path") for e in input_cfg_entries(cfg.data))
        except Exception:  # noqa: BLE001  (an unreadable input_cfg is the gate's to report)
            streamed = False
    if streamed:
        raise ConfigError(f"train.max_epochs={cfg.train.max_epochs} without train.max_steps: a {src} source is an endless "
                          "stream (no epoch end), set train.max_steps instead")


def check_flex_preflight(cfg: DictConfig) -> list[str]:
    """D-18: flex native-only fine-tuning is an error unless a documented exception applies.

    Returns flags to stamp into the run manifest (e.g. ['flex_modes_unverified']).
    """
    if cfg.base_model.family != "flex":
        return []
    f, share = cfg.flex, dict(cfg.data.get("mode_share") or {})
    exc = f.preservation_exception
    if exc not in ("none", "frozen_decoder_with_replay", "teacher_consistency", "uncertified"):
        raise ConfigError(f"flex.preservation_exception={exc!r} invalid")
    if not f.require_all_modes and exc == "none":
        raise ConfigError("flex.require_all_modes=false is not allowed without a preservation_exception")
    ok_modes = (share.get("itn", 0) >= f.itn_replay_min_ratio
                and share.get("romanized", 0) >= f.romanized_replay_min_ratio
                and share.get("itn", 0) + share.get("romanized", 0) >= f.mode_replay_min_ratio)
    if exc == "uncertified":
        return ["flex_modes_unverified"]
    if exc == "teacher_consistency":
        # planned for v1.1 and not implemented: nothing protects the ITN / romanized modes, so the run is stamped exactly
        # like an uncertified one (it used to pass unflagged)
        return ["flex_modes_unverified"]
    if exc == "frozen_decoder_with_replay":
        if cfg.regime.trains_decoder:
            raise PreflightError("frozen_decoder_with_replay requires a regime that does not train the decoder "
                                 f"(regime {cfg.regime.name} does)")
        if not ok_modes:
            raise PreflightError("frozen_decoder_with_replay still requires ITN/romanized replay "
                                 f"(>= {f.itn_replay_min_ratio}/{f.romanized_replay_min_ratio}); got mode_share={share}")
        return []
    if not ok_modes:
        raise PreflightError(
            "native-only (or insufficient mode replay) fine-tuning of Flex would erase the ITN/romanized "
            f"modes. mode_share={share}; need itn>={f.itn_replay_min_ratio}, "
            f"romanized>={f.romanized_replay_min_ratio}, itn+romanized>={f.mode_replay_min_ratio}. "
            "Add replay data, use a decoder-frozen regime with replay, or set "
            "flex.preservation_exception=uncertified (export is stamped flex_modes_unverified).")
    return []


def check_modes(cfg: DictConfig) -> None:
    known = contracts.modes()
    for m in (cfg.data.get("mode_share") or {}):
        if m not in known:
            raise ConfigError(f"data.mode_share has unknown mode {m!r}; public modes: {sorted(known)}")
        if m not in contracts.model_modes(cfg.base_model.family) and cfg.get("data").mode_share[m]:
            raise ConfigError(f"mode {m!r} is not supported by base model family {cfg.base_model.family}")
    bad_langs = [l for l in cfg.data.get("languages") or [] if l not in contracts.languages(cfg.base_model.family)]
    if bad_langs:
        raise ConfigError(f"data.languages not supported by {cfg.base_model.family} (registry source={contracts.SOURCE}): {bad_langs}")


def check_batchnorm_stats(cfg) -> None:
    """``train.batchnorm_stats`` must be set and known. Every config resolved by this version carries it (config.yaml), so
    a config without it was resolved by an earlier version: a run launched from such a saved config (``train.sh``,
    ``train.sbatch``) would otherwise resume under a different BatchNorm behaviour than it started with."""
    if "batchnorm_stats" not in cfg.train:
        raise ConfigError("train.batchnorm_stats is missing: this config was resolved by an earlier version of the toolkit, "
                          "whose full fine-tuning let BatchNorm running statistics drift. Finish the run with the version "
                          "that started it, or start it again with `itf train` under a new run.name")
    mode = cfg.train.batchnorm_stats
    if mode not in BATCHNORM_STATS:
        raise ConfigError(f"train.batchnorm_stats={mode!r}: one of {list(BATCHNORM_STATS)}")


def validate(cfg: DictConfig) -> dict:
    """Run all config-level preflight checks. Returns {'data_source':..., 'flags':[...], 'warnings':[...]}."""
    missing = [k for k in ("base_model", "regime", "preset") if OmegaConf.is_missing(cfg, k)]
    if OmegaConf.is_missing(cfg.run, "name"):
        missing.append("run.name")
    if missing:
        raise ConfigError(f"missing required config values: {missing}")
    warnings = []
    if cfg.tokenizer.extension.enabled:
        raise ConfigError("tokenizer.extension.enabled=true: automatic extension is not available in v1 (planned for v1.1)")
    if cfg.lora.enabled:
        raise ConfigError("lora.enabled=true: LoRA is not shipped in v1; use regime adapter_linear")
    if cfg.security.hydra_target_policy != "registry_only":
        raise ConfigError("security.hydra_target_policy must be registry_only")
    if cfg.tokenizer.expected_vocab_size != cfg.base_model.vocab_size:
        raise ConfigError("tokenizer.expected_vocab_size differs from base_model.vocab_size")
    check_targets(cfg)
    check_no_data_source_overrides(cfg)
    src = check_data_source(cfg.data)
    check_run_length(cfg, src)
    vm = cfg.data.get("validation_manifest")
    if not vm or (OmegaConf.is_config(vm) and len(vm) == 0):
        raise PreflightError("data.validation_manifest is required: a non-empty DEV/validation manifest (never a TEST split); "
                             "it drives the monitored checkpoint (val_wer / val_wer_avg)")
    check_modes(cfg)
    flags = check_flex_preflight(cfg)
    if cfg.base_model.family == "realtime":
        from ..realtime.config import validate_realtime
        f, w = validate_realtime(cfg, src)
        flags += f
        warnings += w
    if cfg.regime.name == "adapter_linear" and not cfg.adapter.enabled:
        raise ConfigError("regime adapter_linear requires adapter.enabled=true")
    if cfg.preset.regime_hint != cfg.regime.name:
        warnings.append(f"preset {cfg.preset.name} is tuned for regime {cfg.preset.regime_hint}, "
                        f"not {cfg.regime.name}; watch the first steps for CUDA out-of-memory before a long run")
    if not cfg.preset.get("verified", False):
        warnings.append(f"preset {cfg.preset.name} is unverified on real hardware (conservative start)")
    if cfg.optim.lr is None:
        raise ConfigError("optim.lr unresolved")
    check_optimizer(cfg)
    check_batchnorm_stats(cfg)
    return {"data_source": src, "flags": flags, "warnings": warnings}
