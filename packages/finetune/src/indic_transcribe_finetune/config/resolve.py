"""Compose, default, hash and redact run configs (OmegaConf; no Hydra runtime needed)."""
from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf

from ..errors import ConfigError

ALLOWED_TOP = {"run", "runtime", "base_model", "regime", "preset", "recipe", "recipe_table", "data",
               "flex", "tokenizer", "adapter", "lora", "optim", "train", "spec_augment", "trainer",
               "model_overrides", "security", "logging", "cluster", "_meta", "realtime"}
#: families whose regime / preset / recipe groups live in ``configs/<family>/<group>/`` instead of the shared groups
FAMILY_GROUPS = ("realtime",)
#: unknown key contains <word> -> what the user was probably looking for
_KEY_HINTS = {
    "batch": "The micro-batch is set by the preset: preset.max_cuts (examples per batch), preset.batch_duration (seconds of "
             "audio per batch), preset.max_duration (longest clip) and preset.accum_grad_batches (micro-batches per optimizer step)",
    "learning_rate": "The learning rate is optim.lr",
    "epochs": "Run length is train.max_steps or train.max_epochs",
}
REDACTED = "<redacted>"
#: whole words that mark a key as a credential (keys are split on non-alphanumerics and camelCase first)
_SECRET_WORDS = frozenset({"secret", "secrets", "password", "passwd", "passphrase", "credential", "credentials", "apikey"})
_KEY_QUALIFIERS = frozenset({"api", "access", "private", "secret", "auth", "signing", "encryption"})    # "<qualifier>_key"
#: "<x>_token" keys that name a vocabulary item, not a credential
_VOCAB_TOKEN_PREFIXES = frozenset({"bos", "eos", "sos", "eot", "pad", "unk", "sep", "cls", "mask", "blank", "start",
                                   "end", "stop", "special", "prompt", "space", "boundary"})


def _cfg_dir() -> Path:
    return Path(str(resources.files("indic_transcribe_finetune") / "configs"))


def _group(group: str, name: str, family: str | None = None) -> DictConfig:
    d = _cfg_dir() / family / group if family in FAMILY_GROUPS else _cfg_dir() / group
    p = d / f"{name}.yaml"
    if not p.is_file():
        avail = sorted(x.stem for x in d.glob("*.yaml"))
        raise ConfigError(f"unknown {group} {name!r}{f' for base model {family}' if family in FAMILY_GROUPS else ''}; available: {avail}")
    return OmegaConf.load(p)


def load_config(base: str, regime: str, preset: str, recipe: str = "mid", cluster: str | None = None,
                files: Iterable[str | Path] = (), sets: Iterable[str] = ()) -> DictConfig:
    base_cfg = _group("base_model", base)
    parts = [OmegaConf.load(_cfg_dir() / "config.yaml"), base_cfg, _group("regime", regime, base),
             _group("preset", preset, base), _group("recipe", recipe, base)]
    if cluster:
        parts.append(_group("cluster", cluster))
    parts += [OmegaConf.load(f) for f in files]
    if sets:
        parts.append(OmegaConf.from_dotlist(list(sets)))
    cfg = OmegaConf.merge(*parts)
    if cluster:
        apply_cluster_defaults(cfg, OmegaConf.load(_cfg_dir() / "config.yaml").trainer)
    unknown = sorted(set(cfg.keys()) - ALLOWED_TOP)
    if unknown:
        raise ConfigError(f"unknown top-level config keys {unknown}; allowed: {sorted(ALLOWED_TOP)}")
    defaults = OmegaConf.load(_cfg_dir() / "config.yaml")
    for k in FAMILY_GROUPS:            # a family's own section is declared by its base_model file
        if k in base_cfg:
            defaults[k] = base_cfg[k]
        elif k in cfg:
            raise ConfigError(f"config section {k!r} only applies to base model {k!r}, not {base!r}")
    bad = _unknown_nested(defaults, cfg)
    if bad:
        hints = sorted({h for k in bad for word, h in _KEY_HINTS.items() if word in k})
        raise ConfigError(f"unknown config key(s) {bad} (a typo would be silently ignored); see docs/finetune/configuration.md"
                          + "".join(f". {h}" for h in hints))
    return apply_recipe_defaults(cfg)


def _unknown_nested(default, cfg, path="") -> list[str]:
    """Keys present in ``cfg`` but absent from the defaults, recursively, where the default is a non-empty mapping
    (empty / null defaults such as ``data.gate.manifest_files`` or ``model_overrides`` are free-form)."""
    out = []
    if not (OmegaConf.is_dict(default) and len(default) and OmegaConf.is_dict(cfg)):
        return out
    known = set(default.keys())
    for k in cfg.keys():
        if k not in known:
            if path:          # top-level group sections (base_model, regime, preset, recipe_table, cluster) are checked by their own files
                out.append(f"{path}{k}")
        elif not OmegaConf.is_missing(default, k):
            out += _unknown_nested(default[k], cfg[k], f"{path}{k}.")
    return out


def apply_cluster_defaults(cfg: DictConfig, default_trainer) -> None:
    """With ``--cluster slurm`` the Lightning trainer must describe the allocation the launcher requests: Lightning
    compares ``num_nodes`` with ``SLURM_NNODES`` and ``devices`` with ``--ntasks-per-node`` and refuses to start on a
    mismatch (``num_nodes=1`` against ``--nodes=2``). Values the user set explicitly are left alone; a multi-node
    torchrun launch gets ``num_nodes`` from ``cluster.nnodes``."""
    c, t = cfg.get("cluster"), cfg.get("trainer")
    if not c or t is None:
        return
    if c.get("kind") == "slurm":
        if t.num_nodes == default_trainer.num_nodes:
            t.num_nodes = int(c.get("nodes", 1))
        if t.devices == default_trainer.devices:
            t.devices = int(c.get("gpus_per_node", 1))
    elif c.get("kind") == "torchrun" and t.num_nodes == default_trainer.num_nodes:
        t.num_nodes = int(c.get("nnodes", 1))


def apply_recipe_defaults(cfg: DictConfig) -> DictConfig:
    """Fill optim.lr / warmup / max_steps / val interval from the recipe table when left null."""
    tbl = cfg.get("recipe_table")
    name = cfg.regime.name
    if tbl is None:
        return cfg
    if cfg.optim.lr is None:
        cfg.optim.lr = tbl.lr[name]
    if cfg.optim.sched.warmup_ratio is None:
        cfg.optim.sched.warmup_ratio = tbl.warmup_ratio
    if cfg.train.max_steps is None and cfg.train.max_epochs is None:
        cfg.train.max_steps = tbl.max_steps
    if cfg.train.val_check_interval is None:
        # The default cadence is counted in OPTIMIZER STEPS, then converted: Lightning counts an integer val_check_interval in
        # training BATCHES (train.run passes check_val_every_n_epoch=None, so across epochs) and one optimizer step is
        # accum_grad_batches batches. Counting the step cadence as batches made a preset with accum_grad_batches=4 validate
        # every quarter of the intended steps: a 1,000-step adapter run validated every 25 steps and took about 4x longer.
        # Cadence: the recipe table's value, at most max_steps // 10, so a short run still validates (and keeps a best
        # checkpoint) at least once. An explicit train.val_check_interval is used as given (batches, or a fraction of an epoch).
        steps = int(tbl.val_check_interval)
        if cfg.train.max_steps:
            steps = min(steps, max(1, int(cfg.train.max_steps) // 10))
        cfg.train.val_check_interval = steps * int(cfg.preset.accum_grad_batches)
    return cfg


def optimizer_overrides(cfg: DictConfig, d_model: int | None = None) -> dict:
    """The ``optim`` section handed to NeMo (``setup_optimization``), from the run config.

    ``CosineAnnealing``: ``optim.lr`` is the peak rate, ``min_lr`` is ``optim.sched.min_lr`` when set, else the peak times
    ``min_lr_ratio``; either is capped at the peak. ``NoamAnnealing`` (NeMo semantics, inverse square root after warmup): NeMo scales the configured
    rate by ``d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)``, so the largest rate it ever reaches is
    ``lr * (d_model * warmup) ** -0.5`` at step ``warmup``. Here ``optim.lr`` is that PEAK rate (what a reader means by
    a learning rate); the rate NeMo is configured with is ``peak * sqrt(d_model * warmup)``. Warmup is
    ``int(warmup_ratio * max_steps)`` optimizer steps, so Noam needs ``train.max_steps``."""
    o, sc = cfg.optim, cfg.optim.sched
    peak = float(o.lr)
    min_lr = float(sc.min_lr) if sc.get("min_lr") is not None else peak * float(sc.min_lr_ratio)
    # NeMo refuses a base rate below min_lr, and a Noam floor above the peak would raise the rate after warmup: with an absolute
    # min_lr, a peak below it (a base-parity run at a near-zero rate, say) gets a floor equal to the peak
    min_lr = min(min_lr, peak)
    out = {"name": o.name, "lr": peak, "betas": list(o.betas), "eps": o.eps, "weight_decay": o.weight_decay}
    if sc.name == "NoamAnnealing":
        steps = cfg.train.max_steps
        if not steps or sc.warmup_ratio is None:
            raise ConfigError("optim.sched.name NoamAnnealing needs train.max_steps (warmup is a share of it); set train.max_steps")
        if not d_model:
            raise ConfigError("NoamAnnealing needs the model width d_model (encoder.d_model of the base model)")
        warmup = int(float(sc.warmup_ratio) * int(steps))
        if warmup < 1:
            raise ConfigError(f"optim.sched.warmup_ratio {sc.warmup_ratio} of {steps} steps is under one step")
        out["lr"] = peak * (int(d_model) * warmup) ** 0.5
        out["sched"] = {"name": "NoamAnnealing", "d_model": int(d_model), "warmup_steps": warmup, "warmup_ratio": None,
                        "min_lr": min_lr, "max_steps": int(steps)}
    else:
        out["sched"] = {"name": sc.name, "warmup_ratio": sc.warmup_ratio, "warmup_steps": None, "min_lr": min_lr,
                        "max_steps": cfg.train.max_steps}
    return out


def to_plain(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)


def config_hash(cfg: DictConfig) -> str:
    """sha256 of the canonical redacted resolved config (run.name/output_dir included on purpose)."""
    plain = redact(to_plain(cfg))
    plain.pop("_meta", None)
    return hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def is_secret_key(key) -> bool:
    """True for keys that name a credential: ``hf_token``, ``HF_TOKEN``, ``api_key``, ``wandbApiKey``, ``password``...

    Matching is by whole word, never by substring: ``tokenizer``, ``pretokenize``, ``max_tokens``, ``token_len`` and
    ``bos_token`` are configuration, and redacting them breaks the run that reloads the saved config.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key)).lower()) if w]
    if not words:
        return False
    if _SECRET_WORDS & set(words):
        return True
    if any(a in _KEY_QUALIFIERS and b == "key" for a, b in zip(words, words[1:])):
        return True
    return words[-1] == "token" and (len(words) == 1 or words[-2] not in _VOCAB_TOKEN_PREFIXES)


def _mask(obj):
    """Everything under a credential key: strings and numbers are masked; booleans, nulls and empty strings carry no secret."""
    if isinstance(obj, dict):
        return {k: _mask(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask(v) for v in obj]
    if isinstance(obj, bool) or obj is None or obj == "":
        return obj
    return REDACTED


def redact(obj):
    """Copy of ``obj`` with the values of credential keys (see :func:`is_secret_key`) replaced by ``<redacted>``.
    Idempotent. The saved ``resolved_config.yaml`` is this copy, and it is what every launched rank trains from."""
    if isinstance(obj, dict):
        return {k: (_mask(v) if is_secret_key(k) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


_MAP_STYLE_TYPES = ("nemo", "lhotse")       # input_cfg entry types NeMo reads as a finite, map-style dataset


def _map_style(train_ds: dict) -> bool:
    """True when NeMo reads the training source as a map-style dataset (it then splits batches across ranks itself)."""
    if train_ds.get("is_tarred") or train_ds.get("shar_path") is not None:
        return False
    ic = train_ds.get("input_cfg")
    if ic is None:
        return train_ds.get("manifest_filepath") is not None
    if isinstance(ic, (str, Path)):           # a path NeMo will open itself: its entries are unknown here
        return False
    ic = OmegaConf.to_container(ic, resolve=True) if OmegaConf.is_config(ic) else ic

    def flat(es):
        for e in es or []:
            if isinstance(e, dict) and isinstance(e.get("input_cfg"), list):
                yield from flat(e["input_cfg"])
            else:
                yield e
    entries = list(flat(ic))
    return bool(entries) and all(isinstance(e, dict) and e.get("type", "nemo") in _MAP_STYLE_TYPES
                                 and not e.get("tarred_audio_filepaths") and not e.get("shar_path") for e in entries)


def compute_model_overrides(cfg: DictConfig) -> dict:
    """Mutable NeMo model-config sections derived from the run config (user model_overrides win)."""
    d, p = cfg.data, cfg.preset
    train_ds = {"use_lhotse": True, "prompt_format": cfg.base_model.prompt_format, "lang_field": "target_lang",
                "text_field": "text", "max_duration": p.max_duration, "batch_duration": p.batch_duration,
                "batch_size": p.max_cuts, "shuffle": True, "num_workers": 4, "seed": cfg.run.seed,
                "bucketing_strategy": "fully_randomized", "pretokenize": True}
    if d.manifest_filepath is not None:
        train_ds["manifest_filepath"] = d.manifest_filepath
    if d.tarred.tarred_audio_filepaths is not None:  # NeMo tarred = manifest + tar paths
        train_ds["tarred_audio_filepaths"] = d.tarred.tarred_audio_filepaths
        train_ds["manifest_filepath"] = d.tarred.manifest_filepath
    if d.shar_path is not None:
        train_ds["shar_path"] = d.shar_path
    if d.input_cfg is not None:
        ic = d.input_cfg
        if isinstance(ic, str) and Path(ic).is_file():      # hand NeMo the list itself, paths absolute (see load_input_cfg)
            from ..data.gate import load_input_cfg
            ic = load_input_cfg(ic)
        train_ds["input_cfg"] = ic
    # the released config's own train_ds may say is_tarred: true; the lhotse tarred path needs both keys
    train_ds["is_tarred"] = d.tarred.tarred_audio_filepaths is not None
    if _map_style(train_ds):
        # A map-style source (flat manifests, directly or as input_cfg entries) is split across ranks by lhotse: rank r
        # takes every world_size-th batch of ONE batch sequence, which needs the same shuffle on every rank. NeMo's
        # default sampler seed (shard_seed "trng") is a different true-random seed per process, so with more than one
        # rank each rank cut its own sequence: some clips were read by several ranks, about a third by none, and the
        # ranks reached the end of an epoch at different batches. The rank that finished first stepped the optimizer and
        # entered the epoch-end callbacks alone, its collectives no longer lined up with the other ranks' (the next
        # broadcast delivered another call's bytes) and training died. Tarred / SHAR sources are iterable and infinite,
        # every rank reads its own stream, and NeMo's per-process randomisation is right for them: left alone.
        train_ds["shard_seed"] = int(cfg.run.seed)
    if not train_ds["is_tarred"]:
        train_ds["tarred_audio_filepaths"] = None
    train_ds = {k: (OmegaConf.to_container(v) if OmegaConf.is_config(v) else v) for k, v in train_ds.items()}
    val = {"use_lhotse": True, "prompt_format": cfg.base_model.prompt_format, "lang_field": "target_lang",
           "manifest_filepath": OmegaConf.to_container(d.validation_manifest)
           if OmegaConf.is_config(d.validation_manifest) else d.validation_manifest,
           "batch_duration": p.batch_duration, "batch_size": p.max_cuts, "shuffle": False, "num_workers": 2}
    ov = {
        "train_ds": train_ds, "validation_ds": val,
        "optim": optimizer_overrides(cfg),
        "spec_augment": OmegaConf.to_container(cfg.spec_augment),
    }
    user = OmegaConf.to_container(cfg.model_overrides) if cfg.get("model_overrides") else {}
    out = OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(ov), OmegaConf.create(user)))
    tds = out["train_ds"]
    if _map_style(tds) and tds.get("use_bucketing"):
        # lhotse's bucketing sampler fills its buckets from a background thread when concurrent_bucketing is on (NeMo's
        # default): which bucket is ready depends on thread timing, so even with one shard_seed every rank cuts a
        # different batch sequence and the ranks leave the epoch at different batches (the multi-GPU desync above).
        if (user.get("train_ds") or {}).get("concurrent_bucketing"):
            from ..errors import ConfigError
            raise ConfigError("model_overrides.train_ds.concurrent_bucketing=true with use_bucketing on a flat (map-style) "
                              "source gives every DDP rank a different batch sequence; leave concurrent_bucketing unset")
        tds["concurrent_bucketing"] = False
    return out
