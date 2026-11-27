"""Hours-based temperature mixing (D-25) and a deterministic sampler simulation.

Hierarchy (p = expected share of sampled *audio time*):
    p(bucket) = p(language) * p(source | language) * p(label | source) * p(mode | available modes)
    p(language)        proportional to H_lang ** alpha          (H in hours; utterances in legacy mode)
    p(source | lang)   proportional to sum_label H * Q, capped at ``max_single_source_fraction`` (water-filling)
    p(label | source)  proportional to H_label * Q_label
    p(mode)            ``flex_target_mode_fraction`` renormalised over the modes the bucket has
The temperature is applied at the *language* level (the unit D-25 balances); within a language, data
is sampled in proportion to its hours. A bucket is (language, script, source, label_kind, mode).

Lhotse ``input_cfg`` weights are *utterance-draw* probabilities, so the emitted weight is
``p_audio / mean_duration`` renormalised: sampling by utterance with these weights realises the intended
audio-time shares. ``simulate`` checks exactly that.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..pack.common import is_training_eligible


@dataclass
class MixConfig:
    mass_unit: str = "hours"                  # hours | utterances (legacy compatibility)
    alpha: float = 0.5
    legacy_mode: bool = False                 # utterance mass, reweight_temperature = alpha
    quality_multiplier: dict = field(default_factory=lambda: {"human": 1.0, "derived": 0.9, "pseudo": 0.5})
    max_pseudo_audio_fraction: float = 0.20
    max_single_source_fraction_per_language: float = 0.40
    flex_target_mode_fraction: dict = field(default_factory=lambda: {"native": 0.50, "itn": 0.30, "romanized": 0.20})
    model: str = "flex"
    total_hours: float | None = None          # sampling budget used for "effective hours"; default = available
    sim_draws: int = 1_000_000
    seed: int = 20261119
    split: str = "train"

    def __post_init__(self):
        if self.legacy_mode:
            self.mass_unit = "utterances"
        if self.mass_unit not in ("hours", "utterances"):
            raise ValueError("mass_unit must be hours or utterances")


def _water_fill(mass: dict[str, float], cap: float) -> tuple[dict[str, float], bool]:
    """Shares proportional to ``mass`` with every share <= cap; (shares, feasible)."""
    keys = sorted(mass)
    if len(keys) * cap < 1.0 - 1e-12:
        tot = sum(mass.values())
        return {k: mass[k] / tot for k in keys}, False
    share = {k: 0.0 for k in keys}
    free, budget = set(keys), 1.0
    while free:
        tot = sum(mass[k] for k in free)
        over = [k for k in sorted(free) if budget * mass[k] / tot > cap + 1e-15]
        if not over:
            for k in free:
                share[k] = budget * mass[k] / tot
            break
        for k in over:
            share[k] = cap
            budget -= cap
            free.discard(k)
    return share, True


def build_mix(rows: list[dict], cfg: MixConfig | None = None) -> dict:
    """Resolved mixing table. ``rows``: canonical rows (all splits ok; filtered to ``cfg.split`` and pass|warn)."""
    cfg = cfg or MixConfig()
    use = [r for r in rows if r["grouping"]["split"] == cfg.split and is_training_eligible(r)]
    allowed_modes = ("native", "itn", "romanized") if cfg.model == "flex" else ("native",)
    use = [r for r in use if r["output_mode"] in allowed_modes]
    if not use:
        return {"schema": "itdb.mix/v1", "config": _cfg_json(cfg), "buckets": [], "languages": {}, "warnings": ["no rows"]}
    buckets: dict[tuple, dict] = {}
    seg_seen_by_lang: dict[str, dict[str, float]] = defaultdict(dict)
    for r in use:
        lang = r["language"]["target_lang"]
        key = (lang, r["language"]["script"], r["source"]["source_id"], r["label"]["kind"], r["output_mode"])
        b = buckets.setdefault(key, {"n": 0, "sec": 0.0, "durs": []})
        b["n"] += 1
        b["sec"] += r["audio"]["duration"]
        b["durs"].append(r["audio"]["duration"])
        seg_seen_by_lang[lang][r["segment_id"]] = r["audio"]["duration"]

    def mass_of(n, sec):
        return sec / 3600.0 if cfg.mass_unit == "hours" else float(n)

    # language level: unique-segment mass (a segment materialised in 3 modes is one unit of audio)
    lang_mass = {l: (sum(d.values()) / 3600.0 if cfg.mass_unit == "hours" else float(len(d)))
                 for l, d in seg_seen_by_lang.items()}
    p_lang = {l: m ** cfg.alpha for l, m in lang_mass.items()}
    tot = sum(p_lang.values())
    p_lang = {l: v / tot for l, v in p_lang.items()}

    # (language, source) level then label then mode
    warnings: list[str] = []
    by_lang: dict[str, dict[str, dict[str, dict[str, tuple]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for (lang, script, src, lab, mode), b in buckets.items():
        by_lang[lang][src][lab][(script, mode)] = (mode, b)
    p_bucket: dict[tuple, float] = {}
    for lang, srcs in by_lang.items():
        src_mass = {}
        for s, labs in srcs.items():
            m = 0.0
            for lab, items in labs.items():
                # label mass counts each unique segment once: use the per-mode maximum
                per_mode = defaultdict(lambda: {"n": 0, "sec": 0.0})
                for (script, mode), (_, b) in items.items():
                    per_mode[mode]["n"] = max(per_mode[mode]["n"], b["n"])
                    per_mode[mode]["sec"] = max(per_mode[mode]["sec"], b["sec"])
                nn = max(v["n"] for v in per_mode.values())
                ss = max(v["sec"] for v in per_mode.values())
                m += mass_of(nn, ss) * cfg.quality_multiplier[lab]
            src_mass[s] = m
        cap = cfg.max_single_source_fraction_per_language
        shares, feasible = _water_fill(src_mass, cap)
        if not feasible:
            warnings.append(f"{lang}: max_single_source_fraction {cap} infeasible with {len(src_mass)} source(s)")
        for s, labs in srcs.items():
            lab_mass = {}
            for lab, items in labs.items():
                n = max(b["n"] for (_, b) in items.values())
                sec = max(b["sec"] for (_, b) in items.values())
                lab_mass[lab] = mass_of(n, sec) * cfg.quality_multiplier[lab]
            lt = sum(lab_mass.values())
            for lab, items in labs.items():
                modes_here = sorted({m for (_, m) in items})
                frac = {m: (cfg.flex_target_mode_fraction.get(m, 0.0) if cfg.model == "flex" else (1.0 if m == "native" else 0.0))
                        for m in modes_here}
                ft = sum(frac.values())
                if ft <= 0:
                    frac = {m: 1.0 / len(modes_here) for m in modes_here}
                    ft = 1.0
                for (script, mode), (_, b) in items.items():
                    p_bucket[(lang, script, s, lab, mode)] = (
                        p_lang[lang] * shares[s] * (lab_mass[lab] / lt) * (frac[mode] / ft))
    # pseudo-audio cap
    pseudo = sum(p for k, p in p_bucket.items() if k[3] == "pseudo")
    if pseudo > cfg.max_pseudo_audio_fraction:
        scale = cfg.max_pseudo_audio_fraction / pseudo
        for k in p_bucket:
            if k[3] == "pseudo":
                p_bucket[k] *= scale
        z = sum(p_bucket.values())
        p_bucket = {k: v / z for k, v in p_bucket.items()}
        warnings.append("pseudo audio fraction capped")
    z = sum(p_bucket.values())
    p_bucket = {k: v / z for k, v in p_bucket.items()}

    avail_hours = sum(sum(d.values()) for d in seg_seen_by_lang.values()) / 3600.0
    budget = cfg.total_hours if cfg.total_hours is not None else avail_hours
    # utterance-draw weights
    dw = {k: p / (buckets[k]["sec"] / buckets[k]["n"]) for k, p in p_bucket.items()}
    dz = sum(dw.values())
    out_buckets = []
    for k in sorted(p_bucket):
        b = buckets[k]
        lang, script, src, lab, mode = k
        eff = p_bucket[k] * budget
        out_buckets.append({
            "language": lang, "script": script, "source": src, "label_kind": lab, "mode": mode,
            "utterances": b["n"], "hours": round(b["sec"] / 3600.0, 9), "mean_duration_sec": b["sec"] / b["n"],
            "quality_multiplier": cfg.quality_multiplier[lab], "p_audio": p_bucket[k],
            "weight_per_utterance": dw[k] / dz, "effective_hours": eff,
            "repetition": eff / max(b["sec"] / 3600.0, 1e-12)})
    langs: dict = {}
    for b in out_buckets:
        L = langs.setdefault(b["language"], {"available_hours": 0.0, "effective_hours": 0.0, "p_audio": 0.0, "modes": {}})
        L["effective_hours"] += b["effective_hours"]
        L["p_audio"] += b["p_audio"]
        m = L["modes"].setdefault(b["mode"], {"available_hours": 0.0, "effective_hours": 0.0, "p_audio": 0.0})
        m["available_hours"] += b["hours"]
        m["effective_hours"] += b["effective_hours"]
        m["p_audio"] += b["p_audio"]
    for l, d in seg_seen_by_lang.items():
        langs[l]["available_hours"] = sum(d.values()) / 3600.0
        langs[l]["repetition_unique_audio"] = langs[l]["effective_hours"] / max(langs[l]["available_hours"], 1e-12)
        langs[l]["null_p_audio_proportional"] = langs[l]["available_hours"] / avail_hours
    return {"schema": "itdb.mix/v1", "config": _cfg_json(cfg), "total_hours_budget": budget,
            "available_hours": avail_hours, "buckets": out_buckets, "languages": langs, "warnings": warnings,
            "null_note": "null = sample every language in proportion to its hours (alpha = 1); the table reports "
                         "null_p_audio_proportional next to each language's p_audio"}


def _cfg_json(cfg: MixConfig) -> dict:
    return {k: v for k, v in vars(cfg).items()}


def simulate(mix: dict, *, draws: int | None = None, seed: int | None = None, durations: dict | None = None) -> dict:
    """Utterance-level sampler simulation with the emitted draw weights; returns observed vs intended shares.

    ``durations``: optional ``bucket_key -> array of utterance durations`` (otherwise each draw has the
    bucket's mean duration)."""
    cfg = mix["config"]
    draws = draws or cfg["sim_draws"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    bs = mix["buckets"]
    w = np.array([b["weight_per_utterance"] for b in bs], dtype=np.float64)
    counts = rng.multinomial(draws, w / w.sum())
    sec = np.zeros(len(bs))
    for i, b in enumerate(bs):
        key = (b["language"], b["script"], b["source"], b["label_kind"], b["mode"])
        if durations and key in durations and counts[i]:
            d = np.asarray(durations[key])
            sec[i] = float(d[rng.integers(0, len(d), counts[i])].sum())
        else:
            sec[i] = counts[i] * b["mean_duration_sec"]
    tot = sec.sum()
    obs_audio = sec / tot
    intended = np.array([b["p_audio"] for b in bs])
    per_lang: dict = defaultdict(lambda: {"observed_audio": 0.0, "intended_audio": 0.0, "observed_utt": 0.0})
    per_mode: dict = defaultdict(lambda: {"observed_audio": 0.0, "intended_audio": 0.0, "observed_utt": 0.0})
    for i, b in enumerate(bs):
        for d, k in ((per_lang, b["language"]), (per_mode, f"{b['language']}|{b['mode']}")):
            d[k]["observed_audio"] += float(obs_audio[i])
            d[k]["intended_audio"] += float(intended[i])
            d[k]["observed_utt"] += float(counts[i]) / draws
    return {"schema": "itdb.mix-sim/v1", "draws": draws, "seed": cfg["seed"] if seed is None else seed,
            "max_abs_error_audio_fraction": float(np.abs(obs_audio - intended).max()),
            "per_language": {k: dict(v) for k, v in sorted(per_lang.items())},
            "per_language_mode": {k: dict(v) for k, v in sorted(per_mode.items())}}
