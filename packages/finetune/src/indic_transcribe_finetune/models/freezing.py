"""Regime parameter selection and the trainable-parameter report (no torch import).

Works on any iterable of ``(name, param)`` where ``param`` has ``numel()`` and a settable
``requires_grad`` (torch parameters, or fakes in tests).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from ..errors import ConfigError


@dataclass
class ParamReport:
    regime: str
    total: int
    trainable: int
    fraction: float
    pattern_matches: dict = field(default_factory=dict)   # pattern -> {tensors, params}
    by_prefix: dict = field(default_factory=dict)         # first path component -> {total, trainable}
    expected_fraction: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    def text(self) -> str:
        lines = [f"regime {self.regime}: trainable {self.trainable:,} / {self.total:,} ({self.fraction:.2%})"]
        for k, v in sorted(self.by_prefix.items()):
            lines.append(f"  {k:<28} {v['trainable']:>14,} / {v['total']:>14,}")
        return "\n".join(lines)


def apply_regime(named_params: Iterable, regime) -> ParamReport:
    """Freeze everything, unfreeze params matching ``regime.trainable`` (+ matched optional ones).

    Raises ConfigError if a required pattern matches nothing or the trainable fraction is outside
    the regime's expected range.
    """
    params = list(named_params)
    req = [re.compile(p) for p in regime.trainable]
    opt = [re.compile(p) for p in (regime.get("optional") or [])]
    matches = {p.pattern: {"tensors": 0, "params": 0} for p in req + opt}
    total = trainable = 0
    by_prefix: dict = {}
    for name, p in params:
        n = int(p.numel())
        hit = False
        for rx in req + opt:
            if rx.search(name):
                matches[rx.pattern]["tensors"] += 1
                matches[rx.pattern]["params"] += n
                hit = True
        p.requires_grad = hit
        total += n
        trainable += n if hit else 0
        pre = name.split(".")[0]
        d = by_prefix.setdefault(pre, {"total": 0, "trainable": 0})
        d["total"] += n
        d["trainable"] += n if hit else 0
    dead = [p.pattern for p in req if matches[p.pattern]["tensors"] == 0]
    if dead:
        hint = (" (adapter regime: add adapters first, `adapter.enabled=true`)"
                if regime.name == "adapter_linear" else "")
        raise ConfigError(f"regime {regime.name}: trainable pattern(s) {dead} matched zero parameters{hint}")
    frac = trainable / total if total else 0.0
    rng = list(regime.get("expected_trainable_fraction") or [])
    if rng and not (rng[0] <= frac <= rng[1]):
        raise ConfigError(f"regime {regime.name}: trainable fraction {frac:.4%} outside expected "
                          f"[{rng[0]:.4%}, {rng[1]:.4%}]; check parameter names / adapter injection")
    return ParamReport(regime.name, total, trainable, frac, matches, by_prefix, rng)
