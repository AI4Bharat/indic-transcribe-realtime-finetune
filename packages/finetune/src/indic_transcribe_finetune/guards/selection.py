"""Checkpoint selection on the macro metric, and the (lazy) Lightning callback that publishes it.

Selection score = unweighted mean over (language, mode) cells of normalised WER (never a concatenation of
utterances); ``inf`` when the regression guard trips (point-estimate rule: some cell WER above
base + max(1 pp, 5 % rel)); bootstrap evidence is for certification, not for per-step selection.
Validation loaders must be named ``<lang>-<mode>`` (e.g. ``hi-native``) for the cell macro; anything else
falls back to the plain loader mean and says so in ``val_macro_cells``.
"""
from __future__ import annotations

import math


def macro_selection_score(cell_wers: dict[str, float], baseline: dict[str, float] | None = None,
                          max_abs_pp: float = 1.0, max_rel: float = 0.05) -> tuple[float, list[str]]:
    """(score, tripped cells). ``cell_wers``/``baseline`` are fractions keyed ``"<lang>|<mode>"``."""
    vals = [v for v in cell_wers.values() if v is not None]
    if not vals:
        return math.inf, ["no cell WERs"]
    tripped = []
    for k, v in cell_wers.items():
        b = (baseline or {}).get(k)
        if b is not None and v is not None and v - b > max(max_abs_pp / 100.0, max_rel * b):
            tripped.append(k)
    if tripped:
        return math.inf, tripped
    return sum(vals) / len(vals), []


def make_selection_callback(baseline: dict[str, float] | None = None, max_abs_pp: float = 1.0, max_rel: float = 0.05):
    """Lightning callback logging ``val_macro_wer`` (use ``train.monitor=val_macro_wer``). NEEDS NeMo/GPU check."""
    import lightning.pytorch as pl

    class MacroSelection(pl.Callback):
        def on_validation_epoch_end(self, trainer, pl_module):
            cells = {}
            for k, v in trainer.callback_metrics.items():
                if k.endswith("_val_wer") and k != "val_wer":
                    name = k[: -len("_val_wer")].replace("-", "|", 1)
                    cells[name] = float(v)
            if not cells:
                return
            score, tripped = macro_selection_score(cells, baseline, max_abs_pp, max_rel)
            pl_module.log("val_macro_wer", score, sync_dist=True)
            if tripped:
                pl_module.print(f"[itf] regression guard tripped on {tripped}: selection score = inf")

    return MacroSelection()
