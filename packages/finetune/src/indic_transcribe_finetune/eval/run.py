"""Evaluation pipeline: manifest -> hypotheses -> scored rows -> report. ``itf eval`` calls ``evaluate``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ..models.loader import sha256_file
from . import report as R
from .metrics import aggregate, score_row
from .rtfx import rtfx
from .safety import safety_metrics
from .transcribe import read_manifest, run_transcription

SCORE_KEYS = ("raw", "norm")


def score_rows(rows: list[dict]) -> dict:
    for r in rows:
        score_row(r)
    return {"aggregate": aggregate(rows), "safety": safety_metrics(rows)}


def build_report(rows: list[dict], *, model: dict, manifest: dict, wall_sec: float | None,
                 ruler_status: str = "unspecified") -> dict:
    res = score_rows(rows)
    sizes, warns = R.cell_sizes(res["aggregate"]["cells"])
    if res["aggregate"]["undefined_cells"]:
        warns.append(f"cells with no reference words excluded from macros: {res['aggregate']['undefined_cells']}")
    audio = sum(r.get("duration") or 0.0 for r in rows)
    return {"schema": R.SCHEMA, "model": model, "manifest": manifest, "ruler_status": ruler_status,
            "aggregate": res["aggregate"], "safety": res["safety"], "cell_sizes": sizes, "warnings": warns,
            "rtfx": rtfx(audio, wall_sec) if wall_sec else None}


def evaluate(model_path: str, manifest_path: str, out_dir: str, transcriber: Callable | None = None, *,
             batch_size: int = 16, limit: int | None = None, ruler_status: str = "unspecified",
             allow_untested: bool = False, family: str | None = None, device: str | None = None) -> dict:
    rows = read_manifest(manifest_path, limit, family)
    if transcriber is None:
        from .transcribe import NemoTranscriber
        transcriber = NemoTranscriber(model_path, batch_size=batch_size, allow_untested=allow_untested,
                                      workdir=out_dir, device=device)
    rows, wall = run_transcription(rows, transcriber)
    rep = build_report(rows, model={"path": Path(model_path).name, "sha256": sha256_file(model_path)
                                    if Path(model_path).is_file() else ""},
                       manifest={"path": Path(manifest_path).name, "sha256": sha256_file(manifest_path),
                                 "n_rows": len(rows)}, wall_sec=wall, ruler_status=ruler_status)
    R.write_report(rep, out_dir)
    with open(Path(out_dir) / "utterances.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rep
