"""Throughput: RTFx = audio seconds / wall seconds (higher is faster). Declares what the timer covered."""
from __future__ import annotations


def rtfx(audio_sec: float, wall_sec: float) -> dict:
    return {"audio_sec": audio_sec, "wall_sec": wall_sec,
            "rtfx": (audio_sec / wall_sec) if wall_sec > 0 else None,
            "rtf": (wall_sec / audio_sec) if audio_sec > 0 else None,
            "includes": "model.transcribe call incl. audio loading and preprocessing; batched; "
                        "batch size and GPU recorded in the report; NOT a latency percentile benchmark"}
