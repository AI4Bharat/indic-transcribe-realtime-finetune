"""The one guard in front of the back half: ``load_verified_final`` (used by ``itdb backhalf`` AND the BackHalf stage)."""
from __future__ import annotations

import json
from pathlib import Path

from ..pack.common import sha256_file


class FinalError(RuntimeError):
    """The front half's ``final/`` is not usable (status, hashes, model mismatch). CLI exit code 3."""


class BackHalfRefused(FinalError):
    """The back half cannot produce a usable dataset from this input (no eligible rows, a required split is empty, the
    split settings contradict the registry). The message says what to change. CLI exit code 3, same as :class:`FinalError`."""


def load_verified_final(run_dir, model: str | None = None) -> dict:
    """Returns ``{"final": FINAL.json, "model": core|flex|realtime, "final_json_sha256": ...}``.

    Requires ``status == OK``; every file listed in ``FINAL.json["files"]`` must exist with the recorded SHA-256; the model is
    taken from ``FINAL.json["tokenizer"]["model"]`` and an explicit ``model`` that disagrees is an error."""
    final = Path(run_dir) / "final"
    fp = final / "FINAL.json"
    if not fp.exists():
        raise FinalError(f"{fp} is missing: run the front half first")
    fj = json.loads(fp.read_text(encoding="utf-8"))
    if fj.get("status") != "OK":
        raise FinalError(f"front half status is {fj.get('status')!r}: the back half refuses to pack it")
    bad = [n for n, h in sorted(fj.get("files", {}).items()) if not (final / n).exists() or sha256_file(final / n) != h]
    if bad or not fj.get("files"):
        raise FinalError(f"final/ files do not match FINAL.json hashes (or none recorded): {bad[:5]}")
    recorded = (fj.get("tokenizer") or {}).get("model")
    if recorded not in ("core", "flex", "realtime"):
        raise FinalError("FINAL.json records no tokenizer model")
    if model is not None and model != recorded:
        raise FinalError(f"--model {model} contradicts the front half's tokenizer model {recorded!r}")
    return {"final": fj, "model": recorded, "final_json_sha256": sha256_file(fp)}
