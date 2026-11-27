"""Shared helpers for the back half: canonical JSON/hashing, Parquet IO, segment audio access.

Row model: a *row* is the parsed ``row_json`` document (``itdb.canonical/v1.0``), the authoritative
representation in ``final/canonical.parquet`` (see docs/data/interfaces.md). Stages take row lists in and
return row lists out; the Parquet helpers keep WP2's fixed column layout so outputs stay readable by
any consumer of ``final/``.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SR = 16000


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm_sha256(pcm: np.ndarray) -> str:
    """SHA-256 of the s16le bytes of mono PCM (the convention of ``segment_pcm_sha256``)."""
    a = np.ascontiguousarray(pcm, dtype="<i2")
    return sha256_bytes(a.tobytes())


# ------------------------------------------------------------------------- Parquet IO
COLUMNS = ("example_id", "segment_id", "recording_id", "output_mode", "lang", "script", "duration", "decision",
           "reason_codes", "source_id", "speaker_id", "document_id", "canonical_pcm_sha256", "segment_pcm_sha256",
           "audio_uri", "start_sample", "num_samples", "text", "row_json")


def _schema():
    import pyarrow as pa
    s, i, d = pa.string(), pa.int64(), pa.float64()
    return pa.schema([
        ("example_id", s), ("segment_id", s), ("recording_id", s), ("output_mode", s), ("lang", s), ("script", s),
        ("duration", d), ("decision", s), ("reason_codes", pa.list_(s)), ("source_id", s), ("speaker_id", s),
        ("document_id", s), ("canonical_pcm_sha256", s), ("segment_pcm_sha256", s), ("audio_uri", s),
        ("start_sample", i), ("num_samples", i), ("text", s), ("row_json", s),
    ])


def row_columns(row: dict) -> dict:
    a, src, q = row["audio"], row["source"], row["quality"]
    mode = row["output_mode"]
    return {
        "example_id": row["example_id"], "segment_id": row["segment_id"], "recording_id": row["recording_id"],
        "output_mode": mode, "lang": row["language"]["target_lang"], "script": row["language"]["script"],
        "duration": float(a["duration"]), "decision": q["decision"], "reason_codes": list(q["reason_codes"]),
        "source_id": src.get("source_id"), "speaker_id": src.get("speaker_id"), "document_id": src.get("document_id"),
        "canonical_pcm_sha256": a["canonical_pcm_sha256"], "segment_pcm_sha256": a["segment_pcm_sha256"],
        "audio_uri": a["uri"], "start_sample": int(a["start_sample"]), "num_samples": int(a["num_samples"]),
        "text": row["text"]["targets"][mode]["text"], "row_json": canonical_json(row),
    }


def write_canonical_parquet(path: str | os.PathLike, rows: Sequence[dict]) -> str:
    """Write rows sorted by example_id (zstd 3, no pandas metadata). Returns the file sha256."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = [row_columns(r) for r in sorted(rows, key=lambda r: r["example_id"])]
    table = pa.Table.from_pylist(cols, schema=_schema()) if cols else _schema().empty_table()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path), compression="zstd", compression_level=3, store_schema=False)
    return sha256_file(path)


def read_canonical_parquet(path: str | os.PathLike) -> list[dict]:
    """Parsed ``row_json`` documents, sorted by example_id."""
    import pyarrow.parquet as pq
    t = pq.read_table(str(path), columns=["example_id", "row_json"]).to_pylist()
    return [json.loads(r["row_json"]) for r in sorted(t, key=lambda r: r["example_id"])]


def read_sidecars(path: str | os.PathLike) -> list[dict]:
    """``qa_sidecar.parquet`` as a list of column dicts (``sidecar_json`` is parsed into ``sidecar``)."""
    import pyarrow.parquet as pq
    out = []
    for r in pq.read_table(str(path)).to_pylist():
        sj = r.pop("sidecar_json", None)
        r["sidecar"] = json.loads(sj) if sj else None
        out.append(r)
    return sorted(out, key=lambda r: r["example_id"])


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")
    return sha256_file(path)


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------------- audio
class UnsafePath(ValueError):
    pass


def safe_join(root: str | os.PathLike, rel: str) -> Path:
    """Resolve ``rel`` under ``root``; absolute paths, drive letters, backslashes and ``..`` escapes are refused."""
    if not rel or rel.startswith(("/", "\\")) or "\\" in rel or (len(rel) > 1 and rel[1] == ":") or "\x00" in rel:
        raise UnsafePath(f"unsafe relative path {rel!r}")
    root_p = Path(root).resolve()
    p = (root_p / rel).resolve()
    if root_p != p and root_p not in p.parents:
        raise UnsafePath(f"path escapes root: {rel!r}")
    return p


def read_segment_pcm(audio_root: str | os.PathLike, row: dict) -> np.ndarray:
    """int16 mono PCM of the row's segment (cut out of the canonical recording FLAC)."""
    import soundfile as sf
    a = row["audio"]
    p = safe_join(audio_root, a["uri"])
    with sf.SoundFile(str(p)) as f:
        if f.samplerate != SR or f.channels != 1:
            raise ValueError(f"{a['uri']}: expected 16 kHz mono, got {f.samplerate} Hz x{f.channels}")
        f.seek(a["start_sample"])
        x = f.read(a["num_samples"], dtype="int16")
    return x


def encode_flac(pcm: np.ndarray) -> bytes:
    import soundfile as sf
    bio = io.BytesIO()
    sf.write(bio, np.asarray(pcm, dtype="<i2"), SR, format="FLAC", subtype="PCM_16")
    return bio.getvalue()


def decode_flac(data: bytes) -> tuple[np.ndarray, int, int]:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
    return x, sr, x.shape[1]


def by_segment(rows: Iterable[dict]) -> dict[str, dict]:
    """First row (by example_id) of every segment: audio/grouping are per-segment, targets per-row."""
    out: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["example_id"]):
        out.setdefault(r["segment_id"], r)
    return out


def speaker_key(row: dict) -> str | None:
    s = row["source"]
    return f"{s['source_id']}/{s['speaker_id']}" if s.get("speaker_id") else None


def document_key(row: dict) -> str | None:
    s = row["source"]
    return f"{s['source_id']}/{s['document_id']}" if s.get("document_id") else None


def is_training_eligible(row: dict) -> bool:
    return row["quality"]["decision"] in ("pass", "warn")


def partition_rows(rows: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """(canonical: pass|warn|review, quarantine: quarantine|fail) as in ``final/``."""
    keep, drop = [], []
    for r in rows:
        (drop if r["quality"]["decision"] in ("quarantine", "fail") else keep).append(r)
    return keep, drop
