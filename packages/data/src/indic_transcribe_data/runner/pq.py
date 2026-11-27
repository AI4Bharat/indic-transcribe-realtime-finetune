"""Deterministic Parquet IO: fixed schemas, zstd, no pandas metadata, rows pre-sorted by the caller."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..util import atomic_write_bytes, canonical_json

REC_SCHEMA = pa.schema([("item_id", pa.string()), ("record_json", pa.string())])
REJECT_SCHEMA = pa.schema([("item_id", pa.string()), ("stage", pa.string()), ("reason_code", pa.string()),
                           ("severity", pa.string()), ("detail", pa.string()), ("lang", pa.string()),
                           ("source_id", pa.string()), ("source_record_id", pa.string())])


def write_table(table: pa.Table, path: str | Path) -> None:
    import io
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=3, use_dictionary=False,
                   write_statistics=False, store_schema=False, version="2.6", data_page_version="1.0")
    atomic_write_bytes(path, buf.getvalue())


def write_records(records: list[dict], path) -> None:
    t = pa.table({"item_id": [r["item_id"] for r in records],
                  "record_json": [canonical_json(r) for r in records]}, schema=REC_SCHEMA)
    write_table(t, path)


def read_records(path) -> list[dict]:
    return [json.loads(s) for s in pq.read_table(path).column("record_json").to_pylist()]


def write_rows(rows: list[dict], schema: pa.Schema, path) -> None:
    cols = {f.name: [r.get(f.name) for r in rows] for f in schema}
    write_table(pa.table(cols, schema=schema), path)


def read_rows(path) -> list[dict]:
    return pq.read_table(path).to_pylist()
