"""Lhotse SHAR writer/reader (deterministic bytes, no re-encoding).

Layout per shard family directory (the Lhotse SHAR convention)::

    cuts.000000.jsonl.gz      one cut per line (MonoCut with a ``shar`` recording placeholder)
    recording.000000.tar      members ``<cut_id>.flac`` and ``<cut_id>.json`` (recording manifest)

Cut ids are the row ``example_id`` (unique per segment x mode); members never carry original paths.
The audio bytes are the same FLAC bytes used for the NeMo tar (no float round-trip: Lhotse's own
writer would re-encode through float32, which can move a sample by one LSB). Gzip and tar headers
are written with zeroed timestamps so identical input gives identical bytes. The pure-Python reader
below is used for the mandatory read-back; ``readback_lhotse`` additionally loads the same files with
Lhotse's own ``CutSet.from_shar``.
"""
from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

from . import names
from .common import SR, sha256_file


PROMPT_FIELDS = ("source_lang", "target_lang", "taskname", "pnc", "itn", "romanized")   # per-row fields of the prompt


def _cut_dict(row: dict) -> dict:
    mode = row["output_mode"]
    n = row["audio"]["num_samples"]
    dur = n / SR
    text = row["text"]["targets"][mode]["text"]
    lang = row["language"]["target_lang"]
    rid = row["example_id"]
    from indic_transcribe_contracts.modes import MODES
    itn, rom = MODES[mode].nemo_flags
    rec = {"id": rid, "sources": [{"type": "shar", "channels": [0], "source": ""}], "sampling_rate": SR,
           "num_samples": n, "duration": dur, "channel_ids": [0]}
    # cut-level custom fields are what NeMo's Canary prompt formatter reads (`cut.custom[...]`; it refuses a cut without
    # source_lang / target_lang and falls back to <|noitn|> without itn). Same names and values as a NeMo-tar manifest row.
    lg = row["language"]
    prompt = {"source_lang": lg["source_lang"], "target_lang": lg["target_lang"], "lang": lang, "taskname": "asr",
              "pnc": "yes", "itn": itn, "romanized": rom}
    return {"id": rid, "start": 0, "duration": dur, "channel": 0,
            "supervisions": [{"id": rid, "recording_id": rid, "start": 0, "duration": dur, "channel": 0, "text": text,
                              "language": lang, "custom": {"itn": itn, "romanized": rom, "mode": mode}}],
            "recording": rec,
            "custom": {"segment_id": row["segment_id"], "split": row["grouping"]["split"], "mode": mode, **prompt},
            "type": "MonoCut"}


def write_shar_family(fdir: Path, groups: list[list[dict]], cache) -> dict:
    fdir.mkdir(parents=True, exist_ok=True)
    shards = []
    for k, rows in enumerate(groups):
        rows = sorted(rows, key=lambda r: r["example_id"])
        tar_path, cuts_path = fdir / f"recording.{k:06d}.tar", fdir / f"cuts.{k:06d}.jsonl.gz"
        with tarfile.open(tar_path, "w", format=tarfile.GNU_FORMAT) as tf:
            for r in rows:
                data, _, _ = cache.get(r)
                cut = _cut_dict(r)
                for name, payload in ((f"{r['example_id']}.flac", data),
                                      (f"{r['example_id']}.json", (json.dumps(cut["recording"]) + "\n").encode())):
                    ti = tarfile.TarInfo(name)
                    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(payload), 0, 0o644, 0, 0, "", ""
                    tf.addfile(ti, io.BytesIO(payload))
        with open(cuts_path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for r in rows:
                gz.write((json.dumps(_cut_dict(r), sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
        shards.append({"cuts": cuts_path.name, "cuts_sha256": sha256_file(cuts_path), "recording": tar_path.name,
                       "recording_sha256": sha256_file(tar_path), "n_members": len(rows)})
    # the shard table lives in pack_index.json: Lhotse treats every other file in the directory as a data field
    return {"n_shards": len(shards), "n_members": sum(s["n_members"] for s in shards), "shards": shards}


def read_shar_family(fdir: Path, shards: list[dict], errors: list[str]):
    """Yield ``(cut_id, meta, flac_bytes)`` for every cut; ids in cuts and tar must agree one-to-one."""
    from .readback import iter_tar_members
    for s in shards:
        cp, tp = fdir / s["cuts"], fdir / s["recording"]
        if sha256_file(cp) != s["cuts_sha256"] or sha256_file(tp) != s["recording_sha256"]:
            errors.append(f"shar:{fdir.name}/{s['recording']}: sha256 mismatch")
        audio, meta = {}, {}
        for name, data in iter_tar_members(tp, errors):
            stem, _, ext = name.rpartition(".")
            (audio if ext == "flac" else meta if ext == "json" else {}).setdefault(stem, data)
            if ext not in ("flac", "json"):
                errors.append(f"shar:{tp.name}: unexpected member {name!r}")
        with gzip.open(cp, "rt", encoding="utf-8") as f:
            cuts = [json.loads(line) for line in f if line.strip()]
        ids = [c["id"] for c in cuts]
        if len(set(ids)) != len(ids) or set(ids) != set(audio) or set(audio) != set(meta) or len(ids) != s["n_members"]:
            errors.append(f"shar:{tp.name}: cuts/members mismatch [shard_count_mismatch]")
        for c in cuts:
            if c["id"] not in audio:
                continue
            sup = c["supervisions"][0]
            cc = c.get("custom") or {}
            yield c["id"], {"text": sup["text"], "duration": c["duration"], "lang": sup["language"],
                            "segment_id": cc["segment_id"] if cc else c.get("segment_id"),
                            "prompt": {k: cc.get(k) for k in PROMPT_FIELDS}}, audio[c["id"]]
