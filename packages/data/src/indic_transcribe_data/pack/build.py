"""Build all packed formats from canonical rows.

Outputs under ``out_dir``::

    flat/<split>.jsonl  flat/audio/<h2>/<segment_id>.flac       (NeMo AED rows, audio paths relative to the manifest)
    nemo_tar/<split>/<lang>/<mode>/<source-slug>/audio_<k>.tar
                                                  sharded_manifests/manifest_<k>.json
                                                  manifest.jsonl  shards.json
    shar/<same family dirs>/cuts.<k>.jsonl.gz  recording.<k>.tar   (Lhotse SHAR)
    examples.jsonl      per-example expectations derived from the canonical rows (read-back oracle)
    pack_index.json     families, shards (sha256, counts, durations), flat manifests, dataset_hash

A pack directory holds exactly one pack: whatever an earlier pack left there is removed before the first write, so a
re-split or a smaller dataset never leaves shards of the previous build behind (the attestation's closure hash covers
every file under the directory). Only a directory that an earlier pack demonstrably wrote is cleared: it holds
``pack_index.json`` (a finished pack) or ``.itdb-pack-in-progress`` (written before anything else is touched and removed
after ``pack_index.json``, so an interrupted pack is recognised too). A directory with files that are not part of a pack,
or with ``flat/``, ``nemo_tar/``, ``shar/`` or ``examples.jsonl`` but neither of those two files, is refused untouched.

Shards close at 1 GiB or 5,000 examples (D-12). Tar members are named ``audio/<h2>/<segment_id>.flac``;
original paths/basenames never reach the output. Rows are ordered by a stable hash of ``example_id``.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from indic_transcribe_contracts import mode_from_flags, validate_canonical_row, validate_nemo_row  # noqa: F401
from indic_transcribe_contracts import policy
from indic_transcribe_contracts.modes import MODES

from . import names
from .common import (SR, canonical_json, encode_flac, pcm_sha256, read_segment_pcm, sha256_bytes, sha256_file,
                     sha256_text, write_jsonl)


class PackError(RuntimeError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors[:6]) + (f" (+{len(self.errors) - 6} more)" if len(self.errors) > 6 else ""))


@dataclass
class PackConfig:
    model: str = "flex"
    target_shard_bytes: int = policy.SHARDS["target_shard_bytes"]
    max_examples_per_shard: int = policy.SHARDS["max_examples_per_shard"]
    formats: tuple = ("flat", "nemo_tar", "shar")
    splits: tuple = ("train", "dev", "test")
    minimum_shards_per_rank: int = policy.SHARDS["minimum_shards_per_rank"]
    verify_row_pcm_hash: bool = True


def realtime_row_from_canonical(row: dict, audio_filepath: str, shard_id) -> dict:
    """Realtime training row: NeMo reads audio_filepath, duration, text and target_lang (tokenizer key + prompt key)."""
    lg = row["language"]
    return {
        "id": row["example_id"], "schema_version": "itdb.nemo-rnnt-prompt/v1.0", "audio_filepath": audio_filepath,
        "duration": row["audio"]["duration"], "text": row["text"]["targets"]["native"]["text"],
        "lang": lg["target_lang"], "source_lang": lg["source_lang"], "target_lang": lg["target_lang"],
        "taskname": "asr", "shard_id": shard_id, "segment_id": row["segment_id"],
        "provenance_ref": (row.get("provenance") or {}).get("provenance_ref")
        or "prov-" + sha256_text(row["example_id"])[:16],
    }


def nemo_row_from_canonical(row: dict, audio_filepath: str, shard_id, model: str = "flex") -> dict:   # int shard id for NeMo tar manifests, str elsewhere
    if model == "realtime":
        return realtime_row_from_canonical(row, audio_filepath, shard_id)
    mode = row["output_mode"]
    itn, rom = MODES[mode].nemo_flags
    lg = row["language"]
    return {
        "id": row["example_id"], "schema_version": "itdb.nemo-aed/v1.0", "audio_filepath": audio_filepath,
        "duration": row["audio"]["duration"], "text": row["text"]["targets"][mode]["text"],
        "lang": lg["target_lang"], "source_lang": lg["source_lang"], "target_lang": lg["target_lang"],
        "taskname": "asr", "itn": itn, "romanized": rom, "pnc": "yes",
        "shard_id": shard_id, "segment_id": row["segment_id"],
        "provenance_ref": (row.get("provenance") or {}).get("provenance_ref")
        or "prov-" + sha256_text(row["example_id"])[:16],
    }


def _stable_key(example_id: str) -> str:
    return hashlib.sha256(example_id.encode()).hexdigest()


def _tar_member_bytes(name: str, data: bytes) -> tuple[tarfile.TarInfo, int]:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
    return ti, 512 + ((len(data) + 511) // 512) * 512


def validate_for_pack(rows: list[dict], cfg: PackConfig) -> list[dict]:
    """Eligible rows only (pass|warn); every row must validate and ids must be unique/safe."""
    errs, keep = [], []
    ids, seg_modes = set(), set()
    for r in rows:
        if r["quality"]["decision"] not in ("pass", "warn"):
            continue
        e = validate_canonical_row(r, model=cfg.model)
        if e:
            errs.append(f"{r.get('example_id')}: {e[0]}")
            continue
        try:
            names.check_id(r["segment_id"], "segment_id")
            names.check_id(r["example_id"], "example_id")
        except names.NameError_ as exc:
            errs.append(str(exc))
            continue
        if r["example_id"] in ids:
            errs.append(f"duplicate example_id {r['example_id']}")
        ids.add(r["example_id"])
        if (r["segment_id"], r["output_mode"]) in seg_modes:
            errs.append(f"duplicate (segment_id, mode) {r['segment_id']}/{r['output_mode']}")
        seg_modes.add((r["segment_id"], r["output_mode"]))
        if r["grouping"].get("split") not in cfg.splits:
            errs.append(f"{r['example_id']}: split missing or not in {cfg.splits}")
        keep.append(r)
    try:
        names.assert_no_collisions({r["segment_id"] for r in keep}, "segment_id")
        names.assert_no_collisions(ids, "example_id")
    except names.NameError_ as exc:
        errs.append(str(exc))
    if errs:
        raise PackError(errs)
    return sorted(keep, key=lambda r: r["example_id"])


def _families(rows: list[dict]) -> dict[str, list[dict]]:
    fam: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = names.family_key(r["grouping"]["split"], r["language"]["target_lang"], r["output_mode"],
                               r["source"]["source_id"])
        fam[key].append(r)
    for k in fam:
        fam[k].sort(key=lambda r: _stable_key(r["example_id"]))
    return dict(sorted(fam.items()))


class _AudioCache:
    """Decode+encode each segment once per pack (a segment appears once per mode)."""

    def __init__(self, audio_root, verify):
        self.root, self.verify, self.mem = audio_root, verify, {}

    def get(self, row: dict) -> tuple[bytes, str, int]:
        sid = row["segment_id"]
        if sid not in self.mem:
            pcm = read_segment_pcm(self.root, row)
            h = pcm_sha256(pcm)
            if self.verify and h != row["audio"]["segment_pcm_sha256"]:
                raise PackError([f"{sid}: segment PCM hash differs from canonical row"])
            if len(pcm) != row["audio"]["num_samples"]:
                raise PackError([f"{sid}: sample count {len(pcm)} != num_samples {row['audio']['num_samples']}"])
            self.mem[sid] = (encode_flac(pcm), h, len(pcm))
            if len(self.mem) > 2048:
                self.mem.pop(next(iter(self.mem)))
        return self.mem[sid]


def _shard_groups(items: list[tuple[dict, int]], cfg: PackConfig) -> list[list[tuple[dict, int]]]:
    """Split (row, member_size) lists at the byte/example caps."""
    out, cur, cur_bytes = [], [], 0
    for row, size in items:
        est = 512 + ((size + 511) // 512) * 512            # tar header + padded payload
        # tarfile pads the archive to a 10240-byte record; SHAR adds a small .json member per cut
        if cur and (len(cur) >= cfg.max_examples_per_shard or cur_bytes + est + 10240 + 1024 * (len(cur) + 1) > cfg.target_shard_bytes):
            out.append(cur)
            cur, cur_bytes = [], 0
        cur.append((row, size))
        cur_bytes += est
    if cur:
        out.append(cur)
    return out


PACK_MARKER = ".itdb-pack-in-progress"      # present from the first write of a pack until its pack_index.json is written
PACK_ENTRIES = ("flat", "nemo_tar", "shar", "examples.jsonl", "pack_index.json", PACK_MARKER)   # all a pack directory may hold


def _written_by_a_pack(out: Path) -> bool:
    """True when ``out`` holds the marker of an interrupted pack or the index of a finished one."""
    if (out / PACK_MARKER).is_file():
        return True
    try:
        idx = json.loads((out / "pack_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(idx, dict) and str(idx.get("schema", "")).startswith("itdb.pack/")


def clear_previous_pack(out: Path) -> None:
    """Remove an earlier pack from ``out`` (see the module docstring); refuse a directory that holds anything else, and a
    directory with pack-named entries that no pack demonstrably wrote. Nothing is deleted when it refuses."""
    if not out.exists():
        return
    foreign = sorted(p.name for p in out.iterdir() if p.name not in PACK_ENTRIES)
    if foreign:
        raise PackError([f"{out} holds entries that are not part of a pack: {foreign[:5]}. Every file under the pack "
                         "directory is covered by the attestation, so the packer only writes into an empty directory or "
                         "over an earlier pack. Remove them or choose another directory"])
    present = sorted(p.name for p in out.iterdir())
    if present and not _written_by_a_pack(out):
        raise PackError([f"{out} holds {present} but no pack_index.json and no {PACK_MARKER}, so nothing shows that an "
                         "earlier itdb pack wrote them, and the packer does not delete them. If they are your own files, "
                         "choose another output directory. If they are what remains of an earlier pack, delete them "
                         "yourself and run again"])
    (out / PACK_MARKER).write_text("itdb pack in progress\n", encoding="utf-8")   # first: an interruption stays recognisable
    (out / "pack_index.json").unlink(missing_ok=True)       # then: without its index the directory is no longer a pack
    for name in PACK_ENTRIES:
        p = out / name
        if name == PACK_MARKER:
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)


def pack_dataset(rows: list[dict], audio_root, out_dir, cfg: PackConfig | None = None, *, finalize=None) -> dict:
    """``finalize(index)`` runs once every shard is on disk and before ``pack_index.json`` is written (the last write
    into the pack directory): the caller may record files derived from the index (the ``input_cfg`` files) in it."""
    cfg = cfg or PackConfig()
    if cfg.model == "realtime" and "shar" in cfg.formats:
        raise PackError(["realtime packs are NeMo tarred + flat manifests; SHAR is not emitted (formats: flat, nemo_tar)"])
    out = Path(out_dir)
    rows = validate_for_pack(rows, cfg)
    clear_previous_pack(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / PACK_MARKER).write_text("itdb pack in progress\n", encoding="utf-8")
    cache = _AudioCache(audio_root, cfg.verify_row_pcm_hash)
    fams = _families(rows)
    index: dict = {"schema": "itdb.pack/v1", "contract_version": "itcontracts/1.0", "model": cfg.model,
                   "config": {"target_shard_bytes": cfg.target_shard_bytes,
                              "max_examples_per_shard": cfg.max_examples_per_shard,
                              "formats": list(cfg.formats), "minimum_shards_per_rank": cfg.minimum_shards_per_rank},
                   "families": {}, "flat": {}, "warnings": []}
    oracle = []

    # ---- sizes are needed to shard: encode once per segment (cached)
    seg_size: dict[str, int] = {}
    for key, frs in fams.items():
        for r in frs:
            if r["segment_id"] not in seg_size:
                seg_size[r["segment_id"]] = len(cache.get(r)[0])
    for r in rows:
        data, h, n = cache.get(r)
        oracle.append({"example_id": r["example_id"], "segment_id": r["segment_id"], "split": r["grouping"]["split"],
                       "lang": r["language"]["target_lang"], "source_lang": r["language"]["source_lang"], "mode": r["output_mode"],
                       "family": names.family_key(r["grouping"]["split"], r["language"]["target_lang"],
                                                  r["output_mode"], r["source"]["source_id"]),
                       "text": r["text"]["targets"][r["output_mode"]]["text"], "num_samples": n,
                       "duration": r["audio"]["duration"], "pcm_sha256": h})

    # ---- flat JSONL + per-segment FLAC files
    if "flat" in cfg.formats:
        written = set()
        per_split: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            data, h, n = cache.get(r)
            rel = names.member_name(r["segment_id"])
            if r["segment_id"] not in written:
                p = out / "flat" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                written.add(r["segment_id"])
            nr = nemo_row_from_canonical(r, rel, "flat", cfg.model)
            e = validate_nemo_row(nr, model=cfg.model)
            if e:
                raise PackError([f"{r['example_id']}: {e[0]}"])
            per_split[r["grouping"]["split"]].append(nr)
        for sp, nrs in sorted(per_split.items()):
            h = write_jsonl(out / "flat" / f"{sp}.jsonl", nrs)
            index["flat"][sp] = {"manifest": f"flat/{sp}.jsonl", "sha256": h, "examples": len(nrs),
                                 "hours": sum(x["duration"] for x in nrs) / 3600.0}

    # ---- NeMo tar and SHAR
    shar_writer = None
    if "shar" in cfg.formats:
        from . import shar as shar_mod
        shar_writer = shar_mod
    for key, frs in fams.items():
        fam_info = {"split": frs[0]["grouping"]["split"], "lang": frs[0]["language"]["target_lang"],
                    "mode": frs[0]["output_mode"], "source": frs[0]["source"]["source_id"],
                    "examples": len(frs), "hours": sum(r["audio"]["duration"] for r in frs) / 3600.0}
        items = [(r, seg_size[r["segment_id"]]) for r in frs]
        groups = _shard_groups(items, cfg)
        if len(groups) < cfg.minimum_shards_per_rank:
            index["warnings"].append(f"{key}: {len(groups)} shard(s) < minimum_shards_per_rank {cfg.minimum_shards_per_rank}")
        if "nemo_tar" in cfg.formats:
            fam_info["nemo_tar"] = _write_nemo_family(out / "nemo_tar" / key, groups, cache, cfg, key)
            fam_info["nemo_tar"]["dir"] = f"nemo_tar/{key}"
        if shar_writer is not None:
            fam_info["shar"] = shar_writer.write_shar_family(out / "shar" / key, [[r for r, _ in g] for g in groups], cache)
            fam_info["shar"]["dir"] = f"shar/{key}"
        index["families"][key] = fam_info
    write_jsonl(out / "examples.jsonl", sorted(oracle, key=lambda o: o["example_id"]))
    index["examples_sha256"] = sha256_file(out / "examples.jsonl")
    index["totals"] = {"examples": len(rows), "segments": len({r["segment_id"] for r in rows}),
                       "families": len(fams)}
    index["dataset_hash"] = sha256_text(canonical_json(sorted(
        (o["example_id"], o["split"], o["text"], o["pcm_sha256"], o["num_samples"]) for o in oracle)))
    if finalize is not None:
        finalize(index)
    (out / "pack_index.json").write_text(json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    (out / PACK_MARKER).unlink()           # the pack is complete: pack_index.json now shows that a pack wrote it
    return index


def _write_nemo_family(fdir: Path, groups, cache: _AudioCache, cfg: PackConfig, key: str) -> dict:
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "sharded_manifests").mkdir(exist_ok=True)
    shards, all_rows = [], []
    for k, grp in enumerate(groups):
        shard_id = f"shard-{k:06d}"
        tar_path = fdir / f"audio_{k}.tar"
        members, mrows = [], []
        with tarfile.open(tar_path, "w", format=tarfile.GNU_FORMAT) as tf:
            for r, _ in sorted(grp, key=lambda t: t[0]["segment_id"]):     # deterministic member order
                data, _, _ = cache.get(r)
                name = names.member_name(r["segment_id"])
                ti, _sz = _tar_member_bytes(name, data)
                tf.addfile(ti, io.BytesIO(data))
                members.append(name)
        for r, _ in grp:
            mrows.append(nemo_row_from_canonical(r, names.member_name(r["segment_id"]), k, cfg.model))   # NeMo needs the INTEGER shard id
        for nr in mrows:
            e = validate_nemo_row(nr, model=cfg.model)
            if e:
                raise PackError([f"{nr['id']}: {e[0]}"])
        mh = write_jsonl(fdir / "sharded_manifests" / f"manifest_{k}.json", mrows)
        all_rows += mrows
        size = tar_path.stat().st_size
        shards.append({"shard_id": shard_id, "nemo_shard_id": k, "file": f"audio_{k}.tar", "sha256": sha256_file(tar_path), "bytes": size,
                       "manifest": f"sharded_manifests/manifest_{k}.json", "manifest_sha256": mh,
                       "n_members": len(members), "duration_sec": sum(x["duration"] for x in mrows),
                       "min_segment_id": min(x["segment_id"] for x in mrows),
                       "max_segment_id": max(x["segment_id"] for x in mrows),
                       "members": sorted(members)})
        if (size > cfg.target_shard_bytes and len(members) > 1) or len(members) > cfg.max_examples_per_shard:
            raise PackError([f"{key}/{shard_id}: shard over cap ({size} bytes, {len(members)} members)"])
    mh = write_jsonl(fdir / "manifest.jsonl", all_rows)
    doc = {"family": key, "manifest": "manifest.jsonl", "manifest_sha256": mh, "shards": shards,
           "n_members": sum(s["n_members"] for s in shards)}
    (fdir / "shards.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    # the per-shard hashes are repeated here so that pack_index.json (bound by the attestation's pack_index_sha256) names
    # every file a tarred run consumes; manifest.jsonl is the byte concatenation of the sharded manifests in shard order
    return {"shards_json": "shards.json", "n_shards": len(shards), "n_members": doc["n_members"],
            "manifest": "manifest.jsonl", "manifest_sha256": mh,
            "shards": [{k: s[k] for k in ("file", "sha256", "bytes", "manifest", "manifest_sha256", "n_members")} for s in shards]}
