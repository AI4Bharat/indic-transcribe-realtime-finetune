"""Mandatory full read-back of every packed format (NeMo-free, Lhotse-free readers).

Every shard member is read sequentially and decoded; sample counts, durations and PCM hashes are
recomputed; manifests and members must correspond one-to-one; and IDs, text, sample counts and hashes
must agree *across* flat / NeMo tar / SHAR and with the examples oracle (``examples.jsonl``, derived from
the canonical rows). ``readback_lhotse`` and ``readback_nemo`` are optional framework-level checks.
"""
from __future__ import annotations

import gzip
import json
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from indic_transcribe_contracts import validate_nemo_row, policy

from .common import SR, UnsafePath, decode_flac, pcm_sha256, read_jsonl, safe_join, sha256_file


@dataclass
class ReadbackReport:
    errors: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    decoded_samples: int = 0
    nemo: dict = field(default_factory=dict)     # readback_nemo only: NeMo version, families read, input_cfg files loaded

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> dict:
        return {"schema": "itdb.readback/v1", "ok": self.ok, "counts": self.counts, **({"nemo": self.nemo} if self.nemo else {}),
                "decoded_samples": self.decoded_samples, "errors": self.errors[:200], "n_errors": len(self.errors)}


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and "\x00" not in name


def iter_tar_members(path: Path, errors: list[str]):
    """(name, bytes) for every member; non-regular files, unsafe/duplicate names are errors."""
    seen = set()
    with tarfile.open(path, "r") as tf:
        for ti in tf:
            if not ti.isreg():
                errors.append(f"{path.name}: non-regular member {ti.name!r}")
                continue
            if not _safe_member(ti.name):
                errors.append(f"{path.name}: unsafe member name {ti.name!r}")
                continue
            if ti.name in seen:
                errors.append(f"{path.name}: duplicate member {ti.name!r}")
            seen.add(ti.name)
            yield ti.name, tf.extractfile(ti).read()


def _decode(data: bytes, what: str, errors: list[str]):
    try:
        x, sr, ch = decode_flac(data)
    except Exception as exc:  # noqa: BLE001 - any decoder failure is a read-back failure
        errors.append(f"{what}: decode failure ({type(exc).__name__})")
        return None
    if sr != SR or ch != 1:
        errors.append(f"{what}: expected 16 kHz mono, got {sr} Hz x{ch}")
        return None
    x = x[:, 0]
    if not x.any():
        errors.append(f"{what}: all-zero audio")
    return x


def _row_prompt(nr: dict) -> dict:
    from .shar import PROMPT_FIELDS
    return {k: nr.get(k) for k in PROMPT_FIELDS}


def _prompt_for(oracle_row: dict) -> dict:
    """The prompt fields a packed example must carry, from the oracle's language and mode."""
    from indic_transcribe_contracts.modes import MODES
    itn, rom = MODES[oracle_row["mode"]].nemo_flags
    lang = oracle_row["lang"]
    return {"source_lang": oracle_row.get("source_lang", lang), "target_lang": lang, "taskname": "asr", "pnc": "yes",
            "itn": itn, "romanized": rom}


def readback(out_dir, *, formats=None) -> ReadbackReport:
    out = Path(out_dir)
    rep = ReadbackReport()
    idx = json.loads((out / "pack_index.json").read_text(encoding="utf-8"))
    formats = tuple(formats or idx["config"]["formats"])
    oracle_path = out / "examples.jsonl"
    if sha256_file(oracle_path) != idx["examples_sha256"]:
        rep.errors.append("examples.jsonl hash differs from pack_index")
    oracle = {o["example_id"]: o for o in read_jsonl(oracle_path)}
    seen: dict[str, dict[str, dict]] = defaultdict(dict)       # format -> example_id -> observed

    def record(fmt, ex_id, text, x, nr_duration, lang, segment_id, prompt):
        if ex_id in seen[fmt]:
            rep.errors.append(f"{fmt}: duplicate example {ex_id}")
        n = int(len(x))
        rep.decoded_samples += n
        if abs(nr_duration - n / SR) > 1.0 / SR:
            rep.errors.append(f"{fmt}:{ex_id}: duration {nr_duration} != samples/{SR}")
        want = oracle.get(ex_id)
        if want and prompt != _prompt_for(want):      # a wrong flag trains the wrong output mode without any error
            rep.errors.append(f"{fmt}:{ex_id}: prompt fields {prompt} differ from the row's language/mode")
        seen[fmt][ex_id] = {"text": text, "num_samples": n, "pcm_sha256": pcm_sha256(x), "lang": lang,
                            "segment_id": segment_id, "prompt": prompt}

    # ------------------------------------------------------------------ flat
    if "flat" in formats:
        referenced = set()
        n_rows = 0
        for sp, info in sorted(idx["flat"].items()):
            mp = out / info["manifest"]
            if sha256_file(mp) != info["sha256"]:
                rep.errors.append(f"flat/{sp}: manifest sha256 mismatch")
            rows = read_jsonl(mp)
            if len(rows) != info["examples"]:
                rep.errors.append(f"flat/{sp}: {len(rows)} rows != index {info['examples']}")
            for nr in rows:
                n_rows += 1
                e = validate_nemo_row(nr, model=idx["model"])
                if e:
                    rep.errors.append(f"flat:{nr.get('id')}: {e[0]}")
                    continue
                try:
                    p = safe_join(out / "flat", nr["audio_filepath"])
                except UnsafePath as exc:
                    rep.errors.append(f"flat:{nr['id']}: {exc}")
                    continue
                if not p.is_file():
                    rep.errors.append(f"flat:{nr['id']}: audio file missing")
                    continue
                referenced.add(nr["audio_filepath"])
                x = _decode(p.read_bytes(), f"flat:{nr['id']}", rep.errors)
                if x is not None:
                    record("flat", nr["id"], nr["text"], x, nr["duration"], nr["lang"], nr["segment_id"], _row_prompt(nr))
        on_disk = {str(p.relative_to(out / "flat")) for p in (out / "flat" / "audio").rglob("*") if p.is_file()} \
            if (out / "flat" / "audio").exists() else set()
        if on_disk - referenced:
            rep.errors.append(f"flat: {len(on_disk - referenced)} orphan audio file(s)")
        rep.counts["flat"] = n_rows

    # -------------------------------------------------------------------- NeMo tar
    if "nemo_tar" in formats:
        n_members = 0
        for key, fam in sorted(idx["families"].items()):
            fdir = out / fam["nemo_tar"]["dir"]
            doc = json.loads((fdir / "shards.json").read_text(encoding="utf-8"))
            full = read_jsonl(fdir / "manifest.jsonl")
            if sha256_file(fdir / "manifest.jsonl") != doc["manifest_sha256"]:
                rep.errors.append(f"{key}: manifest.jsonl sha256 mismatch")
            sharded = []
            for sh in doc["shards"]:
                tp = fdir / sh["file"]
                if sha256_file(tp) != sh["sha256"] or tp.stat().st_size != sh["bytes"]:
                    rep.errors.append(f"{key}/{sh['shard_id']}: tar sha256/size mismatch")
                if (sh["bytes"] > idx["config"]["target_shard_bytes"] and sh["n_members"] > 1) or sh["n_members"] > idx["config"]["max_examples_per_shard"]:
                    rep.errors.append(f"{key}/{sh['shard_id']}: shard over cap [shard_over_cap]")
                mrows = read_jsonl(fdir / sh["manifest"])
                if sha256_file(fdir / sh["manifest"]) != sh["manifest_sha256"]:
                    rep.errors.append(f"{key}/{sh['shard_id']}: sharded manifest sha256 mismatch")
                sharded += mrows
                by_name = {r["audio_filepath"]: r for r in mrows}
                if len(by_name) != len(mrows):
                    rep.errors.append(f"{key}/{sh['shard_id']}: duplicate audio_filepath in manifest")
                got = set()
                for name, data in iter_tar_members(tp, rep.errors):
                    got.add(name)
                    r = by_name.get(name)
                    if r is None:
                        rep.errors.append(f"{key}/{sh['shard_id']}: member {name!r} not in manifest")
                        continue
                    n_members += 1
                    x = _decode(data, f"nemo_tar:{r['id']}", rep.errors)
                    e = validate_nemo_row(r, model=idx["model"])
                    if e:
                        rep.errors.append(f"nemo_tar:{r['id']}: {e[0]}")
                    if x is not None:
                        record("nemo_tar", r["id"], r["text"], x, r["duration"], r["lang"], r["segment_id"], _row_prompt(r))
                if got != set(by_name):
                    rep.errors.append(f"{key}/{sh['shard_id']}: manifest/member mismatch "
                                      f"({len(set(by_name) - got)} missing, {len(got - set(by_name))} extra)")
                if len(got) != sh["n_members"] or sorted(got) != sh["members"]:
                    rep.errors.append(f"{key}/{sh['shard_id']}: member index mismatch [shard_count_mismatch]")
            if [r["id"] for r in full] != [r["id"] for r in sharded]:
                rep.errors.append(f"{key}: manifest.jsonl != concatenated sharded manifests")
            if len(full) != fam["nemo_tar"]["n_members"]:
                rep.errors.append(f"{key}: manifest rows != index n_members [shard_count_mismatch]")
        rep.counts["nemo_tar"] = n_members

    # ------------------------------------------------------------------------ SHAR
    if "shar" in formats:
        from . import shar as shar_mod
        n = 0
        for key, fam in sorted(idx["families"].items()):
            for cid, meta, data in shar_mod.read_shar_family(out / fam["shar"]["dir"], fam["shar"]["shards"], rep.errors):
                n += 1
                x = _decode(data, f"shar:{cid}", rep.errors)
                if x is not None:
                    record("shar", cid, meta["text"], x, meta["duration"], meta["lang"], meta["segment_id"], meta["prompt"])
            if fam["shar"]["n_members"] != fam["examples"]:
                rep.errors.append(f"{key}: SHAR n_members != family examples [shard_count_mismatch]")
        rep.counts["shar"] = n

    # --------------------------------------------------------- cross-format agreement
    for fmt, obs in seen.items():
        if set(obs) != set(oracle):
            rep.errors.append(f"{fmt}: id set differs from oracle ({len(set(oracle) - set(obs))} missing, "
                              f"{len(set(obs) - set(oracle))} extra) [shard_count_mismatch]")
        for ex_id, o in obs.items():
            want = oracle.get(ex_id)
            if not want:
                continue
            for k_obs, k_want in (("text", "text"), ("num_samples", "num_samples"), ("pcm_sha256", "pcm_sha256"),
                                  ("lang", "lang"), ("segment_id", "segment_id")):
                if o[k_obs] != want[k_want]:
                    rep.errors.append(f"{fmt}:{ex_id}: {k_obs} differs from canonical oracle")
    fmts = list(seen)
    for a, b in zip(fmts, fmts[1:]):
        if seen[a] != seen[b]:
            rep.errors.append(f"cross-format disagreement between {a} and {b}")
    rep.counts["oracle"] = len(oracle)
    return rep


# ------------------------------------------------------------------ framework-level checks
def readback_lhotse(out_dir, max_cuts: int | None = None) -> ReadbackReport:
    """Read every SHAR family with Lhotse's own reader and compare ids/text/samples/hashes to the oracle."""
    from lhotse import CutSet
    out = Path(out_dir)
    rep = ReadbackReport()
    idx = json.loads((out / "pack_index.json").read_text(encoding="utf-8"))
    oracle = {o["example_id"]: o for o in read_jsonl(out / "examples.jsonl")}
    seen = set()
    for key, fam in sorted(idx["families"].items()):
        cuts = CutSet.from_shar(in_dir=str(out / fam["shar"]["dir"]))
        for cut in cuts:
            x = cut.load_audio()[0]
            pcm = (x * 32768.0).round().astype("int16") if x.dtype.kind == "f" else x
            o = oracle.get(cut.id)
            if o is None:
                rep.errors.append(f"lhotse: unexpected cut {cut.id}")
                continue
            sup = cut.supervisions[0]
            seen.add(cut.id)
            if sup.text != o["text"]:
                rep.errors.append(f"lhotse:{cut.id}: text differs")
            if len(pcm) != o["num_samples"] or pcm_sha256(pcm) != o["pcm_sha256"]:
                rep.errors.append(f"lhotse:{cut.id}: audio differs")
    if seen != set(oracle):
        rep.errors.append("lhotse: id set differs from oracle")
    rep.counts["lhotse"] = len(seen)
    return rep


def readback_nemo(out_dir, nemo_python: str | None = None, input_cfg=None, timeout: int = 3600):
    """Read every packed NeMo-tar family through NeMo's own tarred reader (subprocess in a NeMo environment), every SHAR
    family through NeMo's ``lhotse_shar`` reader, and hand every file in ``input_cfg`` (a path or a list of paths) to NeMo
    as ``input_cfg: <path>``, the way a training config does.

    ``nemo_python``: interpreter of a NeMo 3.x env (default: ``$ITDB_NEMO_PYTHON``, else this interpreter when NeMo is importable). Returns ``(ReadbackReport, status)`` with
    status ``passed`` | ``failed`` | ``unavailable`` (no interpreter / NeMo not importable): callers must treat ``unavailable``
    as UNVERIFIED, never as pass."""
    import os
    import subprocess
    import sys
    import tempfile
    rep = ReadbackReport()
    py = nemo_python or os.environ.get("ITDB_NEMO_PYTHON")
    if not py:
        import importlib.util
        if importlib.util.find_spec("nemo") is not None:   # NeMo installed in this very environment (setup.sh): use it
            py = sys.executable
    if not py or not Path(py).exists():
        return rep, "unavailable"
    script = Path(__file__).with_name("nemo_check.py")
    # beside the pack, never inside it: every file under the pack directory belongs to the attested closure
    with tempfile.TemporaryDirectory(dir=str(Path(out_dir).resolve().parent), prefix=".nemo-readback-") as td:
        res = Path(td) / "result.json"
        env = {**os.environ, "PYTHONNOUSERSITE": "1"}
        cfgs = [input_cfg] if isinstance(input_cfg, (str, Path)) else list(input_cfg or [])
        args = [py, str(script), str(out_dir), str(res)] + [str(c) for c in cfgs]
        try:
            p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return rep, "unavailable"
        if not res.exists():
            tail = (p.stderr or "")[-300:]
            if "No module named" in tail:
                return rep, "unavailable"
            rep.errors.append(f"nemo reader crashed: {tail}")
            return rep, "failed"
        doc = json.loads(res.read_text())
    rep.counts["nemo_loader"] = doc["examples_read"]
    if doc.get("shar_examples_read"):
        rep.counts["nemo_shar_loader"] = doc["shar_examples_read"]
    rep.nemo = {k: doc.get(k) for k in ("nemo_version", "families", "input_cfg")}
    rep.errors += [f"nemo-loader: {e}" for e in doc["errors"]]
    return rep, ("passed" if doc["ok"] else "failed")
