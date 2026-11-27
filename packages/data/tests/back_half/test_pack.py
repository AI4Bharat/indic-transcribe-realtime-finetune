import copy
import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

import synth
from indic_transcribe_contracts import validate_nemo_row
from indic_transcribe_data.pack import PackConfig, PackError, pack_dataset, readback, readback_lhotse
from indic_transcribe_data.pack.common import read_jsonl, sha256_file, safe_join, UnsafePath
from indic_transcribe_data.pack import names


def test_readback_ok_and_formats_agree(processed):
    rb = processed["readback"]
    assert rb.ok, rb.errors[:5]
    n = len(processed["index"]["families"])
    assert rb.counts["flat"] == rb.counts["nemo_tar"] == rb.counts["shar"] == rb.counts["oracle"] == processed["index"]["totals"]["examples"]
    assert rb.decoded_samples > 0
    # targets agree with the canonical rows (all three modes of hi present)
    oracle = {o["example_id"]: o for o in read_jsonl(processed["pack"] / "examples.jsonl")}
    rows = {r["example_id"]: r for r in processed["keep"] if r["quality"]["decision"] in ("pass", "warn")}
    assert set(oracle) == set(rows)
    for k, r in rows.items():
        assert oracle[k]["text"] == r["text"]["targets"][r["output_mode"]]["text"]
        assert oracle[k]["pcm_sha256"] == r["audio"]["segment_pcm_sha256"] and oracle[k]["num_samples"] == r["audio"]["num_samples"]
    assert {o["mode"] for o in oracle.values()} == {"native", "itn", "romanized"}


def test_all_manifest_rows_valid_nemo(processed):
    out = processed["pack"]
    for fam in processed["index"]["families"].values():
        for r in read_jsonl(out / fam["nemo_tar"]["dir"] / "manifest.jsonl"):
            assert validate_nemo_row(r, model="flex") == []
            assert r["audio_filepath"].startswith("audio/") and r["audio_filepath"].endswith(f"{r['segment_id']}.flac")
    for v in processed["index"]["flat"].values():
        for r in read_jsonl(out / v["manifest"]):
            assert validate_nemo_row(r, model="flex") == []


def test_lhotse_reader_agrees(processed):
    rep = readback_lhotse(processed["pack"])
    assert rep.ok, rep.errors[:5]
    assert rep.counts["lhotse"] == processed["index"]["totals"]["examples"]


def test_deterministic_bytes(processed, tmp_path):
    idx2 = pack_dataset(processed["keep"], processed["run"], tmp_path / "again", PackConfig())
    assert idx2["dataset_hash"] == processed["index"]["dataset_hash"]
    a, b = processed["index"], idx2
    for k, fam in a["families"].items():
        d1, d2 = processed["pack"] / fam["nemo_tar"]["dir"], tmp_path / "again" / b["families"][k]["nemo_tar"]["dir"]
        for tar in sorted(d1.glob("*.tar")):
            assert sha256_file(tar) == sha256_file(d2 / tar.name)
        d1, d2 = processed["pack"] / fam["shar"]["dir"], tmp_path / "again" / b["families"][k]["shar"]["dir"]
        for f in sorted(d1.iterdir()):
            assert sha256_file(f) == sha256_file(d2 / f.name)


def test_shard_caps_split_shards(processed, tmp_path):
    out = tmp_path / "small"
    idx = pack_dataset(processed["keep"], processed["run"], out, PackConfig(max_examples_per_shard=2))
    assert any(f["nemo_tar"]["n_shards"] > 1 for f in idx["families"].values())
    assert all(s["n_members"] <= 2 for f in idx["families"].values()
               for s in json.loads((out / f["nemo_tar"]["dir"] / "shards.json").read_text())["shards"])
    assert readback(out).ok
    out2 = tmp_path / "bytes"
    idx2 = pack_dataset(processed["keep"], processed["run"], out2, PackConfig(target_shard_bytes=150_000))
    assert any(f["nemo_tar"]["n_shards"] > 1 for f in idx2["families"].values())
    assert readback(out2).ok


def test_only_eligible_rows_are_packed(processed):
    oracle = {o["example_id"] for o in read_jsonl(processed["pack"] / "examples.jsonl")}
    review = {r["example_id"] for r in processed["keep"] if r["quality"]["decision"] == "review"}
    assert review and not (review & oracle)           # the near-duplicate held for review is not packed


# ---------------------------------------------------------------- corruption must be caught
def _fresh(processed, tmp_path):
    out = tmp_path / "p"
    shutil.copytree(processed["pack"], out)
    return out


def test_corrupt_tar_detected(processed, tmp_path):
    out = _fresh(processed, tmp_path)
    fam = next(iter(processed["index"]["families"].values()))
    tar = out / fam["nemo_tar"]["dir"] / "audio_0.tar"
    data = bytearray(tar.read_bytes())
    data[2000] ^= 0xFF
    tar.write_bytes(bytes(data))
    rb = readback(out)
    assert not rb.ok and any("sha256" in e for e in rb.errors)


def test_tampered_text_detected(processed, tmp_path):
    out = _fresh(processed, tmp_path)
    fam = next(iter(processed["index"]["families"].values()))
    m = out / fam["nemo_tar"]["dir"] / "sharded_manifests" / "manifest_0.json"
    rows = read_jsonl(m)
    rows[0]["text"] = rows[0]["text"] + " extra"
    m.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert not readback(out).ok


def test_missing_and_extra_members_detected(processed, tmp_path):
    out = _fresh(processed, tmp_path)
    fam = next(iter(processed["index"]["families"].values()))
    d = out / fam["shar"]["dir"]
    # drop one cut line -> cuts/members mismatch
    import gzip
    p = d / "cuts.000000.jsonl.gz"
    lines = gzip.open(p, "rt").read().splitlines()
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines[1:]) + "\n")
    rb = readback(out, formats=("shar",))
    assert not rb.ok


def test_orphan_flat_audio_detected(processed, tmp_path):
    out = _fresh(processed, tmp_path)
    (out / "flat" / "audio" / "zz").mkdir(parents=True)
    shutil.copy(next((out / "flat" / "audio").rglob("*.flac")), out / "flat" / "audio" / "zz" / "orphan.flac")
    assert any("orphan" in e for e in readback(out).errors)


def test_pcm_hash_mismatch_with_canonical_is_refused(processed, tmp_path):
    rows = copy.deepcopy(processed["keep"])
    r = next(r for r in rows if r["quality"]["decision"] == "pass")
    r["audio"]["segment_pcm_sha256"] = "0" * 64
    with pytest.raises(PackError, match="PCM hash"):
        pack_dataset(rows, processed["run"], tmp_path / "x", PackConfig(formats=("flat",)))


# ----------------------------------------------------------------------- adversarial names
def test_same_basename_different_dirs_do_not_collide_or_leak(tmp_path):
    run = tmp_path / "run"
    rows = []
    for i, d in enumerate(("a", "b", "c")):
        pcm = synth.make_audio(500 + i, 2.5)
        (run / d / "same").mkdir(parents=True)
        import soundfile as sf
        sf.write(str(run / d / "same" / "clip.flac"), pcm, 16000, format="FLAC", subtype="PCM_16")
        r = synth.make_row("en", "native", f"seg-{d}", f"rec-{d}", f"{d}/same/clip.flac", pcm, 0, len(pcm),
                           synth.sentence("en", np.random.default_rng(i)), "src-a", f"spk-{d}", f"doc-{d}")
        r["grouping"]["split"] = "train"
        rows.append(r)
    out = tmp_path / "out"
    pack_dataset(rows, run, out, PackConfig())
    assert readback(out).ok
    # every distinct segment is distinct in every format and no original path string reaches any output byte
    blob = b""
    for p in out.rglob("*"):
        if p.is_file():
            blob += p.name.encode() + b"\n"
            if p.suffix in (".json", ".jsonl", ".yaml"):
                blob += p.read_bytes()
            elif p.suffix == ".tar":
                with tarfile.open(p) as tf:
                    for ti in tf:
                        blob += ti.name.encode() + b"\n"
    assert b"same" not in blob and b"clip.flac" not in blob
    names_in_flat = {r["audio_filepath"] for r in read_jsonl(out / "flat" / "train.jsonl")}
    assert len(names_in_flat) == 3


@pytest.mark.parametrize("bad", ["../../etc/passwd", "/abs/path", "a/../b", "seg id", "seg\\x", "..", "a/b", "s\x00x", "", "é"])
def test_unsafe_ids_are_rejected(bad):
    with pytest.raises(names.NameError_):
        names.check_id(bad)


def test_traversal_in_audio_uri_is_rejected(processed, tmp_path):
    rows = copy.deepcopy(processed["keep"])
    r = next(r for r in rows if r["quality"]["decision"] == "pass")
    r["audio"]["uri"] = "../../outside.flac"
    with pytest.raises(PackError):                      # schema refuses it before any file is touched
        pack_dataset(rows, processed["run"], tmp_path / "x")
    with pytest.raises(UnsafePath):
        safe_join(processed["run"], "../x")
    with pytest.raises(UnsafePath):
        safe_join(processed["run"], "/etc/passwd")


def test_symlink_escape_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.flac").write_bytes(b"x")
    (root / "link.flac").symlink_to(tmp_path / "secret.flac")
    with pytest.raises(UnsafePath):
        safe_join(root, "link.flac")


def test_case_colliding_ids_are_refused(processed, tmp_path):
    rows = [copy.deepcopy(r) for r in processed["keep"] if r["quality"]["decision"] == "pass" and r["output_mode"] == "native"][:2]
    pcm_a = synth.read_pcm = None
    rows[0]["segment_id"], rows[0]["example_id"] = "seg-CaseX", "seg-CaseX.native"
    rows[1]["segment_id"], rows[1]["example_id"] = "seg-casex", "seg-casex.native"
    with pytest.raises(PackError, match="collides"):
        pack_dataset(rows, processed["run"], tmp_path / "c")


def test_duplicate_ids_refused(processed, tmp_path):
    rows = [copy.deepcopy(r) for r in processed["keep"] if r["quality"]["decision"] == "pass"][:2]
    rows[1]["example_id"] = rows[0]["example_id"]
    with pytest.raises(PackError, match="duplicate"):
        pack_dataset(rows, processed["run"], tmp_path / "d")


def test_tar_member_with_traversal_name_is_caught_by_reader(tmp_path):
    from indic_transcribe_data.pack.readback import iter_tar_members
    p = tmp_path / "evil.tar"
    import io
    with tarfile.open(p, "w") as tf:
        for name in ("../escape.flac", "/abs.flac", "ok.flac", "ok.flac"):
            ti = tarfile.TarInfo(name)
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"x"))
    errs = []
    names_ok = [n for n, _ in iter_tar_members(p, errs)]
    assert names_ok == ["ok.flac", "ok.flac"]
    assert sum("unsafe" in e for e in errs) == 2 and any("duplicate" in e for e in errs)


def test_family_slug_is_collision_proof():
    a, b = names.slug("src/a"), names.slug("src_a")
    assert a != b and "/" not in a
    assert names.family_key("train", "hi", "native", "../x").count("..") == 0
