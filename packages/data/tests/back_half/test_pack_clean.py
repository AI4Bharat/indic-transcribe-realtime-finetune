"""Audit M9: packing over an earlier pack leaves nothing of the earlier pack behind."""
import copy
import json
import shutil

import pytest

from indic_transcribe_data.attest.gate import artifact_closure
from indic_transcribe_data.pack import PackConfig, PackError, pack_dataset, readback
from indic_transcribe_data.pack.build import PACK_MARKER
from indic_transcribe_data.pack.common import sha256_file


def tree(root):
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def resplit(rows):
    """Every train row becomes a test row (what a re-split does to part of a dataset)."""
    out = copy.deepcopy(rows)
    for r in out:
        if r["grouping"]["split"] == "train":
            r["grouping"]["split"] = "test"
    return out


def test_repack_after_a_resplit_leaves_no_train_shards(processed, tmp_path):
    keep, run = processed["keep"], processed["run"]
    out = tmp_path / "packed"
    pack_dataset(keep, run, out, PackConfig())
    assert (out / "shar" / "train").is_dir() and (out / "nemo_tar" / "train").is_dir() and (out / "flat" / "train.jsonl").exists()
    moved = resplit(keep)
    idx = pack_dataset(moved, run, out, PackConfig())
    for fmt in ("shar", "nemo_tar"):
        assert not (out / fmt / "train").exists(), f"stale {fmt}/train survived the re-pack"
    assert not (out / "flat" / "train.jsonl").exists()
    assert not any(k.startswith("train/") for k in idx["families"])
    assert readback(out).ok
    # byte-identical to a pack of the same rows into a fresh directory: nothing depends on what was there before
    fresh = tmp_path / "fresh"
    pack_dataset(moved, run, fresh, PackConfig())
    assert tree(out) == tree(fresh) and artifact_closure(out) == artifact_closure(fresh)


def test_repack_with_fewer_formats_and_fewer_rows_is_clean(processed, tmp_path):
    keep, run = processed["keep"], processed["run"]
    out, fresh = tmp_path / "packed", tmp_path / "fresh"
    pack_dataset(keep, run, out, PackConfig())
    some = [r for r in keep if r["language"]["target_lang"] == "hi"]
    cfg = PackConfig(formats=("flat",))
    pack_dataset(some, run, out, cfg)
    pack_dataset(some, run, fresh, cfg)
    assert sorted(p.name for p in out.iterdir()) == ["examples.jsonl", "flat", "pack_index.json"]
    assert tree(out) == tree(fresh) and readback(out).ok


def test_an_interrupted_pack_is_cleared_too(processed, tmp_path):
    keep, run = processed["keep"], processed["run"]
    out, fresh = tmp_path / "packed", tmp_path / "fresh"
    pack_dataset(keep, run, out, PackConfig())

    def killed(index):                           # every shard is on disk, pack_index.json is not: a pack killed at the end
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        pack_dataset(keep, run, out, PackConfig(), finalize=killed)
    assert not (out / "pack_index.json").exists() and (out / PACK_MARKER).is_file()
    stale = out / "shar" / "train" / "xx" / "native" / "old-0000"
    stale.mkdir(parents=True)
    (stale / "cuts.000000.jsonl.gz").write_bytes(b"old")
    pack_dataset(keep, run, out, PackConfig())
    pack_dataset(keep, run, fresh, PackConfig())
    assert tree(out) == tree(fresh) and not (out / PACK_MARKER).exists()


@pytest.mark.parametrize("name", ["flat", "nemo_tar", "shar", "examples.jsonl"])
@pytest.mark.parametrize("index", [None, "{}", "not json"])
def test_pack_named_entries_that_no_pack_wrote_are_refused_untouched(processed, tmp_path, name, index):
    """A mis-pointed output directory that holds the user's own ``shar/`` (or ``flat/``, ...) loses nothing."""
    out = tmp_path / "packed"
    if name.endswith(".jsonl"):
        out.mkdir()
        (out / name).write_text("mine")
    else:
        (out / name / "sub").mkdir(parents=True)
        (out / name / "sub" / "mine.txt").write_text("mine")
    if index is not None:
        (out / "pack_index.json").write_text(index)
    before = tree(out)
    with pytest.raises(PackError, match="no pack_index.json and no .itdb-pack-in-progress.*choose another output directory"):
        pack_dataset(processed["keep"], processed["run"], out, PackConfig())
    assert tree(out) == before


def test_a_finished_pack_holds_no_marker_and_an_empty_directory_is_used(processed, tmp_path):
    out = tmp_path / "packed"
    out.mkdir()
    pack_dataset(processed["keep"], processed["run"], out, PackConfig())
    assert not (out / PACK_MARKER).exists() and readback(out).ok


def test_a_directory_with_foreign_files_is_refused_untouched(processed, tmp_path):
    out = tmp_path / "packed"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    with pytest.raises(PackError, match="not part of a pack.*notes.txt"):
        pack_dataset(processed["keep"], processed["run"], out, PackConfig())
    assert (out / "notes.txt").read_text() == "mine" and sorted(p.name for p in out.iterdir()) == ["notes.txt"]


def test_invalid_rows_do_not_destroy_the_existing_pack(processed, tmp_path):
    keep, run = processed["keep"], processed["run"]
    out = tmp_path / "packed"
    pack_dataset(keep, run, out, PackConfig())
    before = tree(out)
    bad = copy.deepcopy(keep)
    bad[0]["grouping"]["split"] = "nowhere"
    with pytest.raises(PackError):
        pack_dataset(bad, run, out, PackConfig())
    assert tree(out) == before


def test_backhalf_rerun_after_a_resplit_has_no_leftovers(corpus, tmp_path):
    from indic_transcribe_data.attest import verify_attestation
    from indic_transcribe_data.attest.pipeline import run_backhalf
    from indic_transcribe_data.split import SplitConfig
    run, _, _ = corpus
    out, fresh = tmp_path / "out", tmp_path / "fresh"
    a = SplitConfig(ratios={"train": .6, "dev": .2, "test": .2})
    b = SplitConfig(ratios={"train": .2, "dev": .2, "test": .6}, salt="other")
    run_backhalf(run, out, split_cfg=a, created_at="2026-01-01T00:00:00Z")
    run_backhalf(run, out, split_cfg=b, created_at="2026-01-01T00:00:00Z")       # UNVERIFIED runs freeze nothing
    run_backhalf(run, fresh, split_cfg=b, created_at="2026-01-01T00:00:00Z")
    assert tree(out / "packed") == tree(fresh / "packed")
    att = json.loads((out / "gate_attestation.json").read_text())
    assert att == json.loads((fresh / "gate_attestation.json").read_text()) and verify_attestation(att, out / "packed") == []
    # no cut id may sit under two splits
    idx = json.loads((out / "packed" / "pack_index.json").read_text())
    on_disk = {str(p.relative_to(out / "packed")) for p in (out / "packed" / "shar").rglob("*") if p.is_dir() and any(p.glob("cuts.*"))}
    assert on_disk == {f["shar"]["dir"] for f in idx["families"].values()}


# ------------------------------------------------------------------ the attestation side: unlisted files are an error
def _stale(pack):
    """What an earlier build used to leave behind: a tar, a SHAR family and a FLAC that no index names."""
    d = pack / "shar" / "train" / "xx" / "native" / "old-0000"
    d.mkdir(parents=True)
    (d / "cuts.000000.jsonl.gz").write_bytes(b"old")
    (pack / "nemo_tar" / "audio_99.tar").write_bytes(b"old")
    (pack / "flat" / "audio" / "zz").mkdir(parents=True, exist_ok=True)
    (pack / "flat" / "audio" / "zz" / "old.flac").write_bytes(b"old")
    return 3


def test_verify_attestation_fails_on_files_the_index_does_not_list(corpus, tmp_path):
    from indic_transcribe_data.attest import build_attestation, verify_attestation
    from indic_transcribe_data.attest.gate import unlisted_files
    from indic_transcribe_data.attest.pipeline import run_backhalf
    from indic_transcribe_data.pack.common import read_sidecars
    run, _, _ = corpus
    out = tmp_path / "out"
    run_backhalf(run, out, created_at="2026-01-01T00:00:00Z")
    pack = out / "packed"
    att = json.loads((out / "gate_attestation.json").read_text())
    assert unlisted_files(pack) == [] and verify_attestation(att, pack) == []
    n = _stale(pack)
    assert len(unlisted_files(pack)) == n
    assert any(e.startswith(f"unlisted_files: {n} file(s)") for e in verify_attestation(att, pack))
    # an attestation ISSUED over such a directory (its closure hash then covers the stale files) is refused as well
    from indic_transcribe_data.pack.common import read_canonical_parquet
    rows = read_canonical_parquet(out / "canonical.parquet")
    att2, ev2 = build_attestation(rows, pack, model="flex", readback=readback(pack),
                                  sidecars=read_sidecars(run / "final" / "qa_sidecar.parquet"))
    assert att2["status"] == "FAIL" and att2["invariants"]["shard_counts_match"] is False
    assert "not named by the pack index" in ev2["invariants"]["shard_counts_match"]["detail"]
    assert any(e.startswith("unlisted_files") for e in verify_attestation(att2, pack))


def test_second_backhalf_into_the_same_directory_leaves_nothing_unlisted(corpus, tmp_path):
    from indic_transcribe_data.attest import verify_attestation
    from indic_transcribe_data.attest.gate import unlisted_files
    from indic_transcribe_data.attest.pipeline import run_backhalf
    run, _, _ = corpus
    out = tmp_path / "out"
    run_backhalf(run, out)
    _stale(out / "packed")
    run_backhalf(run, out)             # the stale files sit inside flat/, nemo_tar/ and shar/: cleared with the old pack
    assert unlisted_files(out / "packed") == []
    assert verify_attestation(json.loads((out / "gate_attestation.json").read_text()), out / "packed") == []
