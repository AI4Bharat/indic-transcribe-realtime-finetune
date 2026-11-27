import json
import random
import shutil
from pathlib import Path

import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail

import synth
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_contracts import validate
from indic_transcribe_data.attest.pipeline import run_backhalf
from indic_transcribe_data.attest import verify_attestation
from indic_transcribe_data.doctor.cli import main
from indic_transcribe_data.pack import readback
from indic_transcribe_data.pack.common import sha256_file, write_canonical_parquet, read_canonical_parquet
from indic_transcribe_data.split import SplitConfig


def _hashes(out: Path):
    h = {}
    for p in sorted(out.rglob("*")):
        # the report's audio links are relative to the (differently named) run directory; the *.abs.yaml renderings of
        # input_cfg hold this machine's absolute paths by design (the hashed, portable files are input_cfg.<fmt>.yaml)
        if p.is_file() and p.name != "index.html" and not p.name.endswith(".abs.yaml"):
            h[str(p.relative_to(out))] = sha256_file(p)
    return h


def test_end_to_end_synthetic_corpus(corpus, tmp_path):
    run, rows, extra = corpus
    out = tmp_path / "out"
    s = run_backhalf(run, out, split_cfg=SplitConfig(ratios={"train": .6, "dev": .2, "test": .2}), created_at="2026-01-01T00:00:00Z")
    assert s["readback_ok"] and s["leakage_hard"] == 0
    # no tokenizer dir and no NeMo interpreter: both are insufficient evidence, never a pass
    assert s["status"] == "UNVERIFIED" and set(s["unverified"]) == {"tokenizer_zero_unk", "tokenizer_fingerprint_matches", "shard_counts_match"}
    att = json.loads((out / "gate_attestation.json").read_text())
    assert validate("gate_attestation", att) == []
    assert verify_attestation(att, out / "packed") == []
    assert (out / "report" / "index.html").stat().st_size > 2000
    for f in ("dedup.json", "split_report.json", "mix.json", "mix_simulation.json", "readback.json", "leakage.json",
              "input_cfg.shar.yaml", "input_cfg.nemo_tar.yaml", "canonical.parquet", "split_registry.candidate.json"):
        assert (out / f).exists(), f
    assert readback(out / "packed").ok
    sim = json.loads((out / "mix_simulation.json").read_text())
    assert sim["max_abs_error_audio_fraction"] < 0.01


def test_shuffled_input_gives_identical_hashes(corpus, tmp_path):
    run, rows, _ = corpus
    cfg = SplitConfig(ratios={"train": .6, "dev": .2, "test": .2})
    a = tmp_path / "a"
    run_backhalf(run, a, split_cfg=cfg, created_at="2026-01-01T00:00:00Z")
    # same rows written in a different physical order into a second run dir (parquet is re-sorted by writer; shuffle the list)
    run2 = tmp_path / "run2"
    shutil.copytree(run, run2)
    shuffled = rows[:]
    random.Random(11).shuffle(shuffled)
    write_canonical_parquet(run2 / "final" / "canonical.parquet", shuffled)
    synth.write_final(run2 / "final")
    b = tmp_path / "b"
    run_backhalf(run2, b, split_cfg=cfg, created_at="2026-01-01T00:00:00Z")
    assert _hashes(a) == _hashes(b)


def test_append_run_keeps_existing_splits(corpus, tmp_path):
    run, rows, _ = corpus
    cfg = SplitConfig(ratios={"train": .6, "dev": .2, "test": .2})
    # first batch: first 14 recordings only
    def idx(r):
        t = r["recording_id"].split("-")[1]
        return int(t) if t.isdigit() else 10_000          # near/exact duplicates arrive in the second batch
    first = [r for r in rows if idx(r) < 14]
    run1 = tmp_path / "run1"
    shutil.copytree(run, run1)
    write_canonical_parquet(run1 / "final" / "canonical.parquet", first)
    synth.write_final(run1 / "final")
    reg = tmp_path / "registry.json"
    o1 = tmp_path / "o1"
    tk = find_assets_dir("flex")
    if tk is None:
        skip_or_fail("flex tokenizer not found: the registry is committed only on a PASS attestation")
    kw = dict(split_cfg=cfg, registry_path=reg, tokenizer_dir=tk, formats=("flat", "shar"))   # PASS needs a tokenizer; NeMo tar excluded
    r1 = run_backhalf(run1, o1, **kw)
    assert r1["status"] == "PASS" and reg.exists()
    s1 = {r["segment_id"]: r["grouping"]["split"] for r in read_canonical_parquet(o1 / "canonical.parquet")}
    o2 = tmp_path / "o2"
    run_backhalf(run, o2, **kw)          # all rows, same registry
    s2 = {r["segment_id"]: r["grouping"]["split"] for r in read_canonical_parquet(o2 / "canonical.parquet")}
    assert s1 and all(s2[k] == v for k, v in s1.items())
    assert len(s2) > len(s1)


def test_corrupt_pack_is_never_attested_pass(corpus, tmp_path):
    run, rows, _ = corpus
    out = tmp_path / "o"
    run_backhalf(run, out)
    tar = next((out / "packed" / "nemo_tar").rglob("audio_0.tar"))
    b = bytearray(tar.read_bytes())
    b[1500] ^= 0x55
    tar.write_bytes(bytes(b))
    assert not readback(out / "packed").ok


def test_cli_end_to_end(corpus, tmp_path, capsys):
    run, _, _ = corpus
    out = tmp_path / "cli"
    rc = main(["backhalf", str(run), str(out), "--lhotse-readback"])
    assert rc == 2                                   # UNVERIFIED (no tokenizer dir) is a distinct, non-zero exit
    assert main(["readback", str(out / "packed")]) == 0
    capsys.readouterr()
    # the attestation matches the pack, but it is UNVERIFIED: that is said, and it is not exit code 0
    assert main(["verify-attestation", str(out / "gate_attestation.json"), str(out / "packed")]) == 2
    said = capsys.readouterr().out
    assert "gate status: UNVERIFIED" in said and "does not pass" in said and "valid" not in said


def test_core_model_refuses_flex_only_modes(corpus, tmp_path):
    from indic_transcribe_data.pack import PackError
    from indic_transcribe_data.attest.final import FinalError
    run, _, _ = corpus
    with pytest.raises(FinalError, match="contradicts"):              # an explicit model must match FINAL.json
        run_backhalf(run, tmp_path / "core", model="core")
    run2 = tmp_path / "run2"
    shutil.copytree(run, run2)
    synth.write_final(run2 / "final", model="core")
    with pytest.raises(PackError, match="unsupported by core"):       # refuse loudly; never silently drop modes
        run_backhalf(run2, tmp_path / "core")
