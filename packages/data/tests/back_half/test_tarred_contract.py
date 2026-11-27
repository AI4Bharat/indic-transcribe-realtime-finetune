"""Audit B1 / m10: what the tarred (NeMo-tar) and SHAR training routes consume is NeMo-readable and bound to the attestation.

The finetune gate binds a packed source through ``attestation.pack_index_sha256`` -> ``packed/pack_index.json`` -> per-family
hashes (contract: R1-R3 for the packer, S1-S5 for the ``input_cfg`` files). The tests that need NeMo run when a NeMo
interpreter is available (``$ITDB_NEMO_PYTHON`` or NeMo importable here) and are skipped otherwise.
"""
import gzip
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path

import pytest
import yaml

from indic_transcribe_data.attest import verify_attestation
from indic_transcribe_data.attest.pipeline import run_backhalf
from indic_transcribe_data.doctor.cli import main
from indic_transcribe_data.mix.input_cfg import load_input_cfg
from indic_transcribe_data.pack import readback, readback_nemo
from indic_transcribe_data.pack.common import read_jsonl, sha256_file
from indic_transcribe_data.split import SplitConfig

RATIOS = SplitConfig(ratios={"train": .6, "dev": .2, "test": .2})
BRACES = re.compile(r"_OP_(\d+)\.\.(\d+)_CL_")


@pytest.fixture(scope="module")
def built(corpus, tmp_path_factory):
    run, _, _ = corpus
    out = tmp_path_factory.mktemp("tarred") / "backhalf"
    summary = run_backhalf(run, out, split_cfg=RATIOS, created_at="2026-01-01T00:00:00Z")
    idx = json.loads((out / "packed" / "pack_index.json").read_text())
    return {"out": out, "pack": out / "packed", "idx": idx, "summary": summary,
            "att": json.loads((out / "gate_attestation.json").read_text())}


def expand(pattern: str) -> list[str]:
    """NeMo's ``_OP_a..b_CL_`` brace escape -> file names."""
    m = BRACES.search(pattern)
    if not m:
        return [pattern]
    return [pattern[:m.start()] + str(k) + pattern[m.end():] for k in range(int(m.group(1)), int(m.group(2)) + 1)]


def entry_files(e: dict, base: Path) -> list[Path]:
    if e["type"] == "lhotse_shar":
        return [base / e["shar_path"]]
    return [base / f for key in ("manifest_filepath", "tarred_audio_filepaths") for f in expand(e[key])]


# ------------------------------------------------------------------ the packer side of the contract (R1-R3)
def test_r1_family_manifest_is_the_byte_concatenation_of_its_sharded_manifests(built):
    n = 0
    for key, fam in built["idx"]["families"].items():
        d = built["pack"] / fam["nemo_tar"]["dir"]
        parts = b"".join((d / "sharded_manifests" / f"manifest_{k}.json").read_bytes() for k in range(fam["nemo_tar"]["n_shards"]))
        assert parts == (d / "manifest.jsonl").read_bytes(), key
        import hashlib
        assert hashlib.sha256(parts).hexdigest() == fam["nemo_tar"]["manifest_sha256"]
        n += 1
    assert n >= 3


def test_r2_pack_index_names_and_hashes_every_consumed_file_and_is_bound_by_the_attestation(built):
    pack, idx = built["pack"], built["idx"]
    assert built["att"]["pack_index_sha256"] == sha256_file(pack / "pack_index.json")
    named = {"pack_index.json", "examples.jsonl"}
    for key, fam in idx["families"].items():
        assert fam["split"] == key.split("/")[0] and not os.path.isabs(fam["nemo_tar"]["dir"]) and not os.path.isabs(fam["shar"]["dir"])
        nt, d = fam["nemo_tar"], fam["nemo_tar"]["dir"]
        assert len(nt["shards"]) == nt["n_shards"]
        for sh in nt["shards"]:
            assert sha256_file(pack / d / sh["file"]) == sh["sha256"] and (pack / d / sh["file"]).stat().st_size == sh["bytes"]
            assert sha256_file(pack / d / sh["manifest"]) == sh["manifest_sha256"]
            named |= {f"{d}/{sh['file']}", f"{d}/{sh['manifest']}"}
        named |= {f"{d}/manifest.jsonl", f"{d}/shards.json"}
        for sh in fam["shar"]["shards"]:
            sd = fam["shar"]["dir"]
            assert sha256_file(pack / sd / sh["cuts"]) == sh["cuts_sha256"]
            assert sha256_file(pack / sd / sh["recording"]) == sh["recording_sha256"]
            named |= {f"{sd}/{sh['cuts']}", f"{sd}/{sh['recording']}"}
    named |= {v["manifest"] for v in idx["flat"].values()}
    on_disk = {p.relative_to(pack).as_posix() for p in pack.rglob("*") if p.is_file() and "flat/audio/" not in p.as_posix()}
    assert on_disk == named                       # nothing consumable sits in the pack without being named by the index
    newest = max(p.stat().st_mtime_ns for p in pack.rglob("*") if p.is_file())
    assert (pack / "pack_index.json").stat().st_mtime_ns == newest          # the index is the last write into the pack


def test_r3_nemo_tar_names_and_integer_shard_ids(built):
    for fam in built["idx"]["families"].values():
        d = built["pack"] / fam["nemo_tar"]["dir"]
        for k, sh in enumerate(fam["nemo_tar"]["shards"]):
            assert sh["file"] == f"audio_{k}.tar" and sh["manifest"] == f"sharded_manifests/manifest_{k}.json"
            assert all(r["shard_id"] == k and isinstance(r["shard_id"], int) for r in read_jsonl(d / sh["manifest"]))


# ------------------------------------------------------------------ the input_cfg files (S1-S4)
@pytest.mark.parametrize("fmt", ["nemo_tar", "shar"])
def test_input_cfg_is_a_bare_list_with_paths_relative_to_the_file(built, fmt):
    p = built["out"] / f"input_cfg.{fmt}.yaml"
    doc = yaml.safe_load(p.read_text())
    assert isinstance(doc, list) and doc and all(isinstance(e, dict) for e in doc)          # S1
    train = {k: f for k, f in built["idx"]["families"].items() if f["split"] == "train"}
    assert len(doc) == len(train)
    for e in doc:
        assert abs(sum(x["weight"] for x in doc) - 1) < 1e-6 and set(e["tags"]) == {"lang", "mode", "source", "label_kind"}   # S4
        if fmt == "nemo_tar":
            assert e["type"] == "nemo_tarred" and "tarred_audio_filepaths" in e and "tarred_audio_filepath" not in e        # S2
            assert BRACES.search(e["manifest_filepath"]) and BRACES.search(e["tarred_audio_filepaths"])
        else:
            assert e["type"] == "lhotse_shar"
        for f in entry_files(e, p.parent):                                                  # S3
            assert f.exists(), f
        for k in ("manifest_filepath", "tarred_audio_filepaths", "shar_path"):
            assert not os.path.isabs(e.get(k, "x")) and e.get(k, "packed/").startswith("packed/")
    head = [l for l in p.read_text().splitlines() if l.startswith("#")]
    assert head[0].startswith("# itdb input_cfg v2") and any(f"dataset_hash={built['idx']['dataset_hash']}" in l for l in head)
    assert load_input_cfg(p) == doc


@pytest.mark.parametrize("fmt", ["nemo_tar", "shar"])
def test_absolute_rendering_resolves_from_anywhere_and_is_rewritten_after_a_move(built, fmt, tmp_path, monkeypatch, capsys):
    rel = load_input_cfg(built["out"] / f"input_cfg.{fmt}.yaml")
    ab = load_input_cfg(built["out"] / f"input_cfg.{fmt}.abs.yaml")
    assert [{k: v for k, v in e.items() if "path" not in k} for e in ab] == [{k: v for k, v in e.items() if "path" not in k} for e in rel]
    monkeypatch.chdir(tmp_path)                       # an unrelated working directory
    for e in ab:
        assert all(f.is_absolute() and f.exists() for f in entry_files(e, Path("/nonexistent")))
    moved = tmp_path / "elsewhere"
    shutil.copytree(built["out"], moved, ignore=shutil.ignore_patterns("flat", "report"))
    assert main(["input-cfg", str(moved)]) == 0
    assert str(moved / f"input_cfg.{fmt}.abs.yaml") in capsys.readouterr().out
    for e in load_input_cfg(moved / f"input_cfg.{fmt}.abs.yaml"):
        files = entry_files(e, Path("/nonexistent"))
        assert all(str(f).startswith(str(moved.resolve())) and f.exists() for f in files)
    # the portable file is untouched by the move, so its attested hash still holds
    assert sha256_file(moved / f"input_cfg.{fmt}.yaml") == built["idx"]["input_cfg"][fmt]["sha256"]


def test_input_cfg_hash_is_recorded_in_the_index_and_checked_by_verify_attestation(built, tmp_path, capsys):
    out = tmp_path / "copy"
    shutil.copytree(built["out"], out)
    att, pack = built["att"], out / "packed"
    for fmt in ("nemo_tar", "shar"):
        assert built["idx"]["input_cfg"][fmt]["sha256"] == sha256_file(out / f"input_cfg.{fmt}.yaml")
    assert verify_attestation(att, pack) == []
    assert main(["verify-attestation", str(out / "gate_attestation.json"), str(pack)]) == 2          # UNVERIFIED: no tokenizer
    said = capsys.readouterr().out
    assert "input_cfg.nemo_tar.yaml, input_cfg.shar.yaml beside it" in said and "gate status: UNVERIFIED" in said
    # a changed sampling weight is a different mix than the attested one
    p = out / "input_cfg.shar.yaml"
    doc = load_input_cfg(p)
    doc[0]["weight"] = 0.999
    p.write_text(yaml.safe_dump(doc))
    errs = verify_attestation(att, pack)
    assert errs == ["attestation_stale: input_cfg.shar.yaml changed (its paths or sampling weights are not the attested ones)"]
    assert main(["verify-attestation", str(out / "gate_attestation.json"), str(pack)]) == 1
    # a pack copied without the files beside it still verifies (they are needed for the tarred and SHAR routes only)
    p.unlink()
    assert verify_attestation(att, pack) == []


def test_verify_attestation_says_pass_only_for_a_pass(built, tmp_path, capsys):
    att = dict(built["att"], status="PASS", invariants={k: True for k in built["att"]["invariants"]})
    p = tmp_path / "att.json"
    p.write_text(json.dumps(att))
    assert main(["verify-attestation", str(p), str(built["pack"])]) == 0
    assert "gate status: PASS" in capsys.readouterr().out
    p.write_text(json.dumps(dict(att, status="FAIL")))
    assert main(["verify-attestation", str(p), str(built["pack"])]) == 1


# ------------------------------------------------------------------ SHAR cuts carry the prompt fields (m10 / S5)
def test_shar_cuts_carry_the_same_prompt_fields_as_the_nemo_tar_rows(built):
    pack, idx = built["pack"], built["idx"]
    fields = ("source_lang", "target_lang", "lang", "taskname", "pnc", "itn", "romanized")
    tar_rows, modes = {}, set()
    for fam in idx["families"].values():
        for r in read_jsonl(pack / fam["nemo_tar"]["dir"] / "manifest.jsonl"):
            tar_rows[r["id"]] = {k: r[k] for k in fields}
    n = 0
    for fam in idx["families"].values():
        for sh in fam["shar"]["shards"]:
            with gzip.open(pack / fam["shar"]["dir"] / sh["cuts"], "rt", encoding="utf-8") as f:
                for line in f:
                    cut = json.loads(line)
                    assert {k: cut["custom"][k] for k in fields} == tar_rows[cut["id"]], cut["id"]
                    assert {"source_lang", "target_lang"} <= set(cut["custom"])          # NeMo's canary2 formatter refuses a cut without them
                    modes.add((cut["custom"]["itn"], cut["custom"]["romanized"]))
                    n += 1
    assert n == len(tar_rows) and modes == {("false", "false"), ("true", "false"), ("false", "true")}   # native, itn, romanized


def test_readback_fails_on_a_shar_cut_whose_prompt_fields_contradict_its_mode(built, tmp_path):
    out = tmp_path / "p"
    shutil.copytree(built["pack"], out)
    idx = json.loads((out / "pack_index.json").read_text())
    fam = next(f for f in idx["families"].values() if f["mode"] == "itn")
    sh = fam["shar"]["shards"][0]
    cp = out / fam["shar"]["dir"] / sh["cuts"]
    with gzip.open(cp, "rt", encoding="utf-8") as f:
        cuts = [json.loads(line) for line in f]
    cuts[0]["custom"]["itn"] = "false"                       # an ITN target that would be trained with <|noitn|>
    with gzip.open(cp, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cuts))
    sh["cuts_sha256"] = sha256_file(cp)
    (out / "pack_index.json").write_text(json.dumps(idx))
    errs = readback(out).errors
    assert any(e.startswith(f"shar:{cuts[0]['id']}: prompt fields") for e in errs), errs[:5]
    assert readback(built["pack"]).ok


# ------------------------------------------------------------------ NeMo's own readers (skipped without NeMo)
def nemo_python():
    py = os.environ.get("ITDB_NEMO_PYTHON")
    if py and Path(py).exists():
        return py
    if importlib.util.find_spec("nemo") is not None:
        import sys
        return sys.executable
    return None


needs_nemo = pytest.mark.skipif(nemo_python() is None, reason="no NeMo interpreter (set ITDB_NEMO_PYTHON)")


@needs_nemo
def test_nemo_loads_the_tars_the_shar_families_and_all_four_input_cfg_files(built):
    out = built["out"]
    cfgs = [out / f"input_cfg.{fmt}{kind}.yaml" for fmt in ("nemo_tar", "shar") for kind in ("", ".abs")]
    rep, status = readback_nemo(built["pack"], nemo_python(), input_cfg=cfgs)
    assert status == "passed" and rep.errors == [], rep.errors[:5]
    n = built["idx"]["totals"]["examples"]
    assert rep.counts == {"nemo_loader": n, "nemo_shar_loader": n}
    assert {k: v["paths"] for k, v in rep.nemo["input_cfg"].items()} == {
        "input_cfg.nemo_tar.yaml": "relative", "input_cfg.nemo_tar.abs.yaml": "absolute",
        "input_cfg.shar.yaml": "relative", "input_cfg.shar.abs.yaml": "absolute"}
    assert all(v["cuts_drawn"] > 0 for v in rep.nemo["input_cfg"].values())


@needs_nemo
def test_nemo_rejects_the_old_mapping_shape_and_the_singular_tar_key(built, tmp_path):
    """The two defects of the audited file: the check must see what NeMo sees."""
    entries = load_input_cfg(built["out"] / "input_cfg.nemo_tar.abs.yaml")
    old = tmp_path / "mapping.yaml"
    old.write_text(yaml.safe_dump({"input_cfg": entries, "metadata": {"alpha": 0.5}}))
    singular = tmp_path / "singular.yaml"
    singular.write_text(yaml.safe_dump([{("tarred_audio_filepath" if k == "tarred_audio_filepaths" else k): v
                                         for k, v in e.items()} for e in entries]))
    rep, status = readback_nemo(built["pack"], nemo_python(), input_cfg=[old, singular])
    assert status == "failed"
    assert any("mapping.yaml: top level is not a non-empty list" in e for e in rep.errors)
    assert any("singular.yaml" in e for e in rep.errors)


def test_input_cfg_headers_say_exactly_which_file_binds_the_sampling_weights():
    """Review F2: only ``input_cfg.<fmt>.yaml`` under that name has its weights bound; the ``.abs.yaml`` and copies do not."""
    from indic_transcribe_data.mix.input_cfg import render_input_cfg
    entries = [{"type": "lhotse_shar", "shar_path": "packed/shar/train/hi/native/src", "weight": 1.0, "tags": {}}]
    rel = render_input_cfg(entries, fmt="shar")
    ab = render_input_cfg(entries, fmt="shar", absolute=True)
    assert "sampling weights are bound only under this name: input_cfg.shar.abs.yaml and copies are not hash-checked" in rel
    assert "its sampling weights and tags are not (only input_cfg.shar.yaml's are)" in ab
