"""Ingest formats (jsonl/csv/tsv/kaldi/hf_folder), flex modes, recipes/ examples, synthetic fixture generator."""
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from indic_transcribe_data.config import load_recipe, parse_recipe
from indic_transcribe_data.runner import run_pipeline
from indic_transcribe_data.testing.synth import default_recipe_doc, synth_speechlike, write_corpus, write_wav

from .conftest import HI

import numpy as np

quiet = lambda m: None
REPO = Path(__file__).resolve().parents[4]  # repository root (recipes/)


def wavs(root, n, rng=np.random.default_rng(0)):
    names = []
    for i in range(n):
        write_wav(root / "wav" / f"f{i}.wav", synth_speechlike(3.0, rng), 16000)
        names.append(f"wav/f{i}.wav")
    return names


def run_src(tmp_path, srcs, tok, model="core"):
    rec = parse_recipe(yaml.safe_dump(default_recipe_doc("t", srcs, tok, model, hard_fail_policy="quarantine"), allow_unicode=True))
    run_pipeline(rec, tmp_path / "run", log=quiet)
    return pq.read_table(tmp_path / "run/final/canonical.parquet").to_pylist(), pq.read_table(tmp_path / "run/final/rejects.parquet").to_pylist()


def test_csv_tsv_kaldi_hf_folder(tmp_path, tok_dir):
    root = tmp_path / "d"
    f = wavs(root, 8)
    with open(root / "m.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["utt_id", "path", "transcript", "client_id"])
        w.writerow(["c1", f[0], HI, "sp1"])
        w.writerow(["c2", f[1], "यह किताब मेरे दोस्त ने मुझे दी थी.", "sp2"])
    with open(root / "m.tsv", "w", encoding="utf-8") as fh:
        fh.write("id\taudio_filepath\ttext\n" + f"t1\t{f[2]}\t{HI}\n")
    kd = root / "kaldi"
    kd.mkdir()
    (kd / "wav.scp").write_text(f"k1 {f[3]}\nk2 sox -t wav x.wav -t wav - |\n")
    (kd / "text").write_text(f"k1 {HI}\nk2 {HI}\n", encoding="utf-8")
    (kd / "utt2spk").write_text("k1 spkK\nk2 spkK\n")
    hf = root / "hf"
    (hf / "wav").mkdir(parents=True)
    (hf / "wav/h.wav").write_bytes((root / f[4]).read_bytes())
    (hf / "metadata.jsonl").write_text(json.dumps({"file_name": "wav/h.wav", "transcription": HI}, ensure_ascii=False) + "\n", encoding="utf-8")
    base = {"language": "hi", "license_id": "CC0-1.0", "redistribution_allowed": True}
    srcs = [{"id": "csvsrc", "format": "csv", "path": str(root / "m.csv"), "audio_root": str(root), **base,
             "columns": {"id": "utt_id", "audio": "path", "text": "transcript", "speaker": "client_id"}},
            {"id": "tsvsrc", "format": "tsv", "path": str(root / "m.tsv"), "audio_root": str(root), **base},
            {"id": "kaldisrc", "format": "kaldi", "path": str(kd), "audio_root": str(root), **base},
            {"id": "hfsrc", "format": "hf_folder", "path": str(hf), **base}]
    rows, rej = run_src(tmp_path, srcs, tok_dir)
    assert len(rows) == 5
    assert {r["source_record_id"] for r in rej} == {"k2"} and rej[0]["detail"] == "kaldi_pipe_command_unsupported"
    assert {r["speaker_id"] for r in rows if r["speaker_id"]} == {"sp1", "sp2", "spkK"}


def test_flex_modes_user_supplied_targets(tmp_path, flex_dir):
    root = tmp_path / "d"
    f = wavs(root, 4)
    rows = [{"id": "n1", "audio_filepath": f[0], "text": HI},
            {"id": "i1", "audio_filepath": f[1], "text": "मैंने कल 5 बजे 3 files upload कीं.", "mode": "itn"},
            {"id": "r1", "audio_filepath": f[2], "text": "maine kal 5 baje 3 files upload kin.", "mode": "romanized"},
            {"id": "x1", "audio_filepath": f[3], "text": "मैंने 5 बजे", "itn": "false", "romanized": "false", "mode": "itn"}]   # contradicts flags
    (root / "m.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    srcs = [{"id": "flexsrc", "format": "jsonl", "path": str(root / "m.jsonl"), "audio_root": str(root), "language": "hi",
             "license_id": "CC0-1.0", "target_derivation": "imported_verified"}]
    out, rej = run_src(tmp_path, srcs, flex_dir, "flex")
    modes = sorted(r["output_mode"] for r in out)
    assert modes == ["itn", "native", "romanized"]
    scripts = {r["output_mode"]: r["script"] for r in out}
    assert scripts == {"native": "Deva", "itn": "Deva", "romanized": "Latn"}
    for r in out:
        row = json.loads(r["row_json"])
        tgt = row["text"]["targets"][r["output_mode"]]
        assert tgt["derivation"] == "imported_verified"
        assert (r["output_mode"] != "native") or "5" not in tgt["text"]
    assert [x["reason_code"] for x in rej] == ["mode_tuple_invalid"]


def test_example_recipes_validate(monkeypatch, tmp_path):
    from indic_transcribe_contracts import hub
    monkeypatch.setattr(hub, "tokenizer_dir_for", lambda fam, **k: tmp_path)    # recipes say `tokenizer: <family>`: no network here
    # every short-clip recipe the repository ships (the repository ships all families, a generated repo ships its own)
    paths = sorted((REPO / "recipes").glob("short_clips_*.yaml"))
    assert paths
    for path in paths:
        r = load_recipe(path)
        assert r.processors[0].target == "itdb.processors.Ingest", path.name


def test_synthetic_corpus_generator_end_to_end(tmp_path, tok_dir):
    info = write_corpus(tmp_path / "fx", n=12, seed=3, model="core", backhalf=False)
    rec = load_recipe(info["recipe"])
    res = run_pipeline(rec, tmp_path / "run", log=quiet)
    assert res.status == "OK"
    assert len(pq.read_table(tmp_path / "run/final/canonical.parquet")) == 12
    # deterministic generator: same seed -> same bytes
    info2 = write_corpus(tmp_path / "fx2", n=12, seed=3, model="core")
    a = sorted((tmp_path / "fx/audio").glob("*.wav"))
    b = sorted((tmp_path / "fx2/audio").glob("*.wav"))
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]
