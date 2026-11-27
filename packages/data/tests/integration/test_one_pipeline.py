"""`itdb run` as ONE pipeline: front half -> (long-form expand) -> (flex validation) -> back half, from a single recipe."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail
import soundfile as sf
import yaml

from indic_transcribe_contracts import validate
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.cli import main
from indic_transcribe_data.testing.synth import default_recipe_doc, synth_speechlike

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "longform"))


@pytest.fixture(scope="module")
def tok():
    d = find_assets_dir("core")
    if d is None:
        skip_or_fail("released tokenizer files not found (set INDIC_TRANSCRIBE_TOKENIZER_DIR)")
    return d


@pytest.fixture(scope="module")
def flex_tok():
    d = find_assets_dir("flex")
    if d is None:
        skip_or_fail("released flex tokenizer files not found")
    return d


def test_make_fixture_then_run_end_to_end(tmp_path, tok):
    fx, run = tmp_path / "fx", tmp_path / "run"
    assert main(["make-fixture", str(fx), "--n", "40", "--model", "core"]) == 0
    # no NeMo interpreter here: NeMo-tar output cannot be read back, so the honest status is UNVERIFIED (exit 2), never PASS
    assert main(["run", str(fx / "recipe.yaml"), "--run-dir", str(run), "--workers", "2"]) == 2
    b = run / "backhalf"
    att = json.loads((b / "gate_attestation.json").read_text())
    assert att["status"] == "UNVERIFIED" and validate("gate_attestation", att) == []
    assert att["pack_index_sha256"] and att["artifact_closure_sha256"]
    assert (b / "report" / "index.html").stat().st_size > 2000
    assert (b / "packed" / "pack_index.json").exists() and (b / "input_cfg.nemo_tar.yaml").exists()
    # second run: every stage (including the back half) is reused
    assert main(["run", str(fx / "recipe.yaml"), "--run-dir", str(run)]) == 2
    # standalone entry point still works on the same final/ (model comes from FINAL.json); a wrong --model is refused
    assert main(["backhalf", str(run), str(tmp_path / "standalone"), "--tokenizer-dir", str(find_assets_dir("core"))]) == 2
    assert main(["backhalf", str(run), str(tmp_path / "standalone2"), "--model", "flex"]) == 3


def test_nemo_tar_manifests_use_integer_shard_ids_and_brace_pattern(tmp_path, tok):
    fx, run = tmp_path / "fx", tmp_path / "run"
    main(["make-fixture", str(fx), "--n", "24", "--model", "core"])
    main(["run", str(fx / "recipe.yaml"), "--run-dir", str(run)])
    packed = run / "backhalf" / "packed" / "nemo_tar"
    manifests = sorted(packed.rglob("sharded_manifests/manifest_*.json"))
    assert manifests
    for m in manifests:
        k = int(m.stem.split("_")[-1])
        rows = [json.loads(x) for x in m.read_text(encoding="utf-8").splitlines()]
        assert rows and all(r["shard_id"] == k and isinstance(r["shard_id"], int) for r in rows)
        assert (m.parent.parent / f"audio_{k}.tar").exists()
    cfg = yaml.safe_load((run / "backhalf" / "input_cfg.nemo_tar.yaml").read_text())
    e = cfg[0]                    # a bare list: NeMo iterates the file as the list of dataset groups
    assert e["type"] == "nemo_tarred" and "_OP_0.." in e["manifest_filepath"] and e["tarred_audio_filepaths"].endswith("_CL_.tar")
    idx = json.loads((run / "backhalf" / "packed" / "pack_index.json").read_text())
    fam = next(iter(idx["families"].values()))
    sh = json.loads((run / "backhalf" / "packed" / fam["nemo_tar"]["dir"] / "shards.json").read_text())["shards"][0]
    assert sh["shard_id"].startswith("shard-") and sh["nemo_shard_id"] == 0   # our own index keeps the string id


def _flex_corpus(root: Path, itn_text: str):
    rng = np.random.default_rng(5)
    (root / "audio").mkdir(parents=True)
    rows = {"native": [], "itn": [], "romanized": []}
    clips = [("आज मौसम बहुत अच्छा है.", "आज मौसम बहुत अच्छा है.", "aaj mausam bahut accha hai."),
             ("मैंने पांच फाइल भेजीं.", itn_text, "maine 5 file bheji.")]
    for i, (nat, itn, rom) in enumerate(clips):
        fn = f"audio/c{i}.wav"
        sf.write(str(root / fn), synth_speechlike(4.0, rng), 16000)
        for mode, txt in (("native", nat), ("itn", itn), ("romanized", rom)):
            rows[mode].append({"id": f"u{i}", "audio_filepath": fn, "text": txt, "lang": "hi"})
    srcs = []
    for mode, rr in rows.items():
        mp = root / f"hi_{mode}.jsonl"
        mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rr) + "\n", encoding="utf-8")
        srcs.append({"id": f"hi_{mode}", "format": "jsonl", "path": str(mp), "audio_root": str(root), "language": "hi",
                     "mode": mode, "license_id": "CC0-1.0", "redistribution_allowed": True,
                     **({"target_derivation": "imported_verified"} if mode != "native" else {})})
    return srcs


def test_flex_validation_stage_pairs_sibling_targets(tmp_path, flex_tok):
    srcs = _flex_corpus(tmp_path, "बिल्कुल अलग वाक्य यहाँ पर 7 है.")
    doc = default_recipe_doc("flex-int", srcs, str(flex_tok), model="flex", hard_fail_policy="quarantine")
    doc["processors"].insert(-1, {"id": "flex_validate", "_target_": "itdb.processors.FlexValidate"})
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    assert main(["run", str(tmp_path / "r.yaml"), "--run-dir", str(tmp_path / "run")]) in (0,)
    rows = pq.read_table(tmp_path / "run/final/canonical.parquet").to_pylist()
    by = {(r["text"], r["output_mode"]): r for r in rows}
    clean = [r for r in rows if r["text"].startswith("आज")]
    assert clean and all(not any(c.startswith("flex_") for c in r["reason_codes"]) for r in clean)
    bad = [r for r in rows if "अलग" in r["text"]][0]
    assert bad["decision"] == "review" and any(c.startswith("flex_") for c in bad["reason_codes"])
    assert {r["output_mode"] for r in rows} == {"native", "itn", "romanized"}
    assert by


def test_longform_expand_stage_yields_review_only_segments(tmp_path, tok):
    from indic_transcribe_data.longform import AlignerInfo, CTCSegmentationAligner
    from indic_transcribe_data.longform import synthetic as syn
    from indic_transcribe_data.longform.stage import REGISTRY, register_aligner
    sents = ["आज मौसम बहुत अच्छा है।", "मैं कल सुबह बाजार जाऊंगा और सब्जी लाऊंगा।", "यह किताब बहुत दिलचस्प है और सबको पसंद आएगी।",
             "हमारे गांव में एक बड़ा तालाब है जहां बच्चे खेलते हैं।", "सरकार ने नई योजना की घोषणा की है जिससे किसानों को लाभ होगा।",
             "वह रोज शाम को अपने दोस्तों के साथ टहलने जाता है।"] * 6
    text = " ".join(sents)
    vocab = syn.make_vocab(text)
    rng = np.random.default_rng(1)
    em = syn.speech(text, vocab, rng)
    audio = syn.audio_for(em)
    audio = audio + np.random.default_rng(2).normal(0, 0.01, audio.shape).astype(np.float32)   # not digital silence
    (tmp_path / "audio").mkdir()
    sf.write(str(tmp_path / "audio/long.wav"), audio, 16000)
    (tmp_path / "m.jsonl").write_text(json.dumps({"id": "ep1", "audio_filepath": "audio/long.wav", "text": text}, ensure_ascii=False) + "\n")
    info = AlignerInfo("itest-ctc", "ctc_segmentation", "sha256:" + "0" * 64, "Apache-2.0", "uncalibrated-v0", frozenset({"hi"}))
    if "itest-ctc" not in REGISTRY.ids():
        register_aligner(CTCSegmentationAligner(info, syn.emission_fn_from(em), vocab=vocab))
    doc = default_recipe_doc("lf-int", [{"id": "ep", "input_type": "long_form", "format": "jsonl", "path": str(tmp_path / "m.jsonl"),
                                         "audio_root": str(tmp_path), "language": "hi", "license_id": "CC0-1.0"}], str(tok),
                             hard_fail_policy="quarantine")
    doc["processors"].insert(2, {"id": "longform", "_target_": "itdb.processors.LongformExpand", "aligner_id": "itest-ctc"})
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    assert main(["run", str(tmp_path / "r.yaml"), "--run-dir", str(tmp_path / "run")]) == 0
    c = pq.read_table(tmp_path / "run/final/canonical.parquet").to_pylist()
    q = pq.read_table(tmp_path / "run/final/quarantine.parquet").to_pylist()
    rows = c + q
    assert len(rows) >= 3 and len({r["segment_id"] for r in rows}) == len(rows)
    assert {r["decision"] for r in rows} <= {"review", "quarantine"}           # v1: never auto-accepted
    assert all(r["recording_id"] == rows[0]["recording_id"] for r in rows)
    assert sum(r["num_samples"] for r in rows) <= len(audio) + 1
    for r in rows:
        assert json.loads(r["row_json"])["quality"].get("alignment_confidence") is not None


def test_unregistered_aligner_is_a_hard_failure(tmp_path, tok):
    (tmp_path / "audio").mkdir()
    sf.write(str(tmp_path / "audio/l.wav"), synth_speechlike(12.0, np.random.default_rng(0)), 16000)
    (tmp_path / "m.jsonl").write_text(json.dumps({"id": "e", "audio_filepath": "audio/l.wav", "text": "आज मौसम बहुत अच्छा है."}, ensure_ascii=False) + "\n")
    doc = default_recipe_doc("lf-bad", [{"id": "ep", "input_type": "long_form", "format": "jsonl", "path": str(tmp_path / "m.jsonl"),
                                         "audio_root": str(tmp_path), "language": "hi", "license_id": "CC0-1.0"}], str(tok))
    doc["processors"].insert(2, {"id": "longform", "_target_": "itdb.processors.LongformExpand", "aligner_id": "nope"})
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    assert main(["run", str(tmp_path / "r.yaml"), "--run-dir", str(tmp_path / "run")]) == 3
