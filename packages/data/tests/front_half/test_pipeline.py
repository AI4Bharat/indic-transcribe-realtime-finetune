"""Corrupt-fixture suite (hard-fail), determinism (shuffle, workers) and kill/resume at 10/50/90% -> identical hashes."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import yaml

from indic_transcribe_data.config import load_recipe, parse_recipe
from indic_transcribe_data.runner import HardFailError, run_pipeline
from indic_transcribe_data.runner.runner import StageStale
from indic_transcribe_data.testing.synth import write_wav

from .conftest import HI, Corpus

quiet = lambda m: None


def rejects(run):
    return pq.read_table(run / "final/rejects.parquet").to_pylist()


def canon(run):
    return pq.read_table(run / "final/canonical.parquet").to_pylist()


def good(c: Corpus):
    c.add("hi", HI, rid="good1")
    c.add("hi", "यह किताब मेरे दोस्त ने मुझे दी थी.", rid="good2", dur=4.0)


# ------------------------------------------------------------------------ corrupt fixtures
def _bad_wav(kind):
    def f(p: Path):
        x = np.sin(2 * np.pi * 300 * np.arange(32000) / 16000) * 0.3
        if kind == "garbage":
            p.write_bytes(b"this is not audio " * 100)
        elif kind == "truncated":
            sf.write(str(p), x, 16000, subtype="PCM_16")
            b = p.read_bytes()
            p.write_bytes(b[: len(b) // 2])
        elif kind == "nan":
            y = x.astype(np.float32)
            y[50] = np.nan
            sf.write(str(p), y, 16000, subtype="FLOAT")
        elif kind == "inf":
            y = x.astype(np.float32)
            y[50] = np.inf
            sf.write(str(p), y, 16000, subtype="FLOAT")
        elif kind == "zero":
            sf.write(str(p), np.zeros(32000, dtype=np.int16), 16000)
        elif kind == "empty":
            sf.write(str(p), np.zeros(0, dtype=np.int16), 16000)
        elif kind == "short":
            sf.write(str(p), x[:1000], 16000)        # 62 ms < 0.30 s
        elif kind == "long":
            sf.write(str(p), np.tile(x, 26)[:16000 * 41], 16000)   # 41 s > 40 s
    return f


CASES = [
    ("missing_audio", lambda c: c.add("hi", HI, rid="bad", wav=lambda p: None) and None, "audio_missing"),
    ("decode_failure", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("garbage")), "audio_decode_failure"),
    ("truncated", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("truncated")), "audio_decode_failure"),
    ("nan", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("nan")), "audio_nonfinite"),
    ("inf", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("inf")), "audio_nonfinite"),
    ("zero_audio", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("zero")), "audio_zero"),
    ("zero_length", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("empty")), "audio_decode_failure"),
    ("too_short", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("short")), "duration_below_structural_min"),
    ("too_long", lambda c: c.add("hi", HI, rid="bad", wav=_bad_wav("long")), "duration_above_absolute_max"),
    ("duration_mismatch", lambda c: c.add("hi", HI, rid="bad", duration=9.0), "duration_mismatch"),
    ("invalid_mode", lambda c: c.add("hi", HI, rid="bad", mode="mixed_itn"), "invalid_mode"),
    ("invalid_mode_nonsense", lambda c: c.add("hi", HI, rid="bad", mode="shouting"), "invalid_mode"),
    ("tuple_true_true", lambda c: c.add("hi", HI, rid="bad", itn="true", romanized="true"), "mode_tuple_invalid"),
    ("core_itn_unsupported", lambda c: c.add("hi", HI, rid="bad", mode="itn"), "mode_unsupported_for_model"),
    ("residual_ascii_digit", lambda c: c.add("hi", "मैंने 5 किताबें पढ़ीं.", rid="bad"), "native_residual_digit"),
    ("residual_native_digit", lambda c: c.add("hi", "मैंने ५ किताबें पढ़ीं.", rid="bad"), "native_residual_digit"),
    ("banned_redacted", lambda c: c.add("hi", "मेरा नाम REDACTED है.", rid="bad"), "banned_token"),
    ("banned_noise", lambda c: c.add("hi", "मेरा नाम [noise] है.", rid="bad"), "banned_token"),
    ("banned_prompt_markup", lambda c: c.add("hi", "मेरा <|itn|> है.", rid="bad"), "banned_token"),
    ("control_char", lambda c: c.add("hi", "मेरा नाम\x00 है.", rid="bad"), "unexpected_control_chars"),
    ("replacement_char", lambda c: c.add("hi", "मेरा नाम � है.", rid="bad"), "banned_token"),
    ("empty_text", lambda c: c.add("hi", "   ", rid="bad"), "empty_target"),
    ("unmapped_unk", lambda c: c.add("hi", "तापमान ° है", rid="bad"), "tokenizer_unk"),
    ("lang_mismatch", lambda c: c.add("hi", HI, rid="bad", row_lang="mr"), "lang_mismatch"),
]


@pytest.mark.parametrize("name,add,code", CASES, ids=[c[0] for c in CASES])
def test_corrupt_item_hard_fails_and_quarantines(tmp_path, corpus, name, add, code):
    good(corpus)
    # a manifest row whose lang column disagrees must not change the source language
    if name in ("duration_mismatch",):
        corpus.add("hi", HI, rid="bad", duration=9.0)
    else:
        add(corpus)
    if name == "missing_audio":
        (corpus.root / "audio/bad.wav").unlink(missing_ok=True)
    rec = corpus.recipe(hard_fail_policy="abort")
    with pytest.raises(HardFailError) as e:                       # policy abort
        run_pipeline(rec, tmp_path / "abort", log=quiet)
    assert code in str(e.value)
    assert not (tmp_path / "abort/final").exists()                # nothing downstream was produced
    rec_q = corpus.recipe(hard_fail_policy="quarantine")           # opt-in: record and continue
    res = run_pipeline(rec_q, tmp_path / "q", log=quiet)
    assert res.status == "HAS_HARD_FAILS"
    rj = rejects(tmp_path / "q")
    assert [r["reason_code"] for r in rj if r["severity"] == "hard_fail"] == [code]
    assert all(r["source_record_id"] in ("bad", "good1", "good2") for r in rj)
    assert {r["example_id"] for r in map(dict, canon(tmp_path / "q"))} and len(canon(tmp_path / "q")) == 2
    assert json.loads((tmp_path / "q/final/FINAL.json").read_text())["status"] == "HAS_HARD_FAILS"


def test_duplicate_id_hard_fails(tmp_path, corpus):
    good(corpus)
    corpus.add("hi", HI, rid="dup")
    corpus.rows["hi"].append(dict(corpus.rows["hi"][-1]))         # same id twice in the manifest
    with pytest.raises(HardFailError) as e:
        run_pipeline(corpus.recipe(hard_fail_policy="abort"), tmp_path / "r", log=quiet)
    assert "duplicate_id" in str(e.value)
    res = run_pipeline(corpus.recipe(hard_fail_policy="quarantine"), tmp_path / "q", log=quiet)
    assert [r["reason_code"] for r in rejects(tmp_path / "q")] == ["duplicate_id"] and len(canon(tmp_path / "q")) == 2  # both copies dropped: order-independent


def test_tokenizer_mismatch_hard_fails(tmp_path, corpus, tok_dir):
    bad = tmp_path / "tok"
    shutil.copytree(tok_dir, bad)
    f = next(bad.glob("tokenizer_multilingual.model"))
    f.write_bytes(f.read_bytes() + b"\x00")
    good(corpus)
    corpus.tok = str(bad)
    with pytest.raises(HardFailError) as e:
        run_pipeline(corpus.recipe(), tmp_path / "r", log=quiet)
    assert "tokenizer_mismatch" in str(e.value)


def test_clean_corpus_passes_and_rows_validate(tmp_path, corpus):
    good(corpus)
    corpus.add("en", "The weather is very nice today.", rid="en1")
    res = run_pipeline(corpus.recipe(), tmp_path / "r", log=quiet)
    assert res.status == "OK"
    from indic_transcribe_contracts import validate
    for r in canon(tmp_path / "r"):
        row = json.loads(r["row_json"])
        assert validate("canonical_manifest_row", row) == []
        assert row["audio"]["uri"].startswith("audio/") and ".." not in row["audio"]["uri"]
        assert (tmp_path / "r" / row["audio"]["uri"]).exists()
        assert row["source"]["source_record_id"].startswith("srec-")        # pseudonymised
    # no original path or basename leaks into any public final file
    blob = b"".join(p.read_bytes() for p in (tmp_path / "r/final").glob("*.parquet")) + (tmp_path / "r/final/FINAL.json").read_bytes()
    assert str(corpus.root).encode() not in blob and b"good1.wav" not in blob and b"audio/good1" not in blob


def test_same_basename_and_path_traversal_cannot_collide_or_escape(tmp_path, corpus):
    for d, seed in (("a", 1), ("b", 2)):
        (corpus.root / d).mkdir(exist_ok=True)
        write_wav(corpus.root / d / "x.wav", np.random.default_rng(seed).normal(0, 0.1, 48000), 16000)
    corpus.rows.setdefault("hi", []).append({"id": "r1", "audio_filepath": "a/x.wav", "text": HI, "lang": "hi"})
    corpus.rows["hi"].append({"id": "r2", "audio_filepath": "b/x.wav", "text": "यह किताब मेरे दोस्त ने मुझे दी थी.", "lang": "hi"})
    outside = tmp_path / "secret.wav"
    write_wav(outside, np.ones(48000) * 0.1, 16000)
    corpus.rows["hi"].append({"id": "r3", "audio_filepath": "../../secret.wav", "text": HI, "lang": "hi"})
    corpus.rows["hi"].append({"id": "r4", "audio_filepath": str(outside), "text": HI, "lang": "hi"})
    run = run_pipeline(corpus.recipe(hard_fail_policy="quarantine"), tmp_path / "r", log=quiet)
    c = canon(tmp_path / "r")
    assert len(c) == 2 and len({r["audio_uri"] for r in c}) == 2 and len({r["segment_id"] for r in c}) == 2
    rj = {r["source_record_id"]: r["detail"] for r in rejects(tmp_path / "r")}
    assert rj == {"r3": "path_escapes_audio_root", "r4": "path_escapes_audio_root"}


# ------------------------------------------------------------------------ determinism
def fingerprint(run: Path) -> dict:
    out = {"final": json.loads((run / "final/FINAL.json").read_text())}
    out["audio"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((run / "audio").rglob("*.flac"))}
    out["stages"] = {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(run.glob("stages/*/part-*.parquet"))}
    return out


def build_corpus(c: Corpus, n=20):
    langs = [("hi", HI), ("en", "The weather is very nice today."), ("ta", "நான் இன்று காலை சந்தைக்குச் சென்றேன்."),
             ("ur", "آج موسم بہت اچھا ہے."), ("bn", "আমি আজ সকালে বাজারে গিয়েছিলাম.")]
    for i in range(n):
        lang, text = langs[i % len(langs)]
        c.add(lang, text, rid=f"u{i:03d}", dur=2.5 + (i % 4), sr=(16000, 22050, 8000, 44100)[i % 4])


def test_shuffled_order_and_worker_count_give_identical_hashes(tmp_path, corpus):
    build_corpus(corpus)
    corpus.write_manifests(None)
    ref = fingerprint_run(corpus, tmp_path / "ref", None, 1)
    assert fingerprint_run(corpus, tmp_path / "shuf1", 11, 1) == ref
    assert fingerprint_run(corpus, tmp_path / "shuf2", 12, 3) == ref
    assert fingerprint_run(corpus, tmp_path / "par", None, 4) == ref


def fingerprint_run(c, run, order_seed, workers):
    rec = c.recipe(order_seed=order_seed)
    run_pipeline(rec, run, workers=workers, log=quiet)
    return fingerprint(run)


KILL_STAGES = ["ingest", "audio_canonicalize", "text_normalize", "qa_score"]


@pytest.fixture(scope="module")
def kill_corpus(tmp_path_factory, tok_dir):
    c = Corpus(tmp_path_factory.mktemp("kc") / "corpus", tok_dir)
    build_corpus(c, 20)
    rf = c.recipe_file(chunk_size=2)
    return c, rf


@pytest.fixture(scope="module")
def reference(kill_corpus, tmp_path_factory):
    c, rf = kill_corpus
    run = tmp_path_factory.mktemp("ref") / "run"
    r = subprocess.run([sys.executable, "-m", "indic_transcribe_data.cli", "run", str(rf), "--run-dir", str(run)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return fingerprint(run)


@pytest.mark.parametrize("pct", [10, 50, 90])
@pytest.mark.parametrize("stage", KILL_STAGES)
def test_kill_and_resume_gives_identical_hashes(kill_corpus, reference, tmp_path, stage, pct):
    c, rf = kill_corpus
    run = tmp_path / "run"
    n_chunks = 10                                           # 20 items / chunk_size 2
    k = max(1, round(n_chunks * pct / 100))
    cmd = [sys.executable, "-m", "indic_transcribe_data.cli", "run", str(rf), "--run-dir", str(run), "--workers", "2"]
    env = {**os.environ, "ITDB_TEST_KILL_AFTER_CHUNKS": f"{stage}:{k}"}
    killed = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert killed.returncode == 137, killed.stderr
    work = list(run.glob(f"stages/*_{stage}/.work/*/chunk-*.json"))
    assert len(work) >= k and len(work) < n_chunks + 1       # partial progress was checkpointed
    assert not list(run.glob(f"stages/*_{stage}/_SUCCESS.json"))   # and the stage was NOT committed
    ok = subprocess.run(cmd, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert "to run" in ok.stderr
    assert fingerprint(run) == reference


def test_resume_reuses_committed_stages_and_from_to_ranges(tmp_path, corpus):
    build_corpus(corpus, 8)
    rec = corpus.recipe()
    r1 = run_pipeline(rec, tmp_path / "r", to_stage="audio_canonicalize", log=quiet)
    assert [s.id for s in r1.stages] == ["ingest", "audio_canonicalize"] and not (tmp_path / "r/final").exists()
    r2 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert [s.reused for s in r2.stages] == [True, True, False, False, False]
    r3 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert all(s.reused for s in r3.stages)
    r4 = run_pipeline(rec, tmp_path / "r", from_stage="qa_score", to_stage="qa_score", log=quiet)
    assert [s.id for s in r4.stages] == ["ingest", "audio_canonicalize", "text_normalize", "qa_score"] and all(s.reused for s in r4.stages)
    # a stale upstream cannot be skipped over
    shutil.rmtree(tmp_path / "fresh", ignore_errors=True)
    with pytest.raises(StageStale):
        run_pipeline(rec, tmp_path / "fresh", from_stage="qa_score", log=quiet)
    # editing a source audio file invalidates the ingest cache by default (audio digest is in the key)
    p = corpus.root / "audio/u000.wav"
    write_wav(p, np.random.default_rng(99).normal(0, 0.1, 48000), 16000)
    r5 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert not r5.stages[0].reused


def test_source_mutation_after_ingest_is_detected(tmp_path, corpus):
    build_corpus(corpus, 6)
    rec = corpus.recipe(hard_fail_policy="quarantine")
    run_pipeline(rec, tmp_path / "r", to_stage="ingest", log=quiet)
    write_wav(corpus.root / "audio/u001.wav", np.random.default_rng(5).normal(0, 0.1, 48000), 16000)
    r2 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert not r2.stages[0].reused           # the audio digest is part of the ingest key: the stale ingest cache is never reused
    assert not any("source_changed_since_ingest" in r["detail"] for r in rejects(tmp_path / "r"))
    assert len(canon(tmp_path / "r")) == 6


TEXT_ROW_CASES = [c for c in CASES if c[2] in ("native_residual_digit", "banned_token", "tokenizer_unk", "unexpected_control_chars")]


@pytest.mark.parametrize("name,add,code", TEXT_ROW_CASES, ids=[c[0] for c in TEXT_ROW_CASES])
def test_default_policy_quarantines_text_rows_instead_of_aborting(tmp_path, corpus, name, add, code):
    good(corpus)
    add(corpus)
    res = run_pipeline(corpus.recipe(), tmp_path / "r", log=quiet)      # default hard_fail_policy: quarantine_rows
    assert res.status == "OK" and not rejects(tmp_path / "r")
    assert len(canon(tmp_path / "r")) == 2
    q = pq.read_table(tmp_path / "r/final/quarantine.parquet").to_pylist()
    assert len(q) == 1 and code in q[0]["reason_codes"] and q[0]["decision"] == "fail"
    side = [r for r in pq.read_table(tmp_path / "r/final/qa_sidecar.parquet").to_pylist() if r["decision"] == "fail"]
    assert code in side[0]["sidecar_json"]


def test_budget_profiles_default_loose_strict_tight(corpus):
    good(corpus)
    from indic_transcribe_data.config.recipe import DEFAULT_WARNING_BUDGETS, STRICT_WARNING_BUDGETS
    d = corpus.recipe().qa
    assert d.budgets.profile == "default" and d.effective_warning_budgets() == DEFAULT_WARNING_BUDGETS and d.gate_budgets() == {}
    doc = corpus.recipe_doc()
    doc["qa"] = {"budgets": {"profile": "strict"}, "warning_budgets": {"text_rate": 0.5}}
    s = parse_recipe(yaml.safe_dump(doc, allow_unicode=True)).qa
    assert s.effective_warning_budgets() == {**STRICT_WARNING_BUDGETS, "text_rate": 0.5} and s.gate_budgets()["hard_clipping_warn"] == 0.01


def test_tokenizer_path_relative_to_recipe_and_validate_runs_lock_check(tmp_path, corpus):
    good(corpus)
    from indic_transcribe_data import cli
    doc = corpus.recipe_doc()
    rel = os.path.relpath(corpus.tok, tmp_path / "cfg")
    doc["models"]["tokenizer"]["path"] = rel
    (tmp_path / "cfg").mkdir()
    f = tmp_path / "cfg/recipe.yaml"
    f.write_text(yaml.safe_dump(doc, allow_unicode=True))
    assert load_recipe(f).models.tokenizer.path == str(Path(corpus.tok).resolve())      # relative to the recipe file, not the cwd
    assert cli.main(["validate-recipe", str(f)]) == 0
    bad = tmp_path / "badtok"
    bad.mkdir()
    for p in Path(corpus.tok).iterdir():
        if p.is_file():
            shutil.copy(p, bad / p.name)
    with open(bad / "tokenizer_multilingual.model", "ab") as fh:
        fh.write(b"x")
    doc["models"]["tokenizer"]["path"] = str(bad)
    f2 = tmp_path / "cfg/bad.yaml"
    f2.write_text(yaml.safe_dump(doc, allow_unicode=True))
    assert cli.main(["validate-recipe", str(f2)]) == 1
