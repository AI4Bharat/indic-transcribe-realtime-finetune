"""Release-blocker fixes in the front half: cache keys, build revision, dither seed, joiners, QA decision enablement, budgets."""
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from indic_transcribe_contracts.reason_codes import REASON_CODES
from indic_transcribe_data.config import RecipeError, parse_recipe
from indic_transcribe_data.audio import canonicalize, decode_file
from indic_transcribe_data.qa.checks import Collector, PROPOSED_CODES
from indic_transcribe_data.runner import revision, run_pipeline
from indic_transcribe_data.testing.synth import write_wav
from indic_transcribe_data.text.checks import check_target

from .conftest import HI

quiet = lambda m: None


def _rows(run, name="canonical"):
    return pq.read_table(run / f"final/{name}.parquet").to_pylist()


def _recipe(corpus, mutate=None, **run_over):
    doc = corpus.recipe_doc(**run_over)
    if mutate:
        mutate(doc)
    return parse_recipe(yaml.safe_dump(doc, allow_unicode=True))


# ---------------------------------------------------------------- 1. ingest cache key
def test_ingest_key_changes_with_audio_content_same_manifest(tmp_path, corpus):
    corpus.add("hi", HI, rid="a")
    rec = _recipe(corpus)
    r1 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert all(not s.reused for s in r1.stages)
    assert all(s.reused for s in run_pipeline(rec, tmp_path / "r", log=quiet).stages)
    write_wav(corpus.root / "audio/a.wav", np.random.default_rng(1).normal(0, 0.1, 48000), 16000)   # same manifest
    r3 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert not any(s.reused for s in r3.stages)


def test_ingest_key_changes_with_every_source_setting(tmp_path, corpus):
    corpus.add("hi", HI, rid="a")
    base = run_pipeline(_recipe(corpus), tmp_path / "r", log=quiet).stages[0].key
    for field, val in (("license_id", "CC-BY-4.0"), ("redistribution_allowed", False), ("code_switch_allowlist", True),
                       ("target_derivation", "imported_verified"), ("mode", "native")):
        def mut(doc, f=field, v=val):
            doc["sources"][0][f] = v
        key = run_pipeline(_recipe(corpus, mut), tmp_path / f"r_{field}", log=quiet).stages[0].key
        if field == "mode":
            assert key == base            # same value as the default: no spurious invalidation
        else:
            assert key != base, field


def test_verify_sources_default_full_hash_and_optout_still_sees_changes(tmp_path, corpus):
    corpus.add("hi", HI, rid="a")
    assert parse_recipe(yaml.safe_dump(corpus.recipe_doc(), allow_unicode=True)).run.verify_sources is True
    rec = _recipe(corpus, verify_sources=False)
    run_pipeline(rec, tmp_path / "r", log=quiet)
    write_wav(corpus.root / "audio/a.wav", np.random.default_rng(1).normal(0, 0.1, 40000), 16000)
    assert not run_pipeline(rec, tmp_path / "r", log=quiet).stages[0].reused
    items, _ = __import__("indic_transcribe_data.ingest.processor", fromlist=["Ingest"]).Ingest(
        "ingest", {}, rec, tmp_path / "r").source_items()
    assert items[0]["src_audio_digest"].startswith("sampled:")


# ---------------------------------------------------------------- 2. stage keys: code + contracts + deps
def test_code_revision_is_derived_from_build_and_label_never_replaces_it(corpus):
    corpus.add("hi", HI, rid="a")
    rec = _recipe(corpus)
    r0 = revision.code_revision(rec)
    assert "src." in r0 and r0 != "indic-transcribe-data/0.1.0"
    rec2 = _recipe(corpus, code_revision="my-label")
    r1 = revision.code_revision(rec2)
    assert r1.startswith("my-label|") and r1.endswith(r0)


def test_contracts_lock_hash_and_deps_in_stage_keys(tmp_path, corpus, monkeypatch):
    corpus.add("hi", HI, rid="a")
    fp = revision.dependency_fingerprints()
    assert fp["indic-transcribe-contracts"] and len(fp["contracts_lock_sha256"]) == 64 and "scipy" in fp and "regex" in fp
    rec = _recipe(corpus)
    run_pipeline(rec, tmp_path / "r", log=quiet)
    monkeypatch.setattr(revision, "contracts_lock_sha256", lambda: "f" * 64)   # a different contracts release
    r2 = run_pipeline(rec, tmp_path / "r", log=quiet)
    assert not any(s.reused for s in r2.stages)
    assert _final(tmp_path / "r")["contracts_lock_sha256"] == "f" * 64


def _final(run):
    import json
    return json.loads((run / "final/FINAL.json").read_text())


# ---------------------------------------------------------------- 3. dither seed from audio content
def test_dither_seed_depends_on_audio_not_on_ids(tmp_path, corpus):
    x = np.random.default_rng(4).normal(0, 0.1, 22050 * 3).astype(np.float32)   # 22.05 kHz: resample + dither path
    write_wav(corpus.root / "audio/p.wav", x, 22050)
    write_wav(corpus.root / "audio/q.wav", x, 22050)
    corpus.rows["hi"] = [{"id": "p", "audio_filepath": "audio/p.wav", "text": HI, "lang": "hi"},
                         {"id": "q", "audio_filepath": "audio/q.wav", "text": HI, "lang": "hi"}]
    run_pipeline(_recipe(corpus), tmp_path / "r", log=quiet)
    a, b = _rows(tmp_path / "r")
    assert a["example_id"] != b["example_id"]
    assert a["canonical_pcm_sha256"] == b["canonical_pcm_sha256"]       # same audio, different records: identical PCM
    assert a["predither_pcm_sha256"] and a["predither_pcm_sha256"] == b["predither_pcm_sha256"]
    assert a["predither_pcm_sha256"] != a["canonical_pcm_sha256"]       # dithered path: the pre-dither hash is a distinct column


def test_canonicalize_seed_is_global_and_predither_hash_is_stable(tmp_path):
    import soundfile as sf
    x = np.random.default_rng(1).normal(0, 0.1, 22050 * 2).astype(np.float32)
    p = tmp_path / "a.wav"
    sf.write(str(p), x, 22050, subtype="FLOAT")
    kw = dict(channel_policy="select_or_safe_downmix", channel_index=None, mean_min_corr=0.98, antiphase_corr=-0.8,
              min_sr=8000, max_sr=192000)
    a, b, c = (canonicalize(decode_file(p), seed=s, **kw) for s in (1, 1, 2))
    assert a.sha256 == b.sha256 and a.predither_sha256 == c.predither_sha256 and a.sha256 != c.sha256


# ---------------------------------------------------------------- 4. joiners
def test_joiners_preserved_and_row_quarantined_with_original_text(tmp_path, corpus):
    zwj, zwnj = "क्‍ष जाना है", "आज ‌ मौसम अच्छा है."
    corpus.add("hi", HI, rid="ok")
    corpus.add("hi", zwj, rid="zwj")
    corpus.add("hi", zwnj, rid="zwnj")
    run_pipeline(_recipe(corpus), tmp_path / "r", log=quiet)
    assert len(_rows(tmp_path / "r")) == 1 and not _rows(tmp_path / "r", "rejects")
    q = {r["text"]: r for r in _rows(tmp_path / "r", "quarantine")}
    assert set(q) == {zwj, zwnj}                                  # original text, joiner intact, nothing packed
    for r in q.values():
        assert r["decision"] == "quarantine" and r["reason_codes"]
        assert "text_join_control_removed" not in r["reason_codes"]
    tr = {r["example_id"]: r for r in _rows(tmp_path / "r", "edit_traces")}
    assert tr and all("zwj" not in r["ops_json"] for r in tr.values())
    side = [r for r in _rows(tmp_path / "r", "qa_sidecar") if r["decision"] == "quarantine"]
    assert all("join_control_unrepresentable_by_tokenizer" in r["sidecar_json"] for r in side)


# ---------------------------------------------------------------- 5. QA decisions are explicit opt-ins
def test_uncalibrated_flags_are_advisory_unless_enabled():
    flag = "speech_ratio_very_low"
    assert PROPOSED_CODES[flag][0] in REASON_CODES                      # the code exists in contracts >= 1.0.2 ...
    c = Collector()
    c.flag("speech.vad_ratio", "T1", flag, 0.1, 0.15, "x")
    assert c.codes == {} and c.advisory == [flag] and c.checks[0]["status"] == "pass"   # ... and still does not decide
    c2 = Collector(frozenset({flag}))
    c2.flag("speech.vad_ratio", "T1", flag, 0.1, 0.15, "x")
    assert PROPOSED_CODES[flag][0] in c2.codes and c2.checks[0]["status"] == "fail"


def test_decisions_enabled_is_validated_and_hashed(corpus):
    corpus.add("hi", HI, rid="a")
    with pytest.raises(RecipeError):
        _recipe(corpus, lambda d: d.setdefault("qa", {}).__setitem__("decisions", {"enabled": ["nope"]}))
    r0 = _recipe(corpus)
    r1 = _recipe(corpus, lambda d: d.setdefault("qa", {}).__setitem__("decisions", {"version": "1", "enabled": ["snr_low"]}))
    assert r0.qa.decisions.enabled == [] and r1.qa.decisions.enabled == ["snr_low"]
    assert r0.recipe_hash() != r1.recipe_hash()


def test_default_pipeline_never_quarantines_on_vad_flags(tmp_path, corpus):
    corpus.add("hi", HI, rid="q", wav=lambda p: write_wav(p, np.random.default_rng(2).normal(0, 0.002, 16000 * 3), 16000))
    run_pipeline(_recipe(corpus), tmp_path / "r", log=quiet)
    assert not _rows(tmp_path / "r", "quarantine")
    row = _rows(tmp_path / "r")[0]
    assert not {c for c in row["reason_codes"] if c.startswith(("speech_ratio", "boundary_silence", "snr_", "audio_level"))}


# ---------------------------------------------------------------- 6. budgets in FINAL.json
def test_final_records_budget_exceedance(tmp_path, corpus):
    corpus.add("hi", HI, rid="a", wav=lambda p: write_wav(p, np.random.default_rng(2).normal(0, 0.002, 16000 * 3), 16000))
    run_pipeline(_recipe(corpus), tmp_path / "r", log=quiet)
    f = _final(tmp_path / "r")
    assert f["budget_exceeded"] is True and f["budget_exceedances"]
    e = f["budget_exceedances"][0]
    assert set(e) == {"stratum", "check", "rows", "flagged", "fraction", "budget"} and e["fraction"] > e["budget"]
    assert f["status"] == "OK"                                           # status is about hard fails; the gate reads budget_exceeded
    run2 = tmp_path / "r2"
    run_pipeline(_recipe(corpus, lambda d: d.setdefault("qa", {}).__setitem__("warning_budgets", {
        k: 1.0 for k in ("audio_quality_any", "clipping", "low_snr", "low_speech_ratio", "boundary_silence", "text_rate", "script_purity")})),
        run2, log=quiet)
    f2 = _final(run2)
    assert f2["budget_exceeded"] is False and f2["budget_exceedances"] == []


# ---------------------------------------------------------------- 7. code-switch allowlist vs script purity
def test_code_switch_allowlist_counts_latin_as_expected():
    t = "आज मीटिंग में project status और deadline पर बात होगी"
    plain, _ = check_target(t, "hi", "native")
    allowed, info = check_target(t, "hi", "native", code_switch_allowed=True)
    assert "script_purity_quarantine" in plain
    assert "script_purity_quarantine" not in allowed and "unexpected_script_run" not in allowed and info["script_purity"] >= 0.99
