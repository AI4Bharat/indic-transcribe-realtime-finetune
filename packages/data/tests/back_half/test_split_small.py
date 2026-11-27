"""Small-data splits (audit M8): a required split is never silently empty, and changed split ratios are never silently ignored."""
import json
import random
from collections import Counter

import numpy as np
import pytest

import synth
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.attest import evaluate_invariants, verify_attestation
from indic_transcribe_data.attest import pipeline
from indic_transcribe_data.attest.final import BackHalfRefused
from indic_transcribe_data.attest.pipeline import run_backhalf
from indic_transcribe_data.doctor.cli import main
from indic_transcribe_data.pack.common import read_canonical_parquet, write_canonical_parquet
from indic_transcribe_data.split import SplitConfig, SplitRegistry, assign_splits, check_leakage
from indic_transcribe_data.split.assign import SplitConfigChanged

from test_split import groups_ok, mk


def small_run(root, speakers, *, n=10, lang="hi", seconds=2.5):
    """A front-half run directory with ``n`` clips; clip i is spoken by ``speakers[i % len(speakers)]``."""
    run = root / "run"
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        pcm = synth.make_audio(500 + i, seconds + 0.1 * i)
        rec = f"rec-{i:03d}"
        uri = synth.write_rec(run, rec, pcm)
        rows.append(synth.make_row(lang, "native", f"seg-{i:03d}", rec, uri, pcm, 0, len(pcm), synth.sentence(lang, rng),
                                   "src-a", speakers[i % len(speakers)], f"doc-{i:03d}"))
    final = run / "final"
    final.mkdir(parents=True)
    write_canonical_parquet(final / "canonical.parquet", rows)
    write_canonical_parquet(final / "quarantine.parquet", [])
    synth.write_sidecars(final / "qa_sidecar.parquet", rows)
    synth.write_final(final)
    return run, rows


def pcm(seed):
    """Distinct audio per row (rows that share PCM are exact duplicates and must not be split apart)."""
    return np.random.default_rng(seed).integers(-3000, 3000, 16000).astype("<i2")


def eligible_per_split(rows):
    return Counter(r["grouping"]["split"] for r in rows if r["quality"]["decision"] in ("pass", "warn"))


# ------------------------------------------------------------------ a required split is never silently empty
def test_one_speaker_is_refused_with_a_message_that_says_what_to_do(tmp_path):
    run, _ = small_run(tmp_path, ["only-speaker"])
    out = tmp_path / "out"
    with pytest.raises(BackHalfRefused) as e:
        run_backhalf(run, out, formats=("flat",))
    msg = str(e.value)
    assert "dev split is empty" in msg and "speaker_id 'src-a/only-speaker'" in msg and "remove it from the manifest" in msg
    assert not (out / "gate_attestation.json").exists() and not (out / "packed").exists()
    assert (out / "report" / "index.html").stat().st_size > 2000
    assert json.loads((out / "refused.json").read_text())["empty_required_splits"] == ["dev"]
    assert json.loads((out / "split_report.json").read_text())["languages_without_dev"] == ["hi"]


def test_cli_exit_code_and_stderr_for_one_speaker(tmp_path, capsys):
    run, _ = small_run(tmp_path, ["only-speaker"])
    assert main(["backhalf", str(run), str(tmp_path / "out")]) == 3
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: the dev split is empty") and "Traceback" not in err


def test_a_refused_run_removes_the_attestation_of_an_earlier_run(tmp_path):
    run, _ = small_run(tmp_path / "a", [f"s{i}" for i in range(5)])
    out = tmp_path / "out"
    run_backhalf(run, out, formats=("flat",))
    assert (out / "gate_attestation.json").exists()
    run1, _ = small_run(tmp_path / "b", ["only-speaker"])
    with pytest.raises(BackHalfRefused):
        run_backhalf(run1, out, formats=("flat",))
    assert not (out / "gate_attestation.json").exists()


@pytest.mark.parametrize("n_speakers", [2, 3, 5])
def test_few_speakers_get_train_and_dev_without_leakage(tmp_path, n_speakers):
    run, rows = small_run(tmp_path, [f"s{i}" for i in range(n_speakers)])
    out = tmp_path / "out"
    s = run_backhalf(run, out, formats=("flat",))          # default ratios 0.96/0.02/0.02
    assert s["rows_per_split"]["train"] > 0 and s["rows_per_split"]["dev"] > 0 and s["leakage_hard"] == 0
    kept = read_canonical_parquet(out / "canonical.parquet")
    assert groups_ok(kept) and not check_leakage(kept).hard
    att = json.loads((out / "gate_attestation.json").read_text())
    assert set(att["split_manifest_hashes"]) >= {"train", "dev"} and att["invariants"]["split_metadata_complete"] is True
    assert any("moved group" in n for n in s["split_notes"])


def test_filling_moves_whole_groups_only_and_is_order_independent():
    for seed in range(40):
        rng = random.Random(seed)
        n_spk = rng.randint(2, 6)
        shared = seed % 2 == 1        # odd seeds: speakers talk in both languages, so groups span languages
        rows = []
        for i in range(rng.randint(6, 30)):
            lang = rng.choice(["en", "hi"])
            rows.append(mk(i, spk=f"spk-{rng.randrange(n_spk)}" + ("" if shared else f"-{lang}"), lang=lang, pcm=pcm(seed * 100 + i)))
        a = assign_splits(rows)
        sh = rows[:]
        rng.shuffle(sh)
        b = assign_splits(sh)
        assert a.rows == b.rows and a.registry.segments == b.registry.segments and a.report == b.report
        assert groups_ok(a.rows) and not check_leakage(a.rows).hard
        for lang, g in a.report["groups_per_language"].items():
            per = eligible_per_split([r for r in a.rows if r["language"]["target_lang"] == lang])
            assert per["train"] > 0
            if not shared:
                assert (per["dev"] > 0) == (g["groups"] >= 2), (seed, lang, g, per)
            assert (lang in a.report["languages_without_dev"]) == (per["dev"] == 0)


def test_large_data_is_not_touched_by_the_filling_step():
    rows = [mk(i) for i in range(3000)]
    res = assign_splits(rows)
    assert res.report["rebalanced"] == [] and res.report["languages_without_dev"] == []
    assert res.rows == assign_splits(rows, cfg=SplitConfig(fill_required=False)).rows


def test_a_single_group_goes_to_train_never_to_an_evaluation_split():
    for i in range(60):          # the hash threshold alone sends about 4 % of single groups to dev or test
        res = assign_splits([mk(1000 + i)])
        assert res.rows[0]["grouping"]["split"] == "train"


def test_pseudo_labelled_groups_are_not_used_to_fill_dev():
    rows = [mk(0, spk="a"), mk(1, spk="a"), mk(2, spk="b", label="pseudo")]
    res = assign_splits(rows)
    assert eligible_per_split(res.rows)["dev"] == 0 and res.report["languages_without_dev"] == ["en"]
    assert res.report["rebalanced"] == []


def _bilingual_case(n_hi_alone, en_alone_label="human"):
    """'en' has three speakers: 'bi' (1 s of en, 40 s of hi), 'en-a' (3 s), 'en-b' (10 s). 'hi' also has its own speakers.
    At 96/2/2 the closest en duration to the 2 % dev share is the bilingual speaker's 1 s."""
    rows, i = [], 0
    def add(n, spk, lang, label="human"):
        nonlocal i
        for _ in range(n):
            rows.append(mk(i, spk=spk, lang=lang, pcm=pcm(i), label=label))
            i += 1
    add(1, "bi", "en")
    add(40, "bi", "hi")
    add(3, "en-a", "en", en_alone_label)
    add(10, "en-b", "en", en_alone_label)
    for k in range(n_hi_alone):
        add(1, f"hi-{k}", "hi")
    return rows


def _salt_with_all_en_in_train(rows):
    """A salt under which the hash threshold leaves every en group in train (so en's dev must be filled)."""
    for k in range(500):
        cfg = SplitConfig(salt=f"bilingual-{k}", fill_required=False)
        res = assign_splits(rows, cfg=cfg)
        en = {r["grouping"]["split"] for r in res.rows if r["language"]["target_lang"] == "en"}
        bi = {r["grouping"]["split"] for r in res.rows if r["source"]["speaker_id"].endswith("bi")}
        hi_dev = any(r["grouping"]["split"] == "dev" for r in res.rows if r["language"]["target_lang"] == "hi")
        if en == {"train"} and bi == {"train"} and hi_dev:
            return f"bilingual-{k}"
    raise AssertionError("no salt found")


def test_a_bilingual_group_is_not_moved_into_dev_when_it_carries_much_of_another_language():
    rows = _bilingual_case(n_hi_alone=150)
    cfg = SplitConfig(salt=_salt_with_all_en_in_train(rows))
    res = assign_splits(rows, cfg=cfg)
    moved = res.report["rebalanced"]
    assert [m["lang"] for m in moved] == ["en"] and moved[0]["to"] == "dev"
    hi_dev = [r for r in res.rows if r["language"]["target_lang"] == "hi" and r["grouping"]["split"] == "dev"]
    assert not any(r["source"]["speaker_id"].endswith("bi") for r in hi_dev), "40 s of hi went to dev with the en group"
    assert {r["source"]["speaker_id"].rsplit("/", 1)[-1] for r in res.rows if r["grouping"]["split"] == "dev"
            and r["language"]["target_lang"] == "en"} == {"en-a"}
    sh = rows[::-1]
    assert assign_splits(sh, cfg=cfg).rows == res.rows               # deterministic, independent of input order


def test_no_safe_group_leaves_dev_empty_and_says_why():
    rows = _bilingual_case(n_hi_alone=20, en_alone_label="pseudo")   # the en-only groups cannot be used in dev
    cfg = SplitConfig(salt=_salt_with_all_en_in_train(rows))
    res = assign_splits(rows, cfg=cfg)
    assert res.report["rebalanced"] == [] and "en" in res.report["languages_without_dev"]
    assert all(r["grouping"]["split"] == "train" for r in res.rows if r["source"]["speaker_id"].endswith("bi"))
    [n] = res.report["not_rebalanced"]
    assert n["lang"] == "en" and n["to"] == "dev" and "'hi'" in n["reason"] and "more audio in dev than in train" in n["reason"]


def test_dev_ratio_zero_is_a_deliberate_train_only_build():
    cfg = SplitConfig(ratios={"train": 1.0, "dev": 0.0, "test": 0.0})
    res = assign_splits([mk(i) for i in range(20)], cfg=cfg)
    assert set(eligible_per_split(res.rows)) == {"train"} and cfg.required_splits() == ("train",)
    assert res.report["languages_without_dev"] == []


def test_gate_invariant_is_false_when_train_or_dev_has_no_rows():
    rows = assign_splits([mk(i, spk="one") for i in range(6)]).rows
    ev = evaluate_invariants(rows, model="flex")
    assert ev["split_metadata_complete"]["value"] is False and "['dev']" in ev["split_metadata_complete"]["detail"]
    assert evaluate_invariants(rows, model="flex", required_splits=("train",))["split_metadata_complete"]["value"] is True
    both = assign_splits([mk(i, spk=f"s{i % 3}") for i in range(6)]).rows
    assert evaluate_invariants(both, model="flex")["split_metadata_complete"]["value"] is True


# ------------------------------------------------------------------ changed ratios are never silently ignored
A = SplitConfig(ratios={"train": 0.96, "dev": 0.02, "test": 0.02})
B = SplitConfig(ratios={"train": 0.3, "dev": 0.35, "test": 0.35})


def test_changed_ratios_with_a_frozen_registry_are_refused():
    rows = [mk(i) for i in range(400)]
    first = assign_splits(rows, cfg=A)
    with pytest.raises(SplitConfigChanged) as e:
        assign_splits(rows, first.registry, B)
    msg = str(e.value)
    assert '"train":0.96' in msg and '"train":0.3' in msg and "resplit: true" in msg and "--resplit" in msg and "400 segment" in msg


def test_resplit_honours_the_new_ratios_exactly_like_a_fresh_split():
    rows = [mk(i) for i in range(400)]
    first = assign_splits(rows, cfg=A)
    again = assign_splits(rows, first.registry, B, resplit=True)
    fresh = assign_splits(rows, cfg=B)
    assert again.rows == fresh.rows and again.registry.segments == fresh.registry.segments
    c = eligible_per_split(again.rows)
    assert abs(c["dev"] / 400 - 0.35) < 0.08 and abs(c["train"] / 400 - 0.3) < 0.08
    assert again.report["registry_note"].startswith("resplit: 400 frozen segment(s)")
    assert again.registry.config == B.fingerprint()


def test_unchanged_ratios_keep_the_frozen_splits_even_with_resplit_set():
    rows = [mk(i) for i in range(200)]
    first = assign_splits(rows[:120], cfg=A)
    more = assign_splits(rows, first.registry, A, resplit=True)
    assert more.report["frozen_segments"] == 120 and more.report["registry_note"] is None
    assert all(more.registry.segments[k] == v for k, v in first.registry.segments.items())


def test_registry_roundtrip_keeps_the_config_and_old_registries_are_reported(tmp_path):
    rows = [mk(i) for i in range(50)]
    first = assign_splits(rows, cfg=A)
    first.registry.save(tmp_path / "r.json")
    assert SplitRegistry.load(tmp_path / "r.json").config == A.fingerprint()
    old = SplitRegistry(first.registry.segments, first.registry.atoms)        # written before the config was stored
    res = assign_splits(rows, old, B)
    assert "does not record the ratios" in res.report["registry_note"] and res.report["frozen_segments"] == 50


def test_resplit_also_discards_a_registry_written_before_the_config_was_stored():
    rows = [mk(i) for i in range(400)]
    first = assign_splits(rows, cfg=A)
    legacy = SplitRegistry(first.registry.segments, first.registry.atoms)       # what earlier itdb versions wrote
    again = assign_splits(rows, legacy, B, resplit=True)
    assert again.rows == assign_splits(rows, cfg=B).rows
    assert again.report["registry_note"].startswith("resplit: 400 frozen segment(s)") and again.report["frozen_segments"] == 0


def test_pipeline_refuses_changed_ratios_after_a_pass_and_resplits_on_request(tmp_path, capsys, monkeypatch):
    tk = find_assets_dir("flex")
    if tk is None:
        pytest.skip("flex tokenizer not found: the registry is committed only on a PASS attestation")
    run, _ = small_run(tmp_path, [f"s{i}" for i in range(40)], n=40, seconds=2.0)
    out = tmp_path / "out"
    kw = dict(tokenizer_dir=tk, formats=("flat",), near_dedup=False)
    s1 = run_backhalf(run, out, **kw)
    assert s1["status"] == "PASS" and (out / "split_registry.json").exists()
    before = {r["segment_id"]: r["grouping"]["split"] for r in read_canonical_parquet(out / "canonical.parquet")}

    att_before = (out / "gate_attestation.json").read_bytes()
    pack_before = {q.relative_to(out): q.read_bytes() for q in sorted((out / "packed").rglob("*")) if q.is_file()}
    dedup_before = (out / "dedup.json").read_bytes()

    def no_dedup(*a, **k):
        raise AssertionError("a run refused for changed split settings must not run dedup first")
    with monkeypatch.context() as m:
        m.setattr(pipeline, "run_dedup", no_dedup)
        with pytest.raises(BackHalfRefused, match="resplit: true"):
            run_backhalf(run, out, split_cfg=B, **kw)
    # the refusal comes before anything is deleted or recomputed: the previous pack and its attestation stay valid
    assert (out / "gate_attestation.json").read_bytes() == att_before and (out / "dedup.json").read_bytes() == dedup_before
    assert {q.relative_to(out): q.read_bytes() for q in sorted((out / "packed").rglob("*")) if q.is_file()} == pack_before
    assert verify_attestation(json.loads(att_before), out / "packed") == []
    assert main(["backhalf", str(run), str(out), "--tokenizer-dir", str(tk), "--split-ratios", "0.3,0.35,0.35"]) == 3
    assert "REFUSED: split settings changed" in capsys.readouterr().err

    s2 = run_backhalf(run, out, split_cfg=B, resplit=True, **kw)
    after = {r["segment_id"]: r["grouping"]["split"] for r in read_canonical_parquet(out / "canonical.parquet")}
    assert s2["status"] == "PASS" and after != before
    assert s2["rows_per_split"]["dev"] > 5 and s2["rows_per_split"]["test"] > 5
    assert any(n.startswith("resplit: 40 frozen") for n in s2["split_notes"])
    assert SplitRegistry.load(out / "split_registry.json").config == B.fingerprint()
    assert SplitRegistry.load(str(out / "split_registry.json") + ".replaced").config == A.fingerprint()


def test_pipeline_resplits_a_registry_written_by_the_released_itdb_and_keeps_it_as_replaced(tmp_path):
    tk = find_assets_dir("flex")
    if tk is None:
        pytest.skip("flex tokenizer not found: the registry is committed only on a PASS attestation")
    run, _ = small_run(tmp_path, [f"s{i}" for i in range(40)], n=40, seconds=2.0)
    out = tmp_path / "out"
    kw = dict(tokenizer_dir=tk, formats=("flat",), near_dedup=False)
    assert run_backhalf(run, out, **kw)["status"] == "PASS"
    reg = out / "split_registry.json"
    legacy = json.loads(reg.read_text(encoding="utf-8"))
    del legacy["config"]                                            # what itdb wrote before the settings were stored
    reg.write_text(json.dumps(legacy), encoding="utf-8")
    s2 = run_backhalf(run, out, split_cfg=B, resplit=True, **kw)
    assert s2["status"] == "PASS" and any(n.startswith("resplit: 40 frozen") for n in s2["split_notes"])
    assert s2["rows_per_split"]["dev"] > 5 and s2["rows_per_split"]["test"] > 5
    assert SplitRegistry.load(reg).config == B.fingerprint()
    assert json.loads(open(str(reg) + ".replaced", encoding="utf-8").read()) == legacy


# ------------------------------------------------------------------ the two audited scenarios through `itdb run`
def test_itdb_run_on_the_default_fixture_has_train_and_dev(tmp_path):
    from indic_transcribe_data.cli import main as itdb
    if find_assets_dir("core") is None:
        pytest.skip("released tokenizer files not found")
    fx, run = tmp_path / "fx", tmp_path / "run"
    assert itdb(["make-fixture", str(fx), "--n", "12"]) == 0
    assert itdb(["run", str(fx / "recipe.yaml"), "--run-dir", str(run)]) in (0, 2)      # 2: no NeMo interpreter here
    att = json.loads((run / "backhalf" / "gate_attestation.json").read_text())
    assert set(att["split_manifest_hashes"]) >= {"train", "dev"}
    metrics = json.loads((run / "backhalf" / "metrics.json").read_text())
    assert metrics["rows_per_split"]["dev"] > 0 and metrics["rows_per_split"]["train"] > metrics["rows_per_split"]["dev"]


def test_itdb_run_with_one_constant_speaker_id_is_a_clear_hard_fail(tmp_path, capsys):
    from indic_transcribe_data.cli import main as itdb
    from indic_transcribe_data.testing.synth import write_corpus
    if find_assets_dir("core") is None:
        pytest.skip("released tokenizer files not found")
    fx, run = tmp_path / "fx", tmp_path / "run"
    write_corpus(fx, n=10, langs=["hi"])
    mp = fx / "manifest_hi.jsonl"
    rows = [dict(json.loads(x), speaker_id="unknown") for x in mp.read_text(encoding="utf-8").splitlines()]
    mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    assert itdb(["run", str(fx / "recipe.yaml"), "--run-dir", str(run)]) == 3
    err = capsys.readouterr().err
    assert "HARD FAIL: the dev split is empty" in err and "speaker_id 'synth_hi/unknown'" in err and "Traceback" not in err
    assert not (run / "backhalf" / "gate_attestation.json").exists()
    assert (run / "backhalf" / "report" / "index.html").exists()
