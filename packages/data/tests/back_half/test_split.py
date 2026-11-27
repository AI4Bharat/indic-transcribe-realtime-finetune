import copy
import random
from collections import defaultdict

import numpy as np

import synth
from indic_transcribe_contracts import validate_canonical_row
from indic_transcribe_data.split import (SplitConfig, SplitRegistry, assign_splits, check_leakage, eval_adequacy)

PCM = synth.make_audio(1, 1.0)


def mk(i, rec=None, spk=None, doc=None, lang="en", src="src-a", pcm=None, label="human"):
    pcm = PCM if pcm is None else pcm
    r = synth.make_row(lang, "native", f"seg-{i:05d}", rec or f"rec-{i:05d}", "audio/aa/x.flac", pcm, 0, len(pcm),
                       synth.sentence(lang, np.random.default_rng(i)), src, spk or f"spk-{i:05d}", doc or f"doc-{i:05d}")
    r["label"]["kind"] = label
    return r


def groups_ok(rows):
    """No recording/speaker/doc spans two splits."""
    seen = defaultdict(set)
    for r in rows:
        if r["quality"]["decision"] in ("fail", "quarantine"):
            continue
        for k in (("rec", r["recording_id"]), ("spk", r["source"]["speaker_id"]), ("doc", r["source"]["document_id"])):
            seen[k].add(r["grouping"]["split"])
    return all(len(v) == 1 for v in seen.values())


def test_ratios_close_to_target_and_groups_atomic():
    rows = [mk(i, spk=f"spk-{i // 5}", doc=f"doc-{i // 25}", rec=f"rec-{i // 2}") for i in range(2000)]
    res = assign_splits(rows)
    assert groups_ok(res.rows)
    from collections import Counter
    c = Counter(r["grouping"]["split"] for r in res.rows)
    # the connected closure merges spk/doc/rec chains, so only coarse agreement is expected; every split present
    assert c["train"] > c["dev"] and c["train"] > c["test"] and c["dev"] + c["test"] > 0
    for r in res.rows:
        assert validate_canonical_row(r) == []


def test_ratio_for_independent_groups_matches_config():
    rows = [mk(i) for i in range(6000)]            # every segment its own group
    res = assign_splits(rows)
    from collections import Counter
    c = Counter(r["grouping"]["split"] for r in res.rows)
    n = len(rows)
    assert abs(c["dev"] / n - 0.02) < 0.01 and abs(c["test"] / n - 0.02) < 0.01 and abs(c["train"] / n - 0.96) < 0.015


def test_order_independent():
    rows = [mk(i, spk=f"spk-{i // 3}") for i in range(300)]
    a = assign_splits(rows, cfg=SplitConfig(ratios={"train": .5, "dev": .25, "test": .25}))
    sh = rows[:]
    random.Random(1).shuffle(sh)
    b = assign_splits(sh, cfg=SplitConfig(ratios={"train": .5, "dev": .25, "test": .25}))
    assert a.rows == b.rows and a.registry.segments == b.registry.segments


def test_append_stable_never_moves_existing_items():
    cfg = SplitConfig(ratios={"train": .5, "dev": .25, "test": .25})
    first = [mk(i, spk=f"spk-{i // 3}") for i in range(300)]
    r1 = assign_splits(first, cfg=cfg)
    before = {r["segment_id"]: (r["grouping"]["split"], r["grouping"]["split_group_id"]) for r in r1.rows}
    # append: brand-new groups, plus new segments of EXISTING speakers/recordings/documents
    extra = [mk(1000 + i, spk=f"spk-{i // 3}") for i in range(60)]                      # new groups
    extra += [mk(2000 + i, spk=f"spk-{i}", rec=f"rec-{i:05d}") for i in range(0, 90, 7)]  # existing speakers + recordings
    r2 = assign_splits(first + extra, r1.registry, cfg)
    after = {r["segment_id"]: (r["grouping"]["split"], r["grouping"]["split_group_id"]) for r in r2.rows}
    assert all(after[k] == v for k, v in before.items())
    # new segments of an existing speaker/recording inherit that group's split
    for i in range(0, 90, 7):
        assert after[f"seg-{2000 + i:05d}"][0] == before[f"seg-{i:05d}"][0]
    assert groups_ok(r2.rows)
    # a *different* order/size of the first batch does not matter once the registry exists
    r3 = assign_splits(extra, r1.registry, cfg)
    assert {r["segment_id"]: r["grouping"]["split"] for r in r3.rows} == {k: v[0] for k, v in after.items() if k in {r["segment_id"] for r in extra}}


def test_registry_roundtrip_and_hash(tmp_path):
    rows = [mk(i) for i in range(50)]
    res = assign_splits(rows)
    p = tmp_path / "reg.json"
    h1 = res.registry.save(p)
    h2 = SplitRegistry.load(p).save(tmp_path / "reg2.json")
    assert h1 == h2


def test_bridging_segment_is_quarantined_not_moved():
    cfg = SplitConfig(ratios={"train": .34, "dev": .33, "test": .33})
    base = [mk(i) for i in range(200)]
    r1 = assign_splits(base, cfg=cfg)
    sp = {r["segment_id"]: r["grouping"]["split"] for r in r1.rows}
    a = next(r for r in base if sp[r["segment_id"]] == "train")
    b = next(r for r in base if sp[r["segment_id"]] == "test")
    bridge = mk(9000, spk=a["source"]["speaker_id"], rec=b["recording_id"])      # speaker in train, recording in test
    r2 = assign_splits(base + [bridge], r1.registry, cfg)
    out = next(r for r in r2.rows if r["segment_id"] == "seg-09000")
    assert out["quality"]["decision"] == "fail"
    assert set(out["quality"]["reason_codes"]) & {"recording_split_leakage", "speaker_split_leakage"}
    assert validate_canonical_row(out) == []
    # nothing existing moved
    assert {r["segment_id"]: r["grouping"]["split"] for r in r2.rows if r["segment_id"] in sp} == sp
    assert r2.report["quarantined_leakage"]


def test_pseudo_labels_never_leave_train():
    cfg = SplitConfig(ratios={"train": .0, "dev": .5, "test": .5})
    rows = [mk(i, label="pseudo") for i in range(10)]
    for r in rows:
        r["label"]["kind"] = "pseudo"
    res = assign_splits(rows, cfg=cfg)
    assert all(r["quality"]["decision"] == "fail" and "pseudo_label_in_eval_split" in r["quality"]["reason_codes"] for r in res.rows)


def test_modes_of_one_segment_stay_together(processed):
    by_seg = defaultdict(set)
    for r in processed["sp"].rows:
        by_seg[r["segment_id"]].add(r["grouping"]["split"])
    assert all(len(v) == 1 for v in by_seg.values())


def test_leakage_clean_after_split_and_detects_injected_leaks(processed):
    keep = processed["keep"]
    rep = check_leakage(keep, processed["dd"].edges)
    assert rep.hard == []
    # inject: same speaker in two splits
    rows = copy.deepcopy(keep)
    a = next(r for r in rows if r["grouping"]["split"] == "train")
    b = next(r for r in rows if r["grouping"]["split"] == "dev" and r["segment_id"] != a["segment_id"])
    b["source"]["speaker_id"], b["source"]["source_id"] = a["source"]["speaker_id"], a["source"]["source_id"]
    codes = {v["code"] for v in check_leakage(rows).hard}
    assert "speaker_split_leakage" in codes
    # inject: identical PCM across splits
    rows = copy.deepcopy(keep)
    a = next(r for r in rows if r["grouping"]["split"] == "train")
    b = next(r for r in rows if r["grouping"]["split"] != a["grouping"]["split"])
    b["audio"]["segment_pcm_sha256"] = a["audio"]["segment_pcm_sha256"]
    rep = check_leakage(rows)
    assert rep.exact_cross_split
    # overlapping source spans across splits
    rows = copy.deepcopy(keep)
    a = next(r for r in rows if r["grouping"]["split"] == "train")
    b = next(r for r in rows if r["grouping"]["split"] != a["grouping"]["split"])
    b["audio"]["canonical_pcm_sha256"] = a["audio"]["canonical_pcm_sha256"]
    b["audio"]["start_sample"] = a["audio"]["start_sample"]
    assert check_leakage(rows).exact_cross_split


def test_near_dup_across_splits_is_review_not_hard(processed):
    keep = copy.deepcopy(processed["keep"])
    edges = [{"a": keep[0]["segment_id"], "b": next(r["segment_id"] for r in keep if r["grouping"]["split"] != keep[0]["grouping"]["split"]), "kind": "near_verified", "similarity": 0.97}]
    rep = check_leakage(keep, edges)
    assert not rep.hard and any(v["code"] == "near_duplicate_review" for v in rep.violations)


def test_eval_adequacy_flags_small_cells(processed):
    ad = eval_adequacy(processed["keep"])
    assert ad["cells"] and all(c["status"] == "insufficient_evidence" for c in ad["cells"].values())
