import random

import numpy as np

import synth
from indic_transcribe_data.dedup import run_dedup, fingerprint_pcm, match_fingerprints
from indic_transcribe_data.dedup.fingerprint import bit_similarity
from indic_transcribe_data.dedup.cluster import UnionFind
from indic_transcribe_contracts import validate_canonical_row


def test_fingerprint_deterministic_and_gain_noise_invariant():
    a = synth.make_audio(1, 5.0)
    assert np.array_equal(fingerprint_pcm(a), fingerprint_pcm(a.copy()))
    rng = np.random.default_rng(0)
    b = np.clip(a * 0.5 + rng.standard_normal(len(a)) * 20, -32768, 32767).round().astype("<i2")
    assert bit_similarity(fingerprint_pcm(a), fingerprint_pcm(b)) > 0.97


def test_null_similarity_of_unrelated_audio_is_chance():
    # null first: unrelated synthetic segments must sit near 0.5 and far below the 0.90 candidate threshold
    fps = [fingerprint_pcm(synth.make_audio(100 + i, 4.0)) for i in range(12)]
    ms = [match_fingerprints(fps[i], fps[j]) for i in range(12) for j in range(i + 1, 12)]
    sims = [m.similarity if m else 0.5 for m in ms]    # no shared half-fingerprint = no candidate at all
    assert 0.45 < np.mean(sims) < 0.56 and max(sims) < 0.75


def test_shift_tolerance():
    a = synth.make_audio(5, 6.0)
    b = a[3 * 256:]            # shifted by 3 hops
    m = match_fingerprints(fingerprint_pcm(a), fingerprint_pcm(b))
    assert m.similarity > 0.95 and abs(m.offset) == 3


def test_exact_and_near_clusters(processed):
    dd, extra = processed["dd"], processed["extra"]
    kinds = {(e["a"], e["b"]): e["kind"] for e in dd.edges}
    assert any(k == "exact_pcm" and extra["exact"] in pair for pair, k in kinds.items())
    near = [e for e in dd.edges if e["kind"].startswith("near_")]
    assert len(near) == 1 and extra["near"] in (near[0]["a"], near[0]["b"]) and near[0]["similarity"] > 0.95
    assert dd.cluster_of[extra["near"]] == dd.cluster_of["seg-0000-0"]
    assert dd.cluster_of[extra["exact"]] == dd.cluster_of["seg-0001-0"]
    # nothing else merged
    assert dd.stats["clusters_gt1"] == 2
    by_seg = {r["segment_id"]: r for r in dd.rows}
    # near-duplicate: exactly one of the pair is held for review, the other is the representative
    flagged = [s for s in ("seg-0000-0", extra["near"]) if by_seg[s]["quality"]["decision"] == "review"]
    assert len(flagged) == 1
    assert "near_duplicate_review" in by_seg[flagged[0]]["quality"]["reason_codes"]
    # exact duplicates are clustered but not removed
    assert by_seg[extra["exact"]]["quality"]["decision"] == "pass"
    for r in dd.rows:
        assert validate_canonical_row(r) == []
        assert r["grouping"]["duplicate_cluster_id"] == dd.cluster_of[r["segment_id"]]


def test_order_independence(corpus):
    run, rows, _ = corpus
    a = run_dedup(rows, run)
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    b = run_dedup(shuffled, run)
    assert a.rows == b.rows and a.clusters == b.clusters and a.edges == b.edges


def test_short_segments_never_near_match(tmp_path):
    run, rows, _ = synth.make_corpus(tmp_path, n_recordings=3, seconds=(0.4, 0.6), with_near_dup=False, with_exact_dup=False)
    dd = run_dedup(rows, run)
    assert dd.stats["too_short_for_near_match"] > 0 and dd.stats["near_verified_pairs"] == 0


def test_text_duplicates_reported_not_merged(corpus):
    run, rows, _ = corpus
    import copy
    rows = copy.deepcopy(rows)
    t = next(r for r in rows if r["segment_id"] == "seg-0003-0")
    u = next(r for r in rows if r["segment_id"] == "seg-0006-0")
    # same long text, different audio/speaker
    for r in (u,):
        r["text"]["canonical"] = t["text"]["canonical"]
        r["text"]["targets"]["native"]["text"] = t["text"]["canonical"]
    dd = run_dedup(rows, run, enable_near=False)
    assert any({"seg-0003-0", "seg-0006-0"} <= set(g["segments"]) for g in dd.text_groups)
    assert dd.cluster_of["seg-0003-0"] != dd.cluster_of["seg-0006-0"]


def test_union_find_components_deterministic():
    uf = UnionFind()
    for a, b in [("c", "b"), ("b", "a"), ("x", "y")]:
        uf.union(a, b)
    assert uf.components() == {"a": ["a", "b", "c"], "x": ["x", "y"]}


def test_no_docstring_claims_near_dedup_catches_re_encoded_or_shifted_copies():
    """Review F8: on real speech the confirmer found 255 of 950 planted copies and none of the shifted, low-bitrate,
    opus or noisy ones, so nothing in the package may say that near-duplicate search is robust to re-encoding."""
    import re
    from pathlib import Path
    import indic_transcribe_data
    claim = re.compile(r"(invariant|robust|resistant|immune)[^.]{0,60}(re-?encod|transcod|codec|shift)", re.I | re.S)
    hits = [f"{p.name}: {m.group(0)!r}" for p in Path(indic_transcribe_data.__file__).parent.rglob("*.py")
            for m in claim.finditer(p.read_text(encoding="utf-8"))]
    assert hits == []
    from indic_transcribe_data.dedup import fingerprint
    assert "255 of 950 found" in fingerprint.__doc__ and "not protection against re-encoded or shifted copies" in fingerprint.__doc__
