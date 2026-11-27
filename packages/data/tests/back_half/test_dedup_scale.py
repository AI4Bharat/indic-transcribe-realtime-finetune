"""Audit M10: near-duplicate candidate generation scales and still finds every true duplicate.

Null to compare against: two unrelated clips must NOT become a candidate pair. With the first index (shared 16-bit
half-fingerprints, threshold 8) two unrelated 10 s clips shared about 11 by chance, so about 85 % of ALL pairs were candidates.
"""
import hashlib
import time

import numpy as np

from indic_transcribe_data.dedup import DedupConfig, run_dedup
from indic_transcribe_data.dedup import fingerprint as fpm

HOP = fpm.HOP_SEC


def row(sid, fp):
    dur = len(fp) * HOP + 0.032
    h = hashlib.sha256(sid.encode()).hexdigest()
    return {"example_id": sid + ".native", "segment_id": sid, "recording_id": "rec-" + sid, "output_mode": "native",
            "audio": {"segment_pcm_sha256": h, "canonical_pcm_sha256": h, "start_sample": 0, "num_samples": int(dur * 16000),
                      "duration": dur, "uri": "unused"},
            "language": {"target_lang": "hi"}, "label": {"kind": "human"}, "text": {"canonical": "t " + sid},
            "quality": {"decision": "pass", "reason_codes": []}, "source": {"source_id": "s"}, "grouping": {}}


def noisy_copy(fp, ber, shift, rng):
    """A near duplicate: every bit flipped with probability ``ber``, the first ``shift`` frames cut off."""
    flips = (rng.random((len(fp), 32)) < ber).astype(np.uint64)
    mask = (flips * (1 << np.arange(32, dtype=np.uint64))).sum(axis=1).astype(np.uint32)
    return (fp ^ mask)[shift:]


def corpus(n, n_dup, seed, max_ber):
    rng = np.random.default_rng(seed)
    fps, planted = {}, []
    for i in range(n):
        fps[f"seg-{i:06d}"] = rng.integers(0, 2 ** 32, int(rng.uniform(3, 15) / HOP), dtype=np.uint32)
    for j in range(n_dup):
        src = f"seg-{int(rng.integers(0, n)):06d}"
        fps[f"dup-{j:06d}"] = noisy_copy(fps[src], float(rng.uniform(0.005, max_ber)), int(rng.integers(0, 6)), rng)
        planted.append(tuple(sorted((f"dup-{j:06d}", src))))
    return [row(k, v) for k, v in fps.items()], fps, planted


def confirmed(dd):
    return {(e["a"], e["b"]): e["kind"] for e in dd.edges if e["kind"].startswith("near_")}


def brute_force(rows, fps, cfg):
    """The reference: confirm EVERY pair, no index at all."""
    out = {}
    rows = sorted(rows, key=lambda r: r["segment_id"])
    for i, ra in enumerate(rows):
        for rb in rows[i + 1:]:
            ratio = ra["audio"]["duration"] / rb["audio"]["duration"]
            if not (cfg.duration_ratio[0] <= ratio <= cfg.duration_ratio[1]):
                continue
            m = fpm.match_fingerprints(fps[ra["segment_id"]], fps[rb["segment_id"]])
            if m is None or m.overlap_fraction < cfg.minimum_overlap_fraction or m.overlap_sec < cfg.minimum_overlap_sec:
                continue
            if m.similarity >= cfg.candidate_similarity:
                out[(ra["segment_id"], rb["segment_id"])] = "near_verified" if m.similarity >= cfg.verified_similarity else "near_candidate"
    return out


def test_results_equal_an_exhaustive_search():
    """Bit error rates on both sides of the 0.90 similarity threshold: the index must lose no pair the full search confirms."""
    cfg = DedupConfig()
    rows, fps, planted = corpus(150, 60, seed=5, max_ber=0.13)
    dd = run_dedup(rows, None, cfg, fingerprints=fps)
    want = brute_force(rows, fps, cfg)
    assert confirmed(dd) == want
    kinds = set(want.values())
    assert kinds == {"near_verified", "near_candidate"} and 30 < len(want) < 60          # some planted copies are too noisy: not duplicates


def test_unrelated_clips_are_not_candidates():
    rng = np.random.default_rng(1)
    idx = fpm.FingerprintIndex()
    for i in range(400):
        idx.add(f"c{i:04d}", rng.integers(0, 2 ** 32, 625, dtype=np.uint32))             # 400 unrelated 10 s clips
    assert idx.candidate_pairs() == []                                                   # 79,800 pairs, none a candidate
    assert idx.stats["votes"] < 50_000                                                   # chance key collisions, far below min_hits per pair


def test_few_thousand_rows_true_duplicates_found_and_candidates_stay_near_the_truth():
    rows, fps, planted = corpus(3000, 150, seed=0, max_ber=0.085)
    t = time.perf_counter()
    dd = run_dedup(rows, None, fingerprints=fps)
    seconds = time.perf_counter() - t
    found = confirmed(dd)
    assert set(planted) <= set(found)                                    # every planted duplicate is confirmed
    st = dd.stats["near_index"]
    all_pairs = len(rows) * (len(rows) - 1) // 2
    assert len(planted) <= st["candidate_pairs"] <= 2 * len(planted)     # the first index: about 0.85 * 4.96 M pairs
    assert st["candidate_pairs"] < 1e-4 * all_pairs
    assert st["skipped_keys"] == 0 and st["clips_not_searchable"] == 0 and dd.stats["near_index_warnings"] == []
    assert seconds < 120, seconds                                        # about 4 s here; the first index needed minutes at this size


def test_result_does_not_depend_on_block_size_or_insertion_order(monkeypatch):
    rows, fps, planted = corpus(300, 40, seed=3, max_ber=0.085)
    a = fpm.FingerprintIndex()
    for k in sorted(fps):
        a.add(k, fps[k])
    want = a.candidate_pairs()
    monkeypatch.setattr(fpm.FingerprintIndex, "_BLOCK_VOTES", 500)       # many small blocks
    b = fpm.FingerprintIndex()
    for k in sorted(fps, reverse=True):
        b.add(k, fps[k])
    assert b.candidate_pairs() == want and set(planted) <= set(want)
    assert all(x < y for x, y in want) and want == sorted(want)


def test_too_common_keys_are_skipped_and_reported_not_silently_ignored():
    """Digital silence gives one sub-fingerprint value for every frame: its posting is skipped, the clips that consist of
    nothing else are counted, and duplicates that have real content around the silence are still found."""
    rng = np.random.default_rng(2)
    fps = {}
    silence = np.zeros(300, dtype=np.uint32)
    for i in range(40):                                                  # speech, 300 frames of silence, speech
        fps[f"seg-{i:03d}"] = np.concatenate([rng.integers(0, 2 ** 32, 200, dtype=np.uint32), silence,
                                              rng.integers(0, 2 ** 32, 200, dtype=np.uint32)])
    fps["dup-000"] = noisy_copy(fps["seg-007"], 0.03, 0, rng)
    for i in range(5):
        fps[f"mute-{i}"] = np.zeros(400 + i, dtype=np.uint32)             # nothing but silence
    rows = [row(k, v) for k, v in fps.items()]
    dd = run_dedup(rows, None, DedupConfig(max_fingerprint_posting=2000), fingerprints=fps)
    st = dd.stats["near_index"]
    assert st["skipped_keys"] == 4 and st["skipped_key_fraction"] > 0.4 and st["clips_not_searchable"] == 5
    assert ("dup-000", "seg-007") in confirmed(dd) and len(confirmed(dd)) == 1
    warn = " ".join(dd.stats["near_index_warnings"])
    assert "5 clip(s)" in warn and "near-duplicate search did not cover them" in warn and "skipped as too common" in warn
