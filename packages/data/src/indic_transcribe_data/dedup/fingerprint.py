"""Deterministic log-mel sub-fingerprints (Philips-style) for near-duplicate audio retrieval.

No external fingerprinting dependency (D-22): 16 kHz mono int16 PCM -> 33-band log-mel energies ->
one 32-bit sub-fingerprint per frame (sign of the time/band second difference). The bit pattern does not change with
gain or DC offset. Pure numpy; bit-for-bit deterministic on a given numpy build (float64 throughout; comparisons use only
sign bits).

What near-duplicate search finds (measured, real speech: 950 planted copies of clips from an 18k-clip Kannada set,
search plus confirmation at similarity 0.90): 255 of 950 found. Found: gain changes (+-6 dB, and 40 of 50 at -20 dB),
mp3 at 64 kbps (46 of 50), 44.1 kHz resampling (50 of 50). Not found: copies padded or trimmed by 100-300 ms (0 of 150),
mp3 at 32 kbps (0 of 100), opus at 12/24 kbps (0 of 150), added white noise at 30/20 dB (0 of 100), 8 kHz resampling
(2 of 50). It is not protection against re-encoded or shifted copies; grouping by recording or speaker is.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

SR = 16000
FP_PARAMS = {"version": "logmel-fp-v1", "sr": SR, "n_fft": 512, "hop": 256, "n_mels": 33,
             "fmin": 300.0, "fmax": 7500.0, "bits": 32}
HOP_SEC = FP_PARAMS["hop"] / SR


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


_FB_CACHE: dict = {}


def _mel_filterbank() -> np.ndarray:
    if "fb" in _FB_CACHE:
        return _FB_CACHE["fb"]
    p = FP_PARAMS
    n_bins = p["n_fft"] // 2 + 1
    pts = _mel_to_hz(np.linspace(_hz_to_mel(p["fmin"]), _hz_to_mel(p["fmax"]), p["n_mels"] + 2))
    freqs = np.linspace(0, SR / 2, n_bins)
    fb = np.zeros((p["n_mels"], n_bins))
    for i in range(p["n_mels"]):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / (c - lo)
        dn = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    _FB_CACHE["fb"] = fb
    return fb


def fingerprint_pcm(pcm: np.ndarray) -> np.ndarray:
    """int16/float PCM at 16 kHz -> uint32 array, one sub-fingerprint per frame (len 0 if too short)."""
    x = np.asarray(pcm)
    x = x.astype(np.float64) / 32768.0 if x.dtype.kind == "i" else x.astype(np.float64)
    n_fft, hop = FP_PARAMS["n_fft"], FP_PARAMS["hop"]
    if x.shape[0] < n_fft + 2 * hop:
        return np.zeros(0, dtype=np.uint32)
    n_frames = 1 + (x.shape[0] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ _mel_filterbank().T
    e = np.log(mel + 1e-10)
    d = e[:, :-1] - e[:, 1:]                      # band difference
    dd = d[1:] - d[:-1]                           # time difference of band difference
    bits = (dd > 0).astype(np.uint64)             # (n_frames-1, 32)
    weights = (1 << np.arange(32, dtype=np.uint64))[None, :]
    return (bits * weights).sum(axis=1).astype(np.uint32)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount32(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    return (_POP[a & 0xFF].astype(np.int32) + _POP[(a >> 8) & 0xFF] + _POP[(a >> 16) & 0xFF] + _POP[(a >> 24) & 0xFF])


def bit_similarity(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return 1.0 - float(_popcount32(a[:n] ^ b[:n]).sum()) / (32.0 * n)


@dataclass(frozen=True)
class Match:
    offset: int            # frames: b[i] aligns with a[i + offset]
    overlap_frames: int
    similarity: float
    overlap_sec: float
    overlap_fraction: float  # of the shorter fingerprint


def match_fingerprints(a: np.ndarray, b: np.ndarray, *, max_shift: int | None = None) -> Match | None:
    """Best alignment of ``b`` against ``a`` by sub-fingerprint voting then full bit-similarity.
    Returns None when no common 16-bit half-fingerprints exist."""
    if len(a) == 0 or len(b) == 0:
        return None
    votes: dict[int, int] = defaultdict(int)
    for half_shift in (0, 16):
        ka = ((a >> half_shift) & 0xFFFF).astype(np.int64)
        kb = ((b >> half_shift) & 0xFFFF).astype(np.int64)
        pos_a = defaultdict(list)
        for i, k in enumerate(ka.tolist()):
            pos_a[k].append(i)
        for j, k in enumerate(kb.tolist()):
            for i in pos_a.get(k, ()):
                votes[i - j] += 1
    if not votes:
        return None
    best_off = sorted(votes.items(), key=lambda kv: (-kv[1], abs(kv[0]), kv[0]))[:3]
    best: Match | None = None
    for off, _ in best_off:
        if max_shift is not None and abs(off) > max_shift:
            continue
        lo_a, lo_b = max(off, 0), max(-off, 0)
        n = min(len(a) - lo_a, len(b) - lo_b)
        if n <= 0:
            continue
        sim = bit_similarity(a[lo_a:lo_a + n], b[lo_b:lo_b + n])
        m = Match(off, n, sim, n * HOP_SEC, n / min(len(a), len(b)))
        if best is None or (m.similarity, m.overlap_frames) > (best.similarity, best.overlap_frames):
            best = m
    return best


class FingerprintIndex:
    """Candidate retrieval for near-duplicate search: pairs of clips with at least ``min_hits`` frames that line up at ONE
    time offset and agree in at least three of the four bytes of the 32-bit sub-fingerprint.

    Why aligned votes. A true near duplicate (bit similarity >= 0.90 over the overlap) agrees on three of four bytes in
    about 22 % of its aligned frames when bit errors are independent, so even a 2 s overlap (125 frames) gives about 27
    aligned hits. Two unrelated clips share such a 24-bit key only by chance (about 1e-4 expected hits per offset for 10 s
    clips), so chance pairs never reach ``min_hits``. The first index counted shared 16-bit half-fingerprints regardless of
    position: two unrelated 10 s clips share about 11 of those by chance, above its threshold of 8, so about 85 % of all
    pairs became candidates and the search was quadratic.

    Cost. One sort per byte-triple table (four tables), then one vote per colliding frame pair. For unrelated audio that is
    about 0.04 * N^2 votes for N ten-second clips (the 16-bit index enumerated about 5.5 * N^2 Python dict updates).
    Keys held by more than ``max_posting`` frames (digital silence, steady tones) are skipped, and that is reported:
    ``stats`` has the number of skipped keys, the fraction of frame keys they held and the clips left with fewer than
    ``min_hits`` usable frames, which near-duplicate search cannot see.

    Every candidate is still confirmed with :func:`match_fingerprints`; the index only decides which pairs are looked at."""

    _BLOCK_VOTES = 6_000_000      # frame pairs expanded per block of clips: bounds memory, not the result

    def __init__(self, min_hits: int = 8, max_posting: int = 2000):
        self.min_hits, self.max_posting = min_hits, max_posting
        self.fps: dict[str, np.ndarray] = {}
        self.stats: dict = {}

    def add(self, key: str, fp: np.ndarray) -> None:
        self.fps[key] = np.asarray(fp, dtype=np.uint32)

    def candidate_pairs(self) -> list[tuple[str, str]]:
        ids = sorted(k for k, fp in self.fps.items() if len(fp))
        self.stats = {"index": "aligned-3of4-bytes", "indexed_clips": len(ids), "indexed_frames": 0, "votes": 0,
                      "skipped_keys": 0, "skipped_key_fraction": 0.0, "clips_not_searchable": 0, "candidate_pairs": 0}
        if len(ids) < 2:
            return []
        n = len(ids)
        lens = np.array([len(self.fps[k]) for k in ids], dtype=np.int64)
        first = np.cumsum(lens) - lens                 # first frame of every clip in the concatenation
        F = np.concatenate([self.fps[k] for k in ids])
        nf = len(F)
        clip = np.repeat(np.arange(n, dtype=np.int64), lens)
        pos = np.arange(nf, dtype=np.int64) - np.repeat(first, lens)
        bias = int(lens.max())
        span = 2 * bias + 1                            # offsets lie in (-max_len, max_len)
        if n * n * span >= 2 ** 62 or nf >= 2 ** 31:
            raise ValueError(f"too many clips for one in-memory index ({n} clips, {nf} frames)")

        # per table t (the sub-fingerprint without byte t): frames sorted by key, and for every frame the slice of that
        # order which holds its key (start, size). size 0 marks a key that is alone or held by too many frames.
        order, start, size = [], [], []
        skipped_keys = skipped_frames = 0
        too_common = np.ones(nf, dtype=bool)           # frames whose key was skipped in all four tables
        for t in range(4):
            low = np.uint32((1 << (8 * t)) - 1)
            key = (F & low) | ((F >> np.uint32(8)) & ~low)
            o = np.argsort(key, kind="stable").astype(np.int32)
            ks = key[o]
            st = np.concatenate([[0], np.flatnonzero(ks[1:] != ks[:-1]) + 1])
            sz = np.diff(np.concatenate([st, [nf]]))
            big = sz > self.max_posting
            skipped_keys += int(big.sum())
            skipped_frames += int(sz[big].sum())
            sz_ok = np.where(big | (sz < 2), 0, sz)
            f_start = np.empty(nf, dtype=np.int32)
            f_size = np.empty(nf, dtype=np.int32)
            f_start[o] = np.repeat(st, sz)
            f_size[o] = np.repeat(sz_ok, sz)
            f_big = np.empty(nf, dtype=bool)
            f_big[o] = np.repeat(big, sz)
            too_common &= f_big
            order.append(o), start.append(f_start), size.append(f_size)
            del key, ks
        cost = size[0].astype(np.int64) + size[1] + size[2] + size[3]
        per_clip_ok = np.bincount(clip[~too_common], minlength=n)       # frames with at least one key that is searched

        clip_cost = np.add.reduceat(cost, first)
        pairs: list[np.ndarray] = []
        votes = 0
        c0 = 0
        while c0 < n:                                   # blocks of whole clips with a bounded number of votes
            c1, acc = c0, 0
            while c1 < n and (c1 == c0 or acc + clip_cost[c1] <= self._BLOCK_VOTES):
                acc += int(clip_cost[c1])
                c1 += 1
            f0, f1 = int(first[c0]), int(first[c1 - 1] + lens[c1 - 1])
            packed = []
            for t in range(4):
                sz = size[t][f0:f1].astype(np.int64)
                tot = int(sz.sum())
                if not tot:
                    continue
                a = np.repeat(np.arange(f0, f1, dtype=np.int64), sz)
                within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(sz) - sz, sz)
                b = order[t][np.repeat(start[t][f0:f1].astype(np.int64), sz) + within].astype(np.int64)
                keep = clip[b] > clip[a]                # every cross-clip frame pair once, from its lower clip
                if t:                                   # equal in all four bytes: counted in table 0 only
                    keep &= F[a] != F[b]
                a, b = a[keep], b[keep]
                packed.append((clip[a] * n + clip[b]) * span + (pos[a] - pos[b] + bias))
            c0 = c1
            if not packed:
                continue
            v, cnt = np.unique(np.concatenate(packed), return_counts=True)
            votes += int(cnt.sum())
            pairs.append(np.unique(v[cnt >= self.min_hits] // span))     # enough votes at one offset
        out = np.unique(np.concatenate(pairs)) if pairs else np.zeros(0, dtype=np.int64)
        self.stats.update(indexed_frames=nf, votes=votes, skipped_keys=skipped_keys,
                          skipped_key_fraction=round(skipped_frames / (4 * nf), 6),
                          clips_not_searchable=int((per_clip_ok < self.min_hits).sum()), candidate_pairs=int(len(out)))
        return [(ids[int(p) // n], ids[int(p) % n]) for p in out.tolist()]
