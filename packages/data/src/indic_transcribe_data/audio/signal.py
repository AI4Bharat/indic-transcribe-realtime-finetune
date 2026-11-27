"""Deterministic T1 signal measurements on canonical 16 kHz mono s16 audio (numpy/scipy/pyloudnorm/webrtcvad only)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import signal as ss

SR = 16000
FRAME = 320          # 20 ms
VAD_FRAME = 480      # 30 ms (webrtcvad accepts 10/20/30 ms)


def to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float64) / 32768.0


def _db(v: float, floor: float = -120.0) -> float:
    return floor if v <= 0 else max(floor, 20.0 * math.log10(v))


def level_stats(x: np.ndarray) -> dict:
    return {"peak_dbfs": _db(float(np.abs(x).max())), "rms_dbfs": _db(float(np.sqrt(np.mean(x * x)))),
            "dc_offset": float(np.mean(x)),
            "dc_to_rms_db": _db(abs(float(np.mean(x))) / max(float(np.sqrt(np.mean(x * x))), 1e-12))}


def clipping(x: np.ndarray, hard: float, near: float, flat_step: float = 2.0 / 32768.0) -> dict:
    a = np.abs(x)
    hard_frac = float(np.mean(a >= hard))
    near_frac = float(np.mean(a >= near))
    d = np.abs(np.diff(x, prepend=x[0]))
    cand = (a >= near) & (d <= flat_step)
    # run lengths of consecutive candidate samples
    padded = np.concatenate([[0], cand.view(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    starts, ends = edges[::2], edges[1::2]
    lens = ends - starts
    max_run = int(lens.max()) if lens.size else 0
    n_frames = max(1, x.shape[0] // FRAME)
    hit_frames = set()
    for s, e, ln in zip(starts, ends, lens):
        if ln >= 3:
            hit_frames.update(range(int(s) // FRAME, min(n_frames, (int(e) - 1) // FRAME + 1)))
    return {"hard_clip_fraction": hard_frac, "near_clip_fraction": near_frac, "max_clip_run": max_run,
            "clip_run_ge3_count": int((lens >= 3).sum()), "clip_frame_fraction": len(hit_frames) / n_frames}


def effective_bits(pcm: np.ndarray) -> float:
    """Effective bit depth from the quantisation-step structure: 16 - log2(gcd of non-zero magnitudes)."""
    nz = np.abs(pcm[pcm != 0]).astype(np.int64)
    if nz.size == 0:
        return 0.0
    g = int(np.gcd.reduce(nz))
    return 16.0 - math.log2(max(g, 1))


def lufs(x: np.ndarray) -> dict:
    import pyloudnorm as pyln
    dur = x.shape[0] / SR
    if dur < 0.4:
        return {"lufs": None, "lufs_low_confidence": True}
    try:
        v = float(pyln.Meter(SR).integrated_loudness(x))
    except Exception:
        return {"lufs": None, "lufs_low_confidence": True}
    return {"lufs": v if math.isfinite(v) else None, "lufs_low_confidence": dur < 3.0}


@lru_cache(maxsize=1)
def _wada_table() -> tuple[np.ndarray, np.ndarray]:
    """Clean-room WADA-style lookup: speech amplitudes ~ Gamma(shape 0.4) with random sign, noise ~ Gaussian; for each
    SNR simulate and tabulate G = log(mean|z|) - mean(log|z|). Seeded, so identical in every process."""
    rng = np.random.default_rng(20240607)
    n = 200_000
    speech = rng.gamma(0.4, 1.0, n) * rng.choice([-1.0, 1.0], n)
    speech /= np.sqrt(np.mean(speech ** 2))
    noise = rng.standard_normal(n)
    snrs = np.arange(-20, 61, 1.0)
    g = []
    for s in snrs:
        z = speech * 10 ** (s / 20.0) + noise
        a = np.abs(z) + 1e-12
        g.append(math.log(a.mean()) - float(np.mean(np.log(a))))
    g = np.array(g)
    order = np.argsort(g)
    return g[order], snrs[order]


def wada_snr(x: np.ndarray) -> float | None:
    if x.shape[0] < SR // 2:
        return None
    z = x - x.mean()
    a = np.abs(z) + 1e-12
    if float(np.max(a)) < 1e-6:
        return None
    G = math.log(a.mean()) - float(np.mean(np.log(a)))
    gt, st = _wada_table()
    return float(np.interp(G, gt, st))


def vad_frames(pcm: np.ndarray, backend: str, aggressiveness: int) -> tuple[np.ndarray, int]:
    """Per-frame speech flags and the frame length in samples. Min speech 200 ms, bridge gaps < 100 ms."""
    if backend == "webrtcvad":
        import webrtcvad
        v = webrtcvad.Vad(aggressiveness)
        n = pcm.shape[0] // VAD_FRAME
        flags = np.array([v.is_speech(pcm[i * VAD_FRAME:(i + 1) * VAD_FRAME].astype("<i2").tobytes(), SR) for i in range(n)], dtype=bool)
        fl = VAD_FRAME
    else:
        x = to_float(pcm)
        n = x.shape[0] // FRAME
        rms = np.sqrt((x[: n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1)) if n else np.zeros(0)
        db = 20 * np.log10(np.maximum(rms, 1e-9))
        thr = max(-50.0, (np.percentile(db, 95) - 25.0) if n else -50.0)
        flags, fl = db > thr, FRAME
    flags = _smooth(flags, fl)
    return flags, fl


def _smooth(flags: np.ndarray, fl: int) -> np.ndarray:
    if flags.size == 0:
        return flags
    gap, min_run = max(1, int(0.1 * SR / fl)), max(1, int(0.2 * SR / fl))
    out = flags.copy()

    def runs(arr, val):
        p = np.concatenate([[0], (arr == val).view(np.int8), [0]])
        e = np.flatnonzero(np.diff(p))
        return list(zip(e[::2], e[1::2]))

    for s, e in runs(out, False):          # bridge short interior gaps
        if s > 0 and e < out.size and (e - s) < gap:
            out[s:e] = True
    for s, e in runs(out, True):           # drop too-short speech runs
        if (e - s) < min_run:
            out[s:e] = False
    return out


def speech_stats(pcm: np.ndarray, backend: str, aggressiveness: int) -> dict:
    dur = pcm.shape[0] / SR
    flags, fl = vad_frames(pcm, backend, aggressiveness)
    sec = fl / SR
    if flags.size == 0 or not flags.any():
        return {"speech_ratio": 0.0, "speech_sec": 0.0, "leading_silence_sec": dur, "trailing_silence_sec": dur,
                "_flags": flags, "_fl": fl}
    idx = np.flatnonzero(flags)
    speech = float(flags.sum() * sec)
    return {"speech_ratio": min(1.0, speech / dur), "speech_sec": speech,
            "leading_silence_sec": float(idx[0] * sec), "trailing_silence_sec": float(max(0.0, dur - (idx[-1] + 1) * sec)),
            "_flags": flags, "_fl": fl}


def active_mask(x: np.ndarray, flags: np.ndarray, fl: int) -> np.ndarray:
    m = np.zeros(x.shape[0], dtype=bool)
    for i in np.flatnonzero(flags):
        m[i * fl:(i + 1) * fl] = True
    return m


def active_rms_dbfs(x: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.any():
        return None
    return _db(float(np.sqrt(np.mean(x[mask] ** 2))))


def bandwidth(x: np.ndarray, mask: np.ndarray | None) -> dict:
    """Effective bandwidth and upsampled-telephony evidence from the median-free Welch PSD on active audio."""
    y = x[mask] if mask is not None and mask.sum() >= 4096 else x
    if y.shape[0] < 1024:
        return {"bandwidth_hz": None, "hi_lo_db": None, "cliff_db": None, "upsampled_telephony": False}
    f, p = ss.welch(y, fs=SR, nperseg=1024, noverlap=512, window="hann")
    sel = lambda lo, hi: float(np.mean(p[(f >= lo) & (f < hi)]) + 1e-30)
    lo_band, hi_band = sel(300, 3400), sel(4200, 7800)
    hi_lo = 10 * math.log10(hi_band / lo_band)
    cliff = 10 * math.log10(sel(3000, 3400) / sel(4200, 4800))
    pdb = 10 * np.log10(p + 1e-30)
    ref = 10 * math.log10(lo_band)
    k = np.flatnonzero(pdb >= ref - 50.0)
    bw = float(f[k.max()]) if k.size else 0.0
    return {"bandwidth_hz": bw, "hi_lo_db": hi_lo, "cliff_db": cliff,
            "upsampled_telephony": bool(hi_lo < -35.0 and cliff > 20.0)}
