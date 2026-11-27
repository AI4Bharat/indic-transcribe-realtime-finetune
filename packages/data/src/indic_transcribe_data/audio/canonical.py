"""Canonicalisation to 16 kHz mono s16 FLAC: decode once, explicit channel policy, resample once (libsoxr VHQ), TPDF
dither only where float is converted to s16, lossless encode. Never loudness-normalises, never repairs, never declips."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from ..util import atomic_write_bytes, item_seed
from .decode import AudioError, DecodedAudio

TARGET_SR = 16000
_FRAME = 320  # 20 ms at 16 kHz


@dataclass
class CanonicalAudio:
    pcm: np.ndarray                 # int16, mono
    channel_policy: str             # mono_passthrough | single_channel | mean_downmix | explicit_channel
    channel: int
    source_channels: int
    min_channel_corr: float | None
    resampled: bool
    dithered: bool
    notes: list[str] = field(default_factory=list)
    predither_sha256: str = ""      # stable hash of the audio BEFORE dither (see canonicalize); dither seed derives from it

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.pcm.astype("<i2").tobytes()).hexdigest()


def _to_float(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float64) / 32768.0 if x.dtype == np.int16 else x.astype(np.float64)


def _channel_corr(x: np.ndarray) -> float:
    """Minimum pairwise Pearson correlation between channels (0 if a channel is silent)."""
    m = 1.0
    for i in range(x.shape[1]):
        for j in range(i + 1, x.shape[1]):
            a, b = x[:, i] - x[:, i].mean(), x[:, j] - x[:, j].mean()
            na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
            c = 0.0 if na == 0 or nb == 0 else float((a * b).sum() / (na * nb))
            m = min(m, c)
    return m


def _best_channel(x: np.ndarray) -> int:
    scores = []
    for c in range(x.shape[1]):
        n = x.shape[0] // _FRAME
        fr = x[: n * _FRAME, c].reshape(n, _FRAME) if n else x[:, c][None, :]
        rms = np.sqrt((fr ** 2).mean(axis=1))
        active = float((rms > 10 ** (-50 / 20)).mean())
        scores.append((round(active, 6), round(float(np.sqrt((x[:, c] ** 2).mean())), 9)))
    return int(max(range(len(scores)), key=lambda i: (scores[i], -i)))


def canonicalize(dec: DecodedAudio, *, channel_policy: str, channel_index: int | None, mean_min_corr: float,
                 antiphase_corr: float, min_sr: int, max_sr: int, seed: int) -> CanonicalAudio:
    """``seed`` is the GLOBAL run seed. The TPDF dither stream is seeded from (seed, hash of the immutable pre-dither audio),
    never from an item/record id, so identical decoded audio gives identical canonical PCM wherever it appears."""
    if not (min_sr <= dec.sample_rate <= max_sr):
        raise AudioError("audio_wrong_sample_rate", f"source_sample_rate_out_of_range:{dec.sample_rate}")
    x = dec.data
    if x.dtype.kind == "f" and not np.isfinite(x).all():
        raise AudioError("audio_nonfinite", "NaN or Inf in decoded samples")
    if not np.any(x):
        raise AudioError("audio_zero", "all samples are zero")
    notes: list[str] = []
    corr = None
    ch = dec.channels
    exact_int = x.dtype == np.int16
    if ch == 1:
        mono, cpol, cidx = x[:, 0], "mono_passthrough", 0
    else:
        xf = _to_float(x)
        corr = _channel_corr(xf)
        if channel_policy == "reject_multichannel":
            raise AudioError("audio_not_mono", f"multichannel_source:{ch}ch policy=reject_multichannel")
        if channel_policy == "explicit_channel":
            if channel_index is None or channel_index >= ch:
                raise AudioError("audio_not_mono", f"explicit channel {channel_index} not in {ch}ch source")
            mono, cpol, cidx = x[:, channel_index], "explicit_channel", channel_index
        elif channel_policy == "mean_downmix":
            if corr < antiphase_corr:
                raise AudioError("audio_not_mono", f"antiphase_downmix_refused: corr={corr:.3f}")
            mono, cpol, cidx, exact_int = xf.mean(axis=1), "mean_downmix", 0, False
        else:  # select_or_safe_downmix
            if corr >= mean_min_corr:
                mono, cpol, cidx, exact_int = xf.mean(axis=1), "mean_downmix", 0, False
            else:
                cidx = _best_channel(xf)
                mono, cpol = x[:, cidx], "single_channel"
                notes.append(f"channels_not_safely_averageable:corr={corr:.3f};selected={cidx}")
    resampled = dec.sample_rate != TARGET_SR
    if exact_int and not resampled:
        pcm, dithered = np.ascontiguousarray(mono, dtype=np.int16), False
        pre = "i16:" + hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
    else:
        f = _to_float(mono.reshape(-1, 1))[:, 0] if mono.dtype != np.float64 else mono
        if resampled:
            f = soxr.resample(f.astype(np.float32), dec.sample_rate, TARGET_SR, quality="VHQ").astype(np.float64)
        pre = "f64:" + hashlib.sha256(np.ascontiguousarray(f, dtype="<f8").tobytes()).hexdigest()
        rng = np.random.Generator(np.random.PCG64(item_seed(seed, "audio-dither", pre)))
        tpdf = rng.random(f.shape[0]) - rng.random(f.shape[0])  # triangular, +-1 LSB
        pcm = np.clip(np.rint(f * 32768.0 + tpdf), -32768, 32767).astype(np.int16)
        dithered = True
    return CanonicalAudio(pcm, cpol, cidx, ch, corr, resampled, dithered, notes, pre)


def write_flac(path: str | Path, pcm: np.ndarray) -> None:
    import io
    buf = io.BytesIO()
    sf.write(buf, pcm, TARGET_SR, format="FLAC", subtype="PCM_16")
    atomic_write_bytes(path, buf.getvalue())
