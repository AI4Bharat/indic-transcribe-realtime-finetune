"""Strict audio decoding. Policy: libsndfile first; ffmpeg only for containers libsndfile cannot open, decoded at native
rate/channels (no resampling in ffmpeg: D-13 allows exactly one resample, done by libsoxr). Decode errors are fatal and
truncation is detected explicitly because libsndfile silently returns fewer frames for a truncated WAV."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@dataclass
class DecodedAudio:
    data: np.ndarray          # (frames, channels); int16 for <=16-bit PCM sources, else float32
    sample_rate: int
    channels: int
    container: str            # lower-case format name, e.g. wav / flac / ogg / mp3 / ffmpeg
    subtype: str              # e.g. PCM_16, FLOAT
    declared_frames: int | None
    notes: list[str] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return int(self.data.shape[0])


_INT_SUBTYPES = {"PCM_16", "PCM_U8", "PCM_S8"}


def _wav_truncated(path: Path) -> str | None:
    """Return a description if a RIFF/WAVE (or RF64-less) file declares more data than it contains."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
                return None
            pos = 12
            while pos + 8 <= size:
                f.seek(pos)
                cid, csz = struct.unpack("<4sI", f.read(8))
                if cid == b"data":
                    if csz in (0, 0xFFFFFFFF):
                        return None  # streaming writer: length unknown
                    if pos + 8 + csz > size:
                        return f"data chunk declares {csz} bytes but only {size - pos - 8} present"
                    return None
                pos += 8 + csz + (csz & 1)
    except OSError:
        return None
    return None


def decode_file(path: str | Path, allow_ffmpeg: bool = True) -> DecodedAudio:
    path = Path(path)
    if path.stat().st_size == 0:
        raise AudioError("audio_decode_failure", "zero_length_file")
    try:
        info = sf.info(str(path))
    except Exception as e:  # libsndfile cannot open it
        if allow_ffmpeg and shutil.which("ffmpeg") and shutil.which("ffprobe"):
            return _decode_ffmpeg(path, str(e))
        raise AudioError("audio_decode_failure", f"unreadable_audio: {str(e)[:120]}") from None
    trunc = _wav_truncated(path)
    if trunc:
        raise AudioError("audio_decode_failure", f"truncated: {trunc}")
    dtype = "int16" if info.subtype in _INT_SUBTYPES else "float32"
    try:
        data, sr = sf.read(str(path), dtype=dtype, always_2d=True)
    except Exception as e:
        raise AudioError("audio_decode_failure", f"decode_error: {str(e)[:120]}") from None
    if data.shape[0] == 0:
        raise AudioError("audio_decode_failure", "zero_length")
    if info.frames and data.shape[0] != info.frames:
        raise AudioError("audio_decode_failure", f"truncated: decoded {data.shape[0]} of {info.frames} frames")
    return DecodedAudio(data, int(sr), int(info.channels), info.format.lower(), info.subtype,
                        int(info.frames) if info.frames else None)


def _decode_ffmpeg(path: Path, why: str) -> DecodedAudio:
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            "stream=sample_rate,channels", "-of", "json", str(path)],
                           capture_output=True, timeout=60)
        streams = json.loads(p.stdout or b"{}").get("streams", [])
    except Exception as e:
        raise AudioError("audio_decode_failure", f"ffprobe_failed: {str(e)[:100]}") from None
    if len(streams) != 1:
        raise AudioError("audio_decode_failure", f"expected exactly one audio stream, found {len(streams)}")
    sr, ch = int(streams[0]["sample_rate"]), int(streams[0]["channels"])
    p = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                       capture_output=True, timeout=600)
    if p.returncode != 0 or p.stderr.strip():
        raise AudioError("audio_decode_failure", f"ffmpeg: {p.stderr.decode(errors='replace')[:120]}")
    raw = np.frombuffer(p.stdout, dtype="<f4")
    if raw.size == 0 or raw.size % ch:
        raise AudioError("audio_decode_failure", "ffmpeg_empty_or_ragged")
    return DecodedAudio(raw.reshape(-1, ch).copy(), sr, ch, "ffmpeg", "FLOAT", None, [f"ffmpeg_fallback: {why[:60]}"])
