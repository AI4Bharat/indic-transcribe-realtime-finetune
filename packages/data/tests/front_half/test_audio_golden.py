"""Audio golden tests: impulse, sweep, DC, antiphase stereo, sample rates/formats, truncated, zero-length."""
import hashlib

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import chirp

from indic_transcribe_data.audio import AudioError, canonicalize, decode_file

KW = dict(channel_policy="select_or_safe_downmix", channel_index=None, mean_min_corr=0.98, antiphase_corr=-0.8,
          min_sr=8000, max_sr=192000, seed=1)


def run(path, **over):
    kw = {**KW, **over}
    return canonicalize(decode_file(path), **kw)


def wav(tmp_path, name, x, sr, subtype="PCM_16", fmt=None):
    p = tmp_path / name
    sf.write(str(p), x, sr, subtype=subtype, **({"format": fmt} if fmt else {}))
    return p


def test_impulse_16k_is_bit_exact(tmp_path):
    x = np.zeros(16000, dtype=np.int16)
    x[8000] = 20000
    c = run(wav(tmp_path, "i.wav", x, 16000))
    assert c.pcm.dtype == np.int16 and np.array_equal(c.pcm, x)
    assert not c.resampled and not c.dithered and c.channel_policy == "mono_passthrough"


def test_impulse_resampled_localised_and_length(tmp_path):
    x = np.zeros(22050, dtype=np.float32)
    x[11025] = 0.5
    c = run(wav(tmp_path, "i.wav", x, 22050, "FLOAT"))
    assert abs(len(c.pcm) - 16000) <= 1
    assert abs(int(np.argmax(np.abs(c.pcm))) - 8000) <= 2        # the impulse stays where it was (linear phase)
    assert c.resampled and c.dithered


def test_sweep_no_alias_and_deterministic(tmp_path):
    sr = 44100
    t = np.arange(sr * 2) / sr
    x = 0.5 * chirp(t, 100, 2.0, 7000)
    p = wav(tmp_path, "s.wav", x.astype(np.float32), sr, "FLOAT")
    a, b = run(p), run(p)
    assert a.sha256 == b.sha256
    assert abs(len(a.pcm) - 32000) <= 1
    y = a.pcm.astype(np.float64) / 32768
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / 16000)
    assert spec[f < 7600].sum() > 50 * spec[f > 7900].sum()       # nothing folded above the passband
    assert 0.35 < np.abs(y).max() < 0.65                          # level preserved (no loudness change)


def test_dc_preserved(tmp_path):
    x = np.full(16000 * 2, 0.1, dtype=np.float32)
    c = run(wav(tmp_path, "d.wav", x, 16000, "FLOAT"))
    assert abs(c.pcm.mean() / 32768 - 0.1) < 2e-4
    c8 = run(wav(tmp_path, "d8.wav", np.full(8000, 0.1, dtype=np.float32), 8000, "FLOAT"))
    assert abs(c8.pcm[200:-200].mean() / 32768 - 0.1) < 2e-3


def _tone(sr=16000, secs=1.0, f=440.0, a=0.3):
    t = np.arange(int(sr * secs)) / sr
    return a * np.sin(2 * np.pi * f * t)


def test_antiphase_stereo_is_never_silently_cancelled(tmp_path):
    x = _tone()
    st = np.stack([x, -x], axis=1)
    p = wav(tmp_path, "a.wav", st, 16000)
    c = run(p)                                         # default policy: picks a channel, records it, does not cancel
    assert c.channel_policy == "single_channel" and np.abs(c.pcm).max() > 5000
    assert c.min_channel_corr < -0.99 and any("not_safely_averageable" in n for n in c.notes)
    with pytest.raises(AudioError) as e:
        run(p, channel_policy="mean_downmix")
    assert e.value.code == "audio_not_mono" and "antiphase" in e.value.detail
    with pytest.raises(AudioError):
        run(p, channel_policy="reject_multichannel")
    assert run(p, channel_policy="explicit_channel", channel_index=1).channel == 1


def test_identical_channels_mean_downmix(tmp_path):
    x = _tone()
    c = run(wav(tmp_path, "m.wav", np.stack([x, x], axis=1), 16000))
    assert c.channel_policy == "mean_downmix" and c.min_channel_corr > 0.999
    assert np.abs(c.pcm.astype(float) / 32768 - x).max() < 2e-4


@pytest.mark.parametrize("sr", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000])
@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"])
def test_rates_and_subtypes(tmp_path, sr, subtype):
    x = _tone(sr, 0.5, 1000.0)
    c = run(wav(tmp_path, "r.wav", x, sr, subtype))
    assert c.pcm.dtype == np.int16 and abs(len(c.pcm) - 8000) <= 1
    y = c.pcm.astype(float) / 32768
    spec = np.abs(np.fft.rfft(y[500:-500] * np.hanning(len(y) - 1000)))
    assert abs(np.fft.rfftfreq(len(y) - 1000, 1 / 16000)[spec.argmax()] - 1000) < 10


@pytest.mark.parametrize("fmt,subtype,ext", [("FLAC", "PCM_16", "flac"), ("OGG", "VORBIS", "ogg"), ("AIFF", "PCM_16", "aiff"),
                                              ("WAV", "PCM_U8", "wav"), ("WAV", "ULAW", "wav")])
def test_containers(tmp_path, fmt, subtype, ext):
    p = wav(tmp_path, f"c.{ext}", _tone(16000, 0.5), 16000, subtype, fmt)
    c = run(p)
    assert abs(len(c.pcm) - 8000) <= 2 and np.abs(c.pcm).max() > 3000


def test_truncated_wav_and_flac_are_decode_failures(tmp_path):
    x = _tone(16000, 2.0)
    for name, fmt in (("t.wav", "WAV"), ("t.flac", "FLAC")):
        p = wav(tmp_path, name, x, 16000, "PCM_16", fmt)
        data = p.read_bytes()
        p.write_bytes(data[: int(len(data) * 0.6)])
        with pytest.raises(AudioError) as e:
            decode_file(p)
        assert e.value.code == "audio_decode_failure", name


def test_zero_length_and_empty_file(tmp_path):
    p = wav(tmp_path, "z.wav", np.zeros(0, dtype=np.int16), 16000)
    with pytest.raises(AudioError) as e:
        decode_file(p)
    assert e.value.code == "audio_decode_failure"
    (tmp_path / "e.wav").write_bytes(b"")
    with pytest.raises(AudioError):
        decode_file(tmp_path / "e.wav")
    (tmp_path / "g.wav").write_bytes(b"not audio at all" * 10)
    with pytest.raises(AudioError):
        decode_file(tmp_path / "g.wav")


def test_nan_inf_and_all_zero(tmp_path):
    x = _tone().astype(np.float32)
    x[100] = np.nan
    with pytest.raises(AudioError) as e:
        run(wav(tmp_path, "n.wav", x, 16000, "FLOAT"))
    assert e.value.code == "audio_nonfinite"
    x[100] = np.inf
    with pytest.raises(AudioError) as e:
        run(wav(tmp_path, "i.wav", x, 16000, "FLOAT"))
    assert e.value.code == "audio_nonfinite"
    with pytest.raises(AudioError) as e:
        run(wav(tmp_path, "z.wav", np.zeros(16000, dtype=np.int16), 16000))
    assert e.value.code == "audio_zero"


def test_source_rate_bounds(tmp_path):
    with pytest.raises(AudioError) as e:
        run(wav(tmp_path, "lo.wav", _tone(4000, 1.0), 4000))
    assert e.value.code == "audio_wrong_sample_rate"


def test_canonical_pcm_hash_is_pcm_not_container(tmp_path):
    x = (_tone() * 32767).astype(np.int16)
    a = run(wav(tmp_path, "a.wav", x, 16000, "PCM_16", "WAV"))
    b = run(wav(tmp_path, "a.flac", x, 16000, "PCM_16", "FLAC"))
    assert a.sha256 == b.sha256 == hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()
