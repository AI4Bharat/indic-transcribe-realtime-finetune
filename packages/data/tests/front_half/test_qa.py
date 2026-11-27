"""T0/T1 QA thresholds (D-3, D-14, D-15) at their boundaries, advisory vs decision-bearing, budgets, health."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy import signal as ss

from indic_transcribe_contracts import validate
from indic_transcribe_data.audio import signal as sg
from indic_transcribe_data.qa.health import health_score
from indic_transcribe_data.runner import run_pipeline
from indic_transcribe_data.testing.synth import synth_speechlike, write_wav

from .conftest import HI

SR = 16000
quiet = lambda m: None


def pcm_of(x):
    return np.clip(np.rint(np.asarray(x) * 32768), -32768, 32767).astype(np.int16)


def test_clip_fraction_thresholds_d3():
    n = 100_000
    base = np.zeros(n)
    base[:] = 0.2 * np.sin(2 * np.pi * 200 * np.arange(n) / SR)
    # isolated full-scale samples (not a run): fraction counts, runs do not
    for k, expect in ((9, False), (10, True), (500, True)):      # 9/1e5 = 0.009% < 0.01% ; 10 = 0.01%
        x = base.copy()
        x[np.arange(k) * 150 + 40] = 32767 / 32768
        c = sg.clipping(sg.to_float(pcm_of(x)), 0.999, 0.98)
        assert (c["hard_clip_fraction"] >= 1e-4) == expect, k
        assert c["max_clip_run"] <= 1                              # isolated samples never form a run
    x = base.copy()
    x[np.arange(500) * 150 + 40] = 32767 / 32768
    assert sg.clipping(sg.to_float(pcm_of(x)), 0.999, 0.98)["hard_clip_fraction"] == pytest.approx(0.005)


def test_clip_runs_and_frames():
    n = 32000
    x = 0.2 * np.sin(2 * np.pi * 200 * np.arange(n) / SR)
    x[1000:1012] = 0.99                                  # a flat 12-sample plateau
    c = sg.clipping(x, 0.999, 0.98)
    assert c["max_clip_run"] >= 11 and c["clip_frame_fraction"] > 0
    loud = np.clip(2.5 * np.sin(2 * np.pi * 150 * np.arange(n) / SR), -1, 1)   # sustained clipping
    c2 = sg.clipping(sg.to_float(pcm_of(loud)), 0.999, 0.98)
    assert c2["hard_clip_fraction"] > 0.2 and c2["max_clip_run"] >= 10 and c2["clip_frame_fraction"] > 0.9
    ok = 0.98 * np.sin(2 * np.pi * 150 * np.arange(n) / SR)    # loud but not clipped: no flat runs
    assert sg.clipping(ok, 0.999, 0.98)["max_clip_run"] < 10


def test_level_dc_lufs_bits():
    t = np.arange(SR * 4) / SR
    x = 0.1 * np.sin(2 * np.pi * 1000 * t)                      # -20 dBFS peak sine
    st = sg.level_stats(x)
    assert st["peak_dbfs"] == pytest.approx(-20.0, abs=0.05) and st["rms_dbfs"] == pytest.approx(-23.0, abs=0.1)
    assert sg.lufs(x)["lufs"] == pytest.approx(-23.0, abs=0.5)   # a 1 kHz sine reads about its RMS level in LUFS
    assert sg.lufs(x[: SR // 4])["lufs"] is None                 # < 0.4 s
    assert sg.lufs(x[: SR * 2])["lufs_low_confidence"] is True   # < 3 s
    assert sg.level_stats(x + 0.05)["dc_offset"] == pytest.approx(0.05, abs=1e-4)
    p = pcm_of(0.3 * np.sin(2 * np.pi * 300 * t))
    assert sg.effective_bits(p) > 12
    assert sg.effective_bits((p // 256) * 256) == pytest.approx(8.0, abs=0.01)   # an 8-bit source stored as 16-bit


def test_vad_speech_ratio_and_edge_silence():
    rng = np.random.default_rng(1)
    s = synth_speechlike(4.0, rng)                              # has 0.25 s of silence at each end
    sp = sg.speech_stats(pcm_of(s), "webrtcvad", 2)
    assert sp["speech_ratio"] > 0.7 and 0.1 < sp["leading_silence_sec"] < 0.5 and 0.1 < sp["trailing_silence_sec"] < 0.6
    padded = np.concatenate([np.zeros(SR * 3), s, np.zeros(SR * 3)]) + rng.normal(0, 0.0015, SR * 10)
    sp2 = sg.speech_stats(pcm_of(padded), "webrtcvad", 2)
    assert sp2["leading_silence_sec"] > 2.5 and sp2["speech_ratio"] < 0.5
    noise = pcm_of(rng.normal(0, 0.002, SR * 3))
    assert sg.speech_stats(noise, "webrtcvad", 2)["speech_ratio"] < 0.05
    e1, e2 = sg.speech_stats(pcm_of(s), "energy", 2), sg.speech_stats(noise, "energy", 2)
    assert e1["speech_ratio"] > 0.6                                # energy fallback agrees on clear cases


def test_bandwidth_detects_upsampled_8k():
    rng = np.random.default_rng(2)
    s8 = synth_speechlike(4.0, rng, sr=8000)
    up = sg.to_float(pcm_of(__import__("soxr").resample(s8, 8000, SR, quality="VHQ")))
    wide = synth_speechlike(4.0, rng, sr=SR)
    wide = wide + rng.normal(0, 0.01, wide.shape[0])             # broadband noise floor: genuine wideband
    b_up, b_w = sg.bandwidth(up, None), sg.bandwidth(wide, None)
    assert b_up["upsampled_telephony"] and b_up["bandwidth_hz"] < 4300
    assert not b_w["upsampled_telephony"] and b_w["bandwidth_hz"] > 7000


def test_wada_style_snr_is_monotonic():
    rng = np.random.default_rng(3)
    speech = synth_speechlike(6.0, rng)
    out = []
    for snr in (35, 20, 10, 0):
        noise = rng.normal(0, 1, speech.shape[0])
        noise *= np.sqrt(np.mean(speech ** 2)) / np.sqrt(np.mean(noise ** 2)) * 10 ** (-snr / 20)
        out.append(sg.wada_snr(speech + noise))
    assert out == sorted(out, reverse=True) and out[0] - out[-1] > 8
    assert sg.wada_snr(speech[:100]) is None and sg.wada_snr(np.zeros(SR)) is None


def test_health_score_is_advisory_and_capped():
    ok = [{"check_id": "audio.decode", "tier": "T1", "status": "pass", "learned": False},
          {"check_id": "text.script_purity", "tier": "T0", "status": "pass", "learned": False}]
    assert health_score(ok) == 100.0
    rev = ok + [{"check_id": "rate.chars_per_sec", "tier": "T1", "status": "review", "learned": False, "reason_code": "rate_review"}]
    assert health_score(rev) <= 84.0
    bad = ok + [{"check_id": "audio.clipping_hard", "tier": "T1", "status": "fail", "learned": False, "reason_code": "hard_clipping_quarantine"}]
    assert health_score(bad) <= 49.0


# ------------------------------------------------------------------------ pipeline-level decisions
def _run(corpus, tmp_path, **kw):
    run_pipeline(corpus.recipe(hard_fail_policy="quarantine", **kw), tmp_path / "r", log=quiet)
    rows = {}
    for f in ("canonical", "quarantine"):
        for r in pq.read_table(tmp_path / f"r/final/{f}.parquet").to_pylist():
            rows[json.loads(r["row_json"])["source"]["source_record_id"]] = r
    return rows, json.loads((tmp_path / "r/final/FINAL.json").read_text())


def test_decisions_warn_vs_quarantine(tmp_path, corpus):
    rng = np.random.default_rng(4)
    sine = lambda secs=3.0, a=0.3: a * np.sin(2 * np.pi * 220 * np.arange(int(SR * secs)) / SR)

    def w(x):
        return lambda p: write_wav(p, x, SR)

    clean = synth_speechlike(3.0, rng)
    warn = clean.copy()
    warn[np.arange(6) * 400 + 1000] = 1.0                          # 6/48000 = 0.0125% -> warn
    heavy = np.clip(clean * 8, -1, 1)                              # sustained clipping -> quarantine
    plateau = clean.copy()
    plateau[2000:2020] = 0.99                                      # one 20-sample flat run
    corpus.add("hi", HI, rid="clean", wav=w(clean))
    corpus.add("hi", HI, rid="warn", wav=w(warn))
    corpus.add("hi", HI, rid="heavy", wav=w(heavy))
    corpus.add("hi", HI, rid="plateau", wav=w(plateau))
    corpus.add("hi", "आज मौसम.", rid="short", dur=1.0)                     # < 2 s soft minimum -> warn
    rows, final = _run(corpus, tmp_path)
    import hashlib
    key = lambda rid: "srec-" + hashlib.sha256(f"s_hi:{rid}".encode()).hexdigest()[:20]
    get = lambda rid: rows[key(rid)]
    assert get("clean")["decision"] == "pass" and get("clean")["reason_codes"] == []
    assert get("warn")["decision"] == "warn" and "hard_clipping_warn" in get("warn")["reason_codes"]
    assert get("heavy")["decision"] == "quarantine" and "hard_clipping_quarantine" in get("heavy")["reason_codes"]
    assert get("plateau")["decision"] == "quarantine" and "clipping_run_fail" in get("plateau")["reason_codes"]
    assert get("short")["decision"] == "warn" and "duration_below_soft_min" in get("short")["reason_codes"]
    assert final["quarantine_reason_counts"]["clipping_run_fail"] >= 1
    b = final["warning_budgets"]["hi|native|s_hi"]
    assert b["rows"] == 5 and b["clipping"]["flagged"] == 3 and b["clipping"]["exceeded"] is True
    assert final["health"]["advisory_only"] is True


def test_sidecars_validate_and_learned_checks_never_fail(tmp_path, corpus):
    corpus.add("hi", HI, rid="a")
    corpus.add("hi", HI, rid="b", sr=8000)
    run_pipeline(corpus.recipe(), tmp_path / "r", log=quiet)
    for r in pq.read_table(tmp_path / "r/final/qa_sidecar.parquet").to_pylist():
        doc = json.loads(r["sidecar_json"])
        assert validate("qa_sidecar", doc) == []
        assert all(not (c["learned"] and c["status"] == "fail") for c in doc["checks"])
        assert doc["health_score"]["advisory_only"] is True
        ids = {c["check_id"] for c in doc["checks"]}
        assert {"audio.decode", "audio.sample_rate", "audio.bit_depth", "audio.channels", "audio.nonfinite_or_zero",
                "audio.duration", "audio.clipping_hard", "signal.peak_dbfs", "signal.rms_active_dbfs", "signal.lufs",
                "signal.dc_offset", "quality.snr_wada", "speech.vad_ratio", "speech.boundary_silence", "audio.bandwidth",
                "rate.chars_per_sec", "rate.words_per_sec", "rate.tokens_per_sec", "text.script_purity",
                "tokenizer.unk_rate"} <= ids


def test_rate_bands_warn_and_review_never_reject(tmp_path, corpus):
    corpus.add("hi", HI, rid="ok", dur=3.0)
    corpus.add("hi", "आज मौसम बहुत अच्छा है और हम बाजार जा रहे हैं " * 5 + "कल भी.", rid="fast", dur=3.0)   # far too many chars/s
    corpus.add("hi", HI, rid="slow", dur=40.0 - 0.01)               # 40 s clip for ~20 chars -> below review band
    rows, final = _run(corpus, tmp_path)
    import hashlib
    key = lambda rid: "srec-" + hashlib.sha256(f"s_hi:{rid}".encode()).hexdigest()[:20]
    assert "rate_review" in rows[key("fast")]["reason_codes"] and rows[key("fast")]["decision"] == "review"
    assert rows[key("ok")]["reason_codes"] == []
    for r in rows.values():
        assert r["decision"] != "fail"                            # D-14: never reject by rate
