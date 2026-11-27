"""T0/T1 deterministic QA for one row: builds the `itdb.qa/v1.0` checks, flat measurements, advisory flags and reason codes.

Statuses: pass / warn / review / fail / skip. A check may only be warn/review/fail if it carries a registered reason code
(contract rule). Measurements whose thresholds exist in the QA catalogue but have NO registered reason code yet are
recorded as `pass` with `detail="ADVISORY ..."` and a flag in `advisory_flags`; flags count toward the per-stratum
warning budgets and the advisory health score but never change the decision. Proposed code names live in
`PROPOSED_CODES`. Contracts >= 1.0.2 defines a registry code for each, but a flag becomes a decision ONLY when the recipe lists it in
`qa.decisions.enabled` (default: none; thresholds are uncalibrated, VAD-derived ones need a per-language/domain audit first).
The mere existence of a code in a newer contracts package never promotes a flag.
"""
from __future__ import annotations

import numpy as np

from indic_transcribe_contracts.reason_codes import REASON_CODES

from ..audio import signal as sg
from ..config.recipe import QACfg

# flag -> (proposed reason code, budget bucket, severity if promoted is whatever the registry says)
PROPOSED_CODES = {
    "peak_hot": ("audio_peak_warn", "audio_quality_any"),
    "peak_low": ("audio_peak_warn", "audio_quality_any"),
    "peak_very_low": ("audio_level_review", "audio_quality_any"),
    "rms_active_out_of_band": ("audio_level_warn", "audio_quality_any"),
    "rms_active_very_out_of_band": ("audio_level_review", "audio_quality_any"),
    "lufs_out_of_band": ("audio_level_warn", "audio_quality_any"),
    "lufs_very_out_of_band": ("audio_level_review", "audio_quality_any"),
    "dc_offset_warn": ("dc_offset_warn", "audio_quality_any"),
    "dc_offset_bad": ("dc_offset_quarantine", "audio_quality_any"),
    "snr_low": ("snr_low_warn", "low_snr"),
    "speech_ratio_low": ("speech_ratio_low_warn", "low_speech_ratio"),
    "speech_ratio_very_low": ("speech_ratio_low_quarantine", "low_speech_ratio"),
    "boundary_silence_long": ("boundary_silence_warn", "boundary_silence"),
    "boundary_silence_very_long": ("boundary_silence_quarantine", "boundary_silence"),
    "bandwidth_narrow": ("bandwidth_narrow_warn", "audio_quality_any"),
    "upsampled_telephony": ("upsampled_telephony_warn", "audio_quality_any"),
    "source_rate_below_16k": ("source_rate_warn", "audio_quality_any"),
    "low_effective_bit_depth": ("bit_depth_warn", "audio_quality_any"),
    "channels_not_averageable": ("channel_policy_review", "audio_quality_any"),
}
# registry-code -> budget bucket (contracts >= 1.0.2 defines every proposed code)
CODE_BUCKET = {**{code: bucket for code, bucket in PROPOSED_CODES.values()},"hard_clipping_warn": "clipping", "hard_clipping_quarantine": "clipping", "clipping_run_fail": "clipping",
               "rate_warn": "text_rate", "rate_review": "text_rate", "script_purity_warn": "script_purity",
               "script_purity_quarantine": "script_purity", "unexpected_script_run": "script_purity",
               "duration_below_soft_min": "audio_quality_any", "duration_outside_ideal": "audio_quality_any",
               "duration_above_hard_max": "audio_quality_any"}


class Collector:
    def __init__(self, enabled: frozenset[str] = frozenset()):
        self.enabled = enabled   # flags allowed to carry a decision (recipe qa.decisions.enabled); all others advisory
        self.checks: list[dict] = []
        self.codes: dict[str, str] = {}
        self.advisory: list[str] = []

    def add(self, cid, tier, status="pass", value=None, threshold=None, code=None, detail=None):
        c = {"check_id": cid, "tier": tier, "status": status, "learned": False}
        if value is not None:
            c["value"] = value if isinstance(value, (str, bool)) else float(value)
        if threshold is not None:
            c["threshold"] = threshold if isinstance(threshold, str) else float(threshold)
        if code:
            c["reason_code"] = code
            self.codes[code] = detail or ""
        if detail:
            c["detail"] = detail
        self.checks.append(c)

    def flag(self, cid, tier, flag, value, threshold, detail):
        """Advisory measurement outside a catalogue band."""
        prop = PROPOSED_CODES[flag][0]
        if flag in self.enabled and prop in REASON_CODES:    # explicit, versioned opt-in only (qa.decisions.enabled)
            sev = REASON_CODES[prop]["severity"]
            self.add(cid, tier, {"warn": "warn", "review": "review"}.get(sev, "fail"), value, threshold, prop, detail)
        else:
            self.add(cid, tier, "pass", value, threshold, None, f"ADVISORY {flag}: {detail}")
            self.advisory.append(flag)


def _band(v, lo_hi):
    return v < lo_hi[0] or v > lo_hi[1]


def run_qa(rec: dict, pcm: np.ndarray, q: QACfg, vad_backend: str, vad_aggr: int) -> dict:
    col = Collector(frozenset(q.decisions.enabled))
    lang, mode = rec["lang"], rec["mode"]
    a = rec["audio"]
    ex = rec.get("audio_extra", {})
    tm = rec.get("text_metrics", {})
    dur = pcm.shape[0] / sg.SR
    x = sg.to_float(pcm)
    m: dict = {"duration": dur}

    # ---------------- T0 (manifest / text / tokenizer)
    col.add("manifest.mode_tuple", "T0", "pass", mode)
    col.add("text.nfc_unicode", "T0", "pass")
    col.add("text.banned_tokens", "T0", "pass")
    col.add("text.native_digits", "T0", "pass", detail="no Nd characters in native targets" if mode == "native" else "not applicable")
    pur = tm.get("script_purity", 1.0)
    pc = [c for c in rec["quality"]["reason_codes"] if c in ("script_purity_warn", "script_purity_quarantine", "unexpected_script_run")]
    if pc:
        for c in pc:
            col.add("text.script_purity" if c != "unexpected_script_run" else "text.unexpected_script_run", "T0",
                    "warn" if c == "script_purity_warn" else "fail", pur, 0.99 if c == "script_purity_warn" else 0.95, c,
                    rec.get("notes", {}).get(c) or None)
    else:
        col.add("text.script_purity", "T0", "pass", pur, 0.99)
    if tm.get("join_blocked"):
        col.add("tokenizer.unk_rate", "T0", "skip", detail="ZWJ/ZWNJ not representable; row quarantined, see text.join_controls")
    else:
        col.add("tokenizer.unk_rate", "T0", "pass", tm.get("n_unk", 0), 0.0)
    m.update(script_purity=pur, n_unk=tm.get("n_unk", 0), n_tokens=tm.get("n_tokens", 0))
    for c in ("native_source_digit_review", "rupee_sign_review"):
        if c in rec["quality"]["reason_codes"]:
            col.add("text.source_digits", "T0", "review", None, None, c, rec.get("notes", {}).get(c))
    from ..text.processor import ROW_TEXT_CODES
    from ..text.realtime_processor import REALTIME_TEXT_CODES
    for c in ROW_TEXT_CODES + tuple(x for x in REALTIME_TEXT_CODES if x not in ROW_TEXT_CODES):   # row-level text hard-fails quarantined by the default policy: record code + detail in the sidecar
        if c in rec["quality"]["reason_codes"]:
            col.add(f"text.{c}", "T0", "fail", None, None, c, rec.get("notes", {}).get(c) or "row quarantined for a text problem")
    if "ctc_infeasible_warn" in rec["quality"]["reason_codes"]:
        col.add("text.ctc_infeasible_warn", "T0", "warn", None, None, "ctc_infeasible_warn", rec.get("notes", {}).get("ctc_infeasible_warn"))
    if tm.get("join_blocked"):   # ZWJ/ZWNJ the tokenizer cannot encode: row quarantined, text untouched
        from ..text.processor import JOIN_QUARANTINE_CODE
        col.add("text.join_controls", "T0", "fail", tm.get("join_controls"), 0.0, JOIN_QUARANTINE_CODE,
                rec.get("notes", {}).get(JOIN_QUARANTINE_CODE))

    # ---------------- T1 audio structure
    col.add("audio.decode", "T1", "pass")
    col.add("audio.nonfinite_or_zero", "T1", "pass")
    col.add("audio.sample_rate", "T1", "pass", a["sample_rate"], 16000)
    osr = a["original_sample_rate"]
    m["original_sample_rate"] = osr
    if osr < 16000:
        col.flag("audio.source_sample_rate", "T1", "source_rate_below_16k", osr, 16000, f"source {osr} Hz < 16 kHz (upsampled once with soxr VHQ)")
    bits = sg.effective_bits(pcm)
    m["effective_bits"] = bits
    if bits <= 8.0:
        col.flag("audio.bit_depth", "T1", "low_effective_bit_depth", bits, 8.0, f"effective bits {bits:.1f}")
    else:
        col.add("audio.bit_depth", "T1", "pass", bits, 8.0)
    n_ch = ex.get("source_channels", 1)
    corr = ex.get("min_channel_corr")
    m["source_channels"], m["channel_corr"] = n_ch, corr
    if a["channel_policy"] == "single_channel" and n_ch > 1:
        col.flag("audio.channels", "T1", "channels_not_averageable", n_ch, 1, f"channels not safely averageable (corr {corr:.3f}); channel {a['channel']} selected")
    else:
        col.add("audio.channels", "T1", "pass", n_ch, 1, detail=a["channel_policy"])
    codes = rec["quality"]["reason_codes"]
    if "duration_above_hard_max" in codes:
        col.add("audio.duration", "T1", "fail", dur, 30.0, "duration_above_hard_max")
    elif "duration_below_soft_min" in codes:
        col.add("audio.duration", "T1", "warn", dur, 2.0, "duration_below_soft_min")
    elif q.warn_outside_ideal_duration and not (8.0 <= dur <= 22.0):
        col.add("audio.duration", "T1", "warn", dur, 8.0, "duration_outside_ideal", f"{dur:.2f}s outside 8-22 s")
    else:
        col.add("audio.duration", "T1", "pass", dur, 2.0)

    # ---------------- clipping (D-3)
    cl = sg.clipping(x, q.hard_clip_amplitude, q.near_clip_amplitude)
    m.update(cl)
    hf = cl["hard_clip_fraction"]
    if hf >= q.clip_quarantine_fraction:
        col.add("audio.clipping_hard", "T1", "fail", hf, q.clip_quarantine_fraction, "hard_clipping_quarantine", f"{hf:.4%} samples >= {q.hard_clip_amplitude}")
    elif hf >= q.clip_warn_fraction:
        col.add("audio.clipping_hard", "T1", "warn", hf, q.clip_warn_fraction, "hard_clipping_warn", f"{hf:.4%} samples >= {q.hard_clip_amplitude}")
    else:
        col.add("audio.clipping_hard", "T1", "pass", hf, q.clip_warn_fraction)
    if cl["max_clip_run"] >= q.clip_fail_run_samples or cl["clip_frame_fraction"] >= q.clip_fail_frame_fraction:
        col.add("audio.clipping_runs", "T1", "fail", cl["max_clip_run"], q.clip_fail_run_samples, "clipping_run_fail",
                f"run {cl['max_clip_run']} samples; affected frames {cl['clip_frame_fraction']:.2%}")
    else:
        col.add("audio.clipping_runs", "T1", "pass", cl["max_clip_run"], q.clip_fail_run_samples)
    col.add("audio.clipping_soft", "T1", "skip", detail="soft-clipping detector report-only until validated on synthetic data (D-3)")

    # ---------------- levels
    st = sg.level_stats(x)
    m.update(st)
    if st["peak_dbfs"] < q.peak_bad_lo_dbfs:
        col.flag("signal.peak_dbfs", "T1", "peak_very_low", st["peak_dbfs"], q.peak_bad_lo_dbfs, "peak below -40 dBFS")
    elif st["peak_dbfs"] < q.peak_warn_lo_dbfs:
        col.flag("signal.peak_dbfs", "T1", "peak_low", st["peak_dbfs"], q.peak_warn_lo_dbfs, "peak below -25 dBFS")
    elif st["peak_dbfs"] > q.peak_warn_hi_dbfs:
        col.flag("signal.peak_dbfs", "T1", "peak_hot", st["peak_dbfs"], q.peak_warn_hi_dbfs, "peak above -0.1 dBFS")
    else:
        col.add("signal.peak_dbfs", "T1", "pass", st["peak_dbfs"])
    adc = abs(st["dc_offset"])
    if adc > q.dc_bad:
        col.flag("signal.dc_offset", "T1", "dc_offset_bad", adc, q.dc_bad, "|mean| > 0.03")
    elif adc > q.dc_warn or st["dc_to_rms_db"] > -25.0:
        col.flag("signal.dc_offset", "T1", "dc_offset_warn", adc, q.dc_warn, f"|mean| {adc:.4f}; DC/RMS {st['dc_to_rms_db']:.1f} dB")
    else:
        col.add("signal.dc_offset", "T1", "pass", adc, q.dc_warn)

    # ---------------- speech / silence
    sp = sg.speech_stats(pcm, vad_backend, vad_aggr)
    flags, fl = sp.pop("_flags"), sp.pop("_fl")
    m.update(sp)
    mask = sg.active_mask(x, flags, fl) if flags.size else np.zeros(x.shape[0], bool)
    arms = sg.active_rms_dbfs(x, mask)
    m["active_rms_dbfs"] = arms
    if arms is None:
        col.add("signal.rms_active_dbfs", "T1", "skip", detail="no VAD-active frames")
    elif _band(arms, q.rms_active_bad):
        col.flag("signal.rms_active_dbfs", "T1", "rms_active_very_out_of_band", arms, q.rms_active_bad[0], f"active RMS {arms:.1f} dBFS outside {q.rms_active_bad}")
    elif _band(arms, q.rms_active_warn):
        col.flag("signal.rms_active_dbfs", "T1", "rms_active_out_of_band", arms, q.rms_active_warn[0], f"active RMS {arms:.1f} dBFS outside {q.rms_active_warn}")
    else:
        col.add("signal.rms_active_dbfs", "T1", "pass", arms)
    lf = sg.lufs(x)
    m.update(lf)
    if lf["lufs"] is None:
        col.add("signal.lufs", "T1", "skip", detail="clip shorter than 0.4 s or silent (BS.1770 gating block)")
    elif _band(lf["lufs"], q.lufs_bad):
        col.flag("signal.lufs", "T1", "lufs_very_out_of_band", lf["lufs"], q.lufs_bad[0], f"{lf['lufs']:.1f} LUFS outside {q.lufs_bad}")
    elif _band(lf["lufs"], q.lufs_warn):
        col.flag("signal.lufs", "T1", "lufs_out_of_band", lf["lufs"], q.lufs_warn[0], f"{lf['lufs']:.1f} LUFS outside {q.lufs_warn}")
    else:
        col.add("signal.lufs", "T1", "pass", lf["lufs"], detail="low_confidence (<3 s)" if lf["lufs_low_confidence"] else None)
    sr_ = sp["speech_ratio"]
    if sr_ < q.speech_ratio_bad or sp["speech_sec"] < 0.30:
        col.flag("speech.vad_ratio", "T1", "speech_ratio_very_low", sr_, q.speech_ratio_bad, f"speech ratio {sr_:.2f}, active {sp['speech_sec']:.2f}s")
    elif sr_ < q.speech_ratio_warn:
        col.flag("speech.vad_ratio", "T1", "speech_ratio_low", sr_, q.speech_ratio_warn, f"speech ratio {sr_:.2f}")
    else:
        col.add("speech.vad_ratio", "T1", "pass", sr_, q.speech_ratio_warn)
    edge = max(sp["leading_silence_sec"], sp["trailing_silence_sec"])
    frac_edge = edge / dur
    if edge > q.silence_edge_bad_sec or frac_edge > 0.40:
        col.flag("speech.boundary_silence", "T1", "boundary_silence_very_long", edge, q.silence_edge_bad_sec, f"edge silence {edge:.2f}s ({frac_edge:.0%})")
    elif edge > q.silence_edge_warn_sec or frac_edge > 0.20:
        col.flag("speech.boundary_silence", "T1", "boundary_silence_long", edge, q.silence_edge_warn_sec, f"edge silence {edge:.2f}s ({frac_edge:.0%})")
    else:
        col.add("speech.boundary_silence", "T1", "pass", edge, q.silence_edge_warn_sec)

    # ---------------- SNR (WADA-style, advisory only: D-4/D-21), bandwidth
    snr = sg.wada_snr(x)
    m["snr_wada_db"] = snr
    if snr is None:
        col.add("quality.snr_wada", "T1", "skip", detail="clip shorter than 0.5 s or silent")
    elif snr < q.snr_warn_db:
        col.flag("quality.snr_wada", "T1", "snr_low", snr, q.snr_warn_db, f"WADA-style SNR {snr:.1f} dB (never rejects)")
    else:
        col.add("quality.snr_wada", "T1", "pass", snr, q.snr_warn_db)
    bw = sg.bandwidth(x, mask)
    m.update(bandwidth_hz=bw["bandwidth_hz"], hi_lo_db=bw["hi_lo_db"], cliff_db=bw["cliff_db"])
    if bw["bandwidth_hz"] is None:
        col.add("audio.bandwidth", "T1", "skip", detail="too short for spectral estimate")
    elif bw["upsampled_telephony"]:
        col.flag("audio.bandwidth", "T1", "upsampled_telephony", bw["bandwidth_hz"], q.bandwidth_warn_hz,
                 f"hi/lo {bw['hi_lo_db']:.0f} dB, cliff {bw['cliff_db']:.0f} dB: upsampled narrowband audio")
    elif bw["bandwidth_hz"] < q.bandwidth_warn_hz:
        col.flag("audio.bandwidth", "T1", "bandwidth_narrow", bw["bandwidth_hz"], q.bandwidth_warn_hz, f"effective bandwidth {bw['bandwidth_hz']:.0f} Hz")
    else:
        col.add("audio.bandwidth", "T1", "pass", bw["bandwidth_hz"], q.bandwidth_warn_hz)

    # ---------------- rates (D-14): warn/review only, never reject
    from ..text.checks import graphemes
    text = rec["text"]["canonical"]
    act = sp["speech_sec"] if sp["speech_sec"] >= 0.3 else dur
    gcs, wps = graphemes(text) / act, len(text.split()) / act
    tps = tm.get("n_tokens", 0) / act
    m.update(chars_per_sec=gcs, words_per_sec=wps, tokens_per_sec=tps)
    native = mode == "native" and lang != "en"
    g_warn, g_rev = (q.rate_gc_native_warn, q.rate_gc_native_review) if native else (q.rate_gc_other_warn, q.rate_gc_other_review)
    for cid, v, w, r in (("rate.chars_per_sec", gcs, g_warn, g_rev), ("rate.words_per_sec", wps, q.rate_wps_warn, q.rate_wps_review),
                         ("rate.tokens_per_sec", tps, q.rate_tps_warn, q.rate_tps_review)):
        if tps == 0 and cid == "rate.tokens_per_sec":
            col.add(cid, "T1", "skip", detail="tokenizer not run on this row")
        elif _band(v, r):
            col.add(cid, "T1", "review", v, f"[{r[0]},{r[1]}]", "rate_review", f"{v:.2f} outside review band {r}")
        elif _band(v, w):
            col.add(cid, "T1", "warn", v, f"[{w[0]},{w[1]}]", "rate_warn", f"{v:.2f} outside warn band {w}")
        else:
            col.add(cid, "T1", "pass", v, f"[{w[0]},{w[1]}]")
    # T2 checks are not executed in v1 (D-4, D-21)
    col.add("lid.audio", "T2", "skip", detail="T2 learned QA not enabled in v1 (D-4, D-21)")
    col.add("alignment.ctc", "T2", "skip", detail="short-form row; no aligner (D-6)")
    return {"checks": col.checks, "codes": col.codes, "advisory": sorted(set(col.advisory)), "metrics": m}
