"""Deterministic synthetic corpus in the ``itdb.rundir/v1`` layout (final/*.parquet + audio/<xx>/<rec>.flac)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from indic_transcribe_contracts.testing.fixtures import golden_canonical_row
from indic_transcribe_data.pack.common import (canonical_json, pcm_sha256, write_canonical_parquet)

SR = 16000
WORDS = {
    "hi": "आज मौसम बहुत अच्छा है कल हम बाजार जाएंगे वहाँ सब्जी फल दूध मिलता किताब पढ़ना पसंद करता हूँ".split(),
    "ta": "நான் இன்று காலை சந்தைக்குச் சென்றேன் அங்கு காய்கறி பழம் பால் கிடைக்கும் புத்தகம் படிக்க விரும்புகிறேன்".split(),
    "en": "the weather is very nice today we will go to the market and buy fresh milk fruit vegetables books".split(),
}
HI_ITN = "मैंने कल 5 बजे 3 files upload कीं."
HI_ROM = "maine kal 5 baje 3 files upload kin."


def make_audio(seed: int, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = np.zeros(n + 2048)
    hop, win = 400, 800
    w = np.hanning(win)
    for start in range(0, n, hop):
        spec = np.fft.rfft(rng.standard_normal(win))
        gains = np.repeat(rng.uniform(0.05, 1.0, 16), (len(spec) + 15) // 16)[: len(spec)]
        out[start:start + win] += np.fft.irfft(spec * gains, win) * w
    x = out[:n]
    x = 0.3 * x / (np.abs(x).max() + 1e-9)
    return np.round(x * 32767).astype("<i2")


def sentence(lang: str, rng: np.random.Generator, n=9) -> str:
    return " ".join(rng.choice(WORDS[lang], n)) + "."


def write_rec(run: Path, rec_id: str, pcm: np.ndarray) -> str:
    h2 = hashlib.sha256(rec_id.encode()).hexdigest()[:2]
    uri = f"audio/{h2}/{rec_id}.flac"
    p = run / uri
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), pcm, SR, format="FLAC", subtype="PCM_16")
    return uri


def make_row(lang, mode, seg_id, rec_id, uri, full_pcm, start, n, text, source, speaker, doc, license_id="CC-BY-4.0"):
    r = golden_canonical_row(lang if (lang, mode) in {("hi", "native"), ("hi", "itn"), ("hi", "romanized"), ("en", "native"), ("ta", "native")} else "hi", mode)
    r = copy.deepcopy(r)
    seg = full_pcm[start:start + n]
    script = "Latn" if mode == "romanized" else r["language"]["script"]
    if lang not in ("hi", "en", "ta"):
        raise ValueError(lang)
    r["language"] = {"source_lang": lang, "target_lang": lang, "script": script, "bcp47": f"{lang}-{script}"}
    r["segment_id"], r["recording_id"], r["example_id"] = seg_id, rec_id, f"{seg_id}.{mode}"
    r["audio"].update({"uri": uri, "start_sample": start, "num_samples": n, "duration": n / SR,
                       "canonical_pcm_sha256": pcm_sha256(full_pcm), "segment_pcm_sha256": pcm_sha256(seg),
                       "source_object_sha256": hashlib.sha256(rec_id.encode()).hexdigest()})
    r["audio"].pop("effective_bandwidth_hz", None)
    r["text"]["raw"] = r["text"]["canonical"] = text
    r["text"]["targets"] = {mode: {"text": text, "quality": "verified", "derivation": "human"}}
    r["output_mode"] = mode
    r["source"] = {"source_id": source, "document_id": doc, "speaker_id": speaker, "license_id": license_id,
                   "redistribution_allowed": True, "source_record_id": f"{rec_id}-orig"}
    r["grouping"] = {"duplicate_cluster_id": f"dup-{seg_id}", "split_group_id": f"grp-{rec_id}", "split": "train"}
    r["provenance"] = {"provenance_ref": f"prov-{seg_id}", "stage_fingerprint": hashlib.sha256(seg_id.encode()).hexdigest(),
                       "final_fingerprint": hashlib.sha256((seg_id + "f").encode()).hexdigest(),
                       "created_by": "indic-transcribe-data/1.0.0", "contract_version": "itcontracts/1.0",
                       "minimum_finetune_version": "1.0.0"}
    r["text"]["edit_trace_ref"] = f"trace-{seg_id}"
    r["quality"] = {"decision": "pass", "reason_codes": []}
    return r


def make_corpus(root: Path, *, n_recordings=24, seed=7, seconds=(3.0, 5.0), with_near_dup=True, with_exact_dup=True):
    """Returns (run_dir, rows). Recordings alternate hi/en/ta; two segments per recording; speakers shared
    across recordings (every 3rd recording reuses the previous speaker) so groups are non-trivial."""
    run = Path(root) / "run"
    rng = np.random.default_rng(seed)
    rows = []
    langs = ["hi", "en", "ta"]
    pcms = {}
    for i in range(n_recordings):
        lang = langs[i % 3]
        rec = f"rec-{i:04d}"
        secs = float(rng.uniform(*seconds)) * 2
        pcm = make_audio(seed * 1000 + i, secs)
        pcms[rec] = pcm
        uri = write_rec(run, rec, pcm)
        spk = f"spk-{i // 3 if i % 3 else max(i // 3 - 1, 0):03d}-{lang}"
        src = "src-a" if i % 2 == 0 else "src-b"
        half = len(pcm) // 2
        for j, (s, n) in enumerate(((0, half), (half, len(pcm) - half))):
            seg = f"seg-{i:04d}-{j}"
            text = sentence(lang, rng)
            rows.append(make_row(lang, "native", seg, rec, uri, pcm, s, n, text, src, spk, f"doc-{i // 4}"))
            if lang == "hi" and j == 0:
                rows.append(make_row("hi", "itn", seg, rec, uri, pcm, s, n, HI_ITN, src, spk, f"doc-{i // 4}"))
                rows.append(make_row("hi", "romanized", seg, rec, uri, pcm, s, n, HI_ROM, src, spk, f"doc-{i // 4}"))
    extra = {}
    if with_near_dup:      # re-encoded copy of recording 0 (gain + light noise) as a different recording
        base = pcms["rec-0000"][: len(pcms["rec-0000"]) // 2]
        nz = np.random.default_rng(99).standard_normal(len(base)) * 30
        near = np.clip(base.astype(np.float64) * 0.6 + nz, -32768, 32767).round().astype("<i2")
        uri = write_rec(run, "rec-near0", near)
        rows.append(make_row("hi", "native", "seg-near0-0", "rec-near0", uri, near, 0, len(near), sentence("hi", rng), "src-c", "spk-near0", "doc-near0"))
        extra["near"] = "seg-near0-0"
    if with_exact_dup:     # identical PCM under a different recording/segment id
        base = pcms["rec-0001"][: len(pcms["rec-0001"]) // 2]
        uri = write_rec(run, "rec-exact1", base)
        rows.append(make_row("en", "native", "seg-exact1-0", "rec-exact1", uri, base, 0, len(base), sentence("en", rng), "src-c", "spk-exact1", "doc-exact1"))
        extra["exact"] = "seg-exact1-0"
    final = run / "final"
    final.mkdir(parents=True, exist_ok=True)
    write_canonical_parquet(final / "canonical.parquet", rows)
    write_canonical_parquet(final / "quarantine.parquet", [])
    write_sidecars(final / "qa_sidecar.parquet", rows)
    write_final(final)
    return run, rows, extra


def write_final(final, model="flex", status="OK"):
    """FINAL.json with the recorded file hashes the back half verifies."""
    from indic_transcribe_data.pack.common import sha256_file
    files = {n: sha256_file(final / n) for n in ("canonical.parquet", "quarantine.parquet", "qa_sidecar.parquet")}
    (final / "FINAL.json").write_text(json.dumps({"schema_version": "itdb.rundir/v1", "status": status, "files": files,
                                                  "tokenizer": {"model": model, "tokenizer_hash": "x"}, "warning_budgets": {}}), encoding="utf-8")


def write_sidecars(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    recs = []
    for r in sorted(rows, key=lambda r: r["example_id"]):
        sc = {"schema_version": "itdb.qa/v1.0", "contract_version": "itcontracts/1.0", "segment_id": r["segment_id"],
              "qa_config_hash": hashlib.sha256(b"qa-config").hexdigest(), "qa_code_commit": "0123456789abcdef0123456789abcdef01234567",
              "checks": [{"check_id": "audio.decode", "tier": "T1", "status": "pass", "learned": False}],
              "decision": "pass", "reason_codes": [], "health_score": {"value": 90.0, "advisory_only": True}}
        recs.append({"segment_id": r["segment_id"], "example_id": r["example_id"], "decision": "pass", "health_score": 90.0,
                     "sidecar_json": canonical_json(sc), "rms_dbfs": -25.0, "peak_dbfs": -9.0, "lufs": -27.0, "dc_offset": 0.0,
                     "clip_fraction_hard": 0.0, "clip_fraction_near": 0.0, "snr_wada_db": 12.0 + (__import__("zlib").crc32(r["segment_id"].encode()) % 10),
                     "speech_ratio": 0.6, "leading_silence_sec": 0.1, "trailing_silence_sec": 0.1, "bandwidth_hz": 8000.0,
                     "chars_per_sec": 12.0, "words_per_sec": 2.5, "tokens_per_sec": 6.0, "script_purity": 1.0, "n_unk": 0,
                     "n_tokens": 10, "stratum": f"{r['language']['target_lang']}|{r['output_mode']}|{r['source']['source_id']}"})
    pq.write_table(pa.Table.from_pylist(recs), str(path), compression="zstd")
