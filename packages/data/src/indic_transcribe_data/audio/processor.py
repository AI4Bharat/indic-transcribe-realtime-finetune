"""Stage 2: decode once, channel policy, single VHQ resample, canonical FLAC, hashes, structural duration checks."""
from __future__ import annotations

from pathlib import Path

from indic_transcribe_contracts import policy

from ..ingest.readers import read_source  # noqa: F401  (root resolution mirrors ingest)
from ..records import add_reason, rec_id
from ..runner.base import NoParams, Processor, ProcessResult, Reject
from ..util import sha256_file, sha256_text
from .canonical import TARGET_SR, canonicalize, write_flac
from .decode import AudioError, decode_file


LONGFORM_MAX_SEC = 6 * 3600.0   # whole recordings of a long_form source; segments are cut by LongformExpand


def audio_root(cfg) -> Path:
    p = Path(cfg.path)
    return (Path(cfg.audio_root) if cfg.audio_root else (p if p.is_dir() else p.parent)).resolve()


class AudioCanonicalizer(Processor):
    name = "itdb.processors.AudioCanonicalizer"
    kind = "map"
    version = "2"   # 2: dither seeded from pre-dither audio content; predither_pcm_sha256
    Params = NoParams
    config_sections = ("audio",)

    def process(self, rec: dict) -> ProcessResult:
        a = self.recipe.audio
        cfg = next(s for s in self.recipe.sources if s.id == rec["source_id"])
        rej = lambda code, detail: ProcessResult(None, [Reject(rec["item_id"], self.stage_id, code, detail, rec["lang"],
                                                              rec["source_id"], rec["source_record_id"])])
        path = audio_root(cfg) / rec["src_rel"]
        if not path.is_file():
            return rej("audio_missing", "file_not_found")
        if sha256_file(path) != rec["source_object_sha256"]:
            return rej("audio_decode_failure", "source_changed_since_ingest (immutability violated)")
        try:
            dec = decode_file(path)
            cano = canonicalize(dec, channel_policy=a.channel_policy, channel_index=a.channel_index,
                                mean_min_corr=a.mean_downmix_min_corr, antiphase_corr=a.antiphase_corr,
                                min_sr=a.min_source_sample_rate, max_sr=a.max_source_sample_rate,
                                seed=self.recipe.run.seed)
        except AudioError as e:
            return rej(e.code, e.detail)
        n = int(cano.pcm.shape[0])
        dur = n / TARGET_SR
        D = policy.DURATION
        if dur < D["structural_min_sec"]:
            return rej("duration_below_structural_min", f"{dur:.3f}s")
        long_form = cfg.input_type == "long_form"
        if dur > (LONGFORM_MAX_SEC if long_form else D["absolute_max_sec"]):
            return rej("duration_above_absolute_max", f"{dur:.3f}s")
        decl = rec.get("declared_duration")
        if decl is not None and abs(decl - dur) > max(a.max_duration_gap_sec, a.max_duration_gap_fraction * decl):
            return rej("duration_mismatch", f"declared {decl:.3f}s vs decoded {dur:.3f}s")
        sha = cano.sha256
        recid = rec_id(rec["source_object_sha256"])
        segid = "seg-" + sha256_text(f"{rec['source_object_sha256']}:0:{n}:{rec['source_id']}:{rec['source_record_id']}")[:24]
        uri = f"audio/{recid[4:6]}/{recid}.flac"
        out = Path(self.run_dir) / uri
        if not (out.exists() and _same_pcm(out, sha)):
            write_flac(out, cano.pcm)
        new = dict(rec)
        new["recording_id"], new["segment_id"], new["example_id"] = recid, segid, f"{segid}.{rec['mode']}"
        new["audio"] = {"uri": uri, "start_sample": 0, "num_samples": n, "sample_rate": TARGET_SR, "duration": n / TARGET_SR,
                        "channel": cano.channel, "channel_policy": cano.channel_policy,
                        "source_object_sha256": rec["source_object_sha256"], "canonical_pcm_sha256": sha,
                        "segment_pcm_sha256": sha, "original_codec": dec.container, "original_sample_rate": dec.sample_rate}
        new["audio_extra"] = {"original_subtype": dec.subtype, "source_channels": dec.channels,
                              "min_channel_corr": cano.min_channel_corr, "resampled": cano.resampled,
                              "dithered": cano.dithered, "predither_pcm_sha256": cano.predither_sha256, "audio_notes": dec.notes + cano.notes}
        if dur < D["soft_min_sec"]:
            add_reason(new, "duration_below_soft_min", f"{dur:.3f}s")
        if D["hard_max_sec"] < dur and not long_form:
            add_reason(new, "duration_above_hard_max", f"{dur:.3f}s")
        return ProcessResult(new, [])

    def finalize(self, records, rejects):
        # same (source, record id) cannot reappear (ingest guarantees it); guard the derived ids anyway
        seen: dict[str, list[dict]] = {}
        for r in records:
            seen.setdefault(r["example_id"], []).append(r)
        keep = []
        for eid, grp in seen.items():
            if len(grp) == 1:
                keep.append(grp[0])
            else:
                rejects.extend(Reject(g["item_id"], self.stage_id, "duplicate_id", f"example_id {eid} repeated",
                                      g["lang"], g["source_id"], g["source_record_id"]) for g in grp)
        return keep, rejects


def _same_pcm(path: Path, sha: str) -> bool:
    import hashlib

    import soundfile as sf
    try:
        d, _ = sf.read(str(path), dtype="int16")
        return hashlib.sha256(d.astype("<i2").tobytes()).hexdigest() == sha
    except Exception:
        return False
