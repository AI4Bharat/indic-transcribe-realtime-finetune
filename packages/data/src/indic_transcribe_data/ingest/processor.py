"""Stage 1: short-transcribed ingest. Immutable source hashing, path-safety, mode/language gates, ID derivation inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path

from indic_transcribe_contracts import languages_for
from indic_transcribe_contracts.modes import MODEL_MODES
from indic_transcribe_contracts.modes import MODES, mode_from_nemo_flags

from ..runner.base import NoParams, Processor, ProcessResult, Reject
from ..util import sha256_text
from .readers import read_source

ITEM_PREFIX = "item-"
_SAMPLE = 1 << 16


def audio_root_of(cfg) -> Path:
    p = Path(cfg.path)
    return (Path(cfg.audio_root) if cfg.audio_root else (p if p.is_dir() else p.parent)).resolve()


def resolve_audio(cfg, src_rel):
    """Path-confined audio file below the source's audio root, or an error code."""
    root = audio_root_of(cfg)
    try:
        p = (root / src_rel).resolve()
        p.relative_to(root)
    except (ValueError, OSError, TypeError):
        return root, None, "path_escapes_audio_root"
    return root, p, (None if p.is_file() else "file_not_found")


def full_digest(p: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def sampled_fingerprint(p: Path) -> str:
    """Cheap stand-in for the full hash (opt-out `run.verify_sources: false`): size + mtime_ns + head/middle/tail 64 KiB."""
    st = p.stat()
    h = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with open(p, "rb") as f:
        for off in (0, max(0, st.st_size // 2 - _SAMPLE // 2), max(0, st.st_size - _SAMPLE)):
            f.seek(off)
            h.update(f.read(_SAMPLE))
    return "sampled:" + h.hexdigest()


def source_settings(cfg, model: str) -> dict:
    """Every resolved source setting that changes what ingest emits; part of the stage key (via the item digest)."""
    return {"language": cfg.language, "script": cfg.script, "mode": cfg.mode, "input_type": cfg.input_type,
            "license_id": cfg.license_id, "redistribution_allowed": cfg.redistribution_allowed,
            "target_derivation": cfg.target_derivation, "code_switch_allowlist": cfg.code_switch_allowlist,
            "format": cfg.format, "tokenizer_model": model}


def make_item_id(source_id: str, record_id: str) -> str:
    return ITEM_PREFIX + sha256_text(f"{source_id}:{record_id}")[:24]


class Ingest(Processor):
    name = "itdb.processors.Ingest"
    kind = "source"
    version = "2"   # 2: source audio digest + every resolved source setting are part of the stage key
    Params = NoParams
    config_sections = ()

    def _src(self, sid):
        return next(s for s in self.recipe.sources if s.id == sid)

    def _digest_audio(self, items: list[dict]) -> None:
        """Attach the source audio digest to every item so it is part of the ingest input digest (stage key)."""
        from concurrent.futures import ThreadPoolExecutor
        verify = self.recipe.run.verify_sources

        def one(it):
            cfg = self._src(it["source_id"])
            _root, p, err = resolve_audio(cfg, it["src_rel"])
            if err:
                it["src_audio_digest"] = f"unavailable:{err}"
            elif verify:
                it["src_audio_digest"] = "sha256:" + full_digest(p)[0]
            else:
                it["src_audio_digest"] = sampled_fingerprint(p)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(one, items))

    def source_items(self):
        model = self.recipe.models.tokenizer.model
        items: list[dict] = []
        rejects: list[Reject] = []
        for cfg in self.recipe.sources:
            rows, bad, _root = read_source(cfg)
            for b in bad:
                rejects.append(Reject(make_item_id(cfg.id, b["key"]), self.stage_id, b["reason"], b["detail"],
                                      cfg.language, cfg.id, b["key"]))
            seen: dict[str, list[dict]] = {}
            for r in rows:
                rid = r["id"] or r["audio"]
                if rid is None:
                    rejects.append(Reject(make_item_id(cfg.id, "noid-" + sha256_text(str(r))[:12]), self.stage_id,
                                          "audio_missing", "row has neither id nor audio path", cfg.language, cfg.id, ""))
                    continue
                seen.setdefault(rid, []).append(r)
            for rid, group in seen.items():
                iid = make_item_id(cfg.id, rid)
                if len(group) > 1:   # every occurrence is rejected: which copy "wins" would depend on listing order
                    rejects.append(Reject(iid, self.stage_id, "duplicate_id",
                                          f"record id occurs {len(group)} times in source", cfg.language, cfg.id, rid))
                    continue
                r = group[0]
                items.append({"item_id": iid, "source_id": cfg.id, "source_record_id": rid, "src_rel": r["audio"],
                              "text_raw": r["text"], "lang": r["lang"], "mode": r["mode"], "itn": r["itn"],
                              "romanized": r["romanized"], "speaker_id": r["speaker"], "document_id": r["document"],
                              "declared_duration": r["duration"], "src_settings": source_settings(cfg, model)})
                if model == "realtime" and r.get("transliterated"):
                    items[-1]["text_translit"] = r["transliterated"]
        self._digest_audio(items)
        ids = [i["item_id"] for i in items]
        assert len(ids) == len(set(ids)), "item id collision across sources"
        return items, rejects

    def process(self, item: dict) -> ProcessResult:
        cfg = self._src(item["source_id"])
        model = self.recipe.models.tokenizer.model
        mk = lambda code, detail: ProcessResult(None, [Reject(item["item_id"], self.stage_id, code, detail, cfg.language,
                                                              cfg.id, item["source_record_id"])])
        # ---- language / mode
        lang = item["lang"] or cfg.language
        if lang != cfg.language:
            return mk("lang_mismatch", f"row lang {lang!r} != source language {cfg.language!r}")
        if lang not in languages_for(model):
            return mk("language_unsupported_for_model", lang)
        if item["itn"] is not None or item["romanized"] is not None:
            try:
                mode = mode_from_nemo_flags(item["itn"] or "false", item["romanized"] or "false").name
            except ValueError as e:
                return mk("mode_tuple_invalid", str(e)[:100])
            if item["mode"] and item["mode"] != mode:
                return mk("mode_tuple_invalid", f"mode {item['mode']!r} contradicts itn/romanized flags")
        else:
            mode = item["mode"] or cfg.mode
        if mode not in MODES:
            return mk("invalid_mode", f"mode {mode!r}")
        if mode not in MODEL_MODES[model]:
            return mk("mode_unsupported_for_model", f"{mode} on {model}")
        # ---- text
        text = item["text_raw"]
        if text is None or not text.strip():
            return mk("empty_target", "empty transcript")
        # ---- audio object: path safety, existence, immutable hash
        root, p, err = resolve_audio(cfg, item["src_rel"])
        if err:
            return mk("audio_missing", err)
        dig = item.get("src_audio_digest", "")
        if dig.startswith("sha256:"):     # hashed once while building the stage key; the audio stage re-verifies it
            h, n = dig[7:], p.stat().st_size
        else:
            h, n = full_digest(p)
        rec = {"item_id": item["item_id"], "source_id": cfg.id, "source_record_id": item["source_record_id"],
               "src_rel": p.relative_to(root).as_posix(), "source_object_sha256": h, "source_size": n,
               "text_raw": text, "lang": lang, "mode": mode, "speaker_id": item["speaker_id"],
               "document_id": item["document_id"], "declared_duration": item["declared_duration"],
               "license_id": cfg.license_id, "redistribution_allowed": cfg.redistribution_allowed,
               "target_derivation": cfg.target_derivation, "code_switch": cfg.code_switch_allowlist,
               "script_hint": cfg.script, "quality": {"decision": "pass", "reason_codes": []}}
        if item.get("text_translit"):
            rec["text_translit"] = item["text_translit"]
        return ProcessResult(rec, [])
