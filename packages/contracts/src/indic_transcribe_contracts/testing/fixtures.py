"""Deterministic golden rows that validate against every contract."""
from __future__ import annotations

import copy
import hashlib

from ..languages import LANGUAGES
from ..modes import MODES
from ..version import (ATTESTATION_SCHEMA_VERSION, CANONICAL_SCHEMA_VERSION, CONTRACT_VERSION, CONTRACTS_DEPENDENCY,
                       LICENSE_REGISTRY_SCHEMA_VERSION, NEMO_SCHEMA_VERSION, QA_SCHEMA_VERSION,
                       REALTIME_SCHEMA_VERSION, RUN_MANIFEST_SCHEMA_VERSION)

GOLDEN_TEXT = {
    ("hi", "native"): "आज मौसम बहुत अच्छा है.",
    ("hi", "itn"): "मैंने कल 5 बजे 3 files upload कीं.",
    ("hi", "romanized"): "maine kal 5 baje 3 files upload kin.",
    ("en", "native"): "The weather is very nice today.",
    ("ta", "native"): "நான் இன்று காலை சந்தைக்குச் சென்றேன்.",
}


def h(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def golden_nemo_row(lang: str = "hi", mode: str = "native") -> dict:
    m = MODES[mode]
    itn, rom = m.nemo_flags
    return {
        "id": f"seg-{lang}-{mode}-0001", "schema_version": NEMO_SCHEMA_VERSION,
        "audio_filepath": "train/shard-000001.tar#seg-0001.flac",
        "duration": 12.5, "text": GOLDEN_TEXT[(lang, mode)], "lang": lang, "source_lang": lang, "target_lang": lang,
        "taskname": "asr", "itn": itn, "romanized": rom, "pnc": "yes",
        "shard_id": "shard-000001", "segment_id": f"seg-{lang}-0001", "provenance_ref": "prov-0001",
    }


#: realtime targets: letters and spaces only (no sentence punctuation, digits or Latin in a non-English row)
GOLDEN_REALTIME_TEXT = {
    "hi": "आज मौसम बहुत अच्छा है",
    "ta": "நான் இன்று காலை சந்தைக்குச் சென்றேன்",
    "en": "the weather is very nice today",
    "as": "মোৰ নাম ৰাহুল আৰু মই গুৱাহাটীত থাকো",
}


def golden_realtime_row(lang: str = "hi") -> dict:
    return {
        "id": f"seg-{lang}-native-0001", "schema_version": REALTIME_SCHEMA_VERSION,
        "audio_filepath": "audio/ab/seg-0001.flac", "duration": 12.5, "text": GOLDEN_REALTIME_TEXT[lang],
        "lang": lang, "source_lang": lang, "target_lang": lang, "taskname": "asr",
        "shard_id": "shard-000000", "segment_id": f"seg-{lang}-0001", "provenance_ref": "prov-0001",
    }


def golden_canonical_row(lang: str = "hi", mode: str = "native") -> dict:
    L = LANGUAGES[lang]
    script = "Latn" if mode == "romanized" else L.primary_script
    text = GOLDEN_TEXT[(lang, mode)]
    n = 200000
    return {
        "schema_version": CANONICAL_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION,
        "segment_id": f"seg-{lang}-0001", "recording_id": "rec-0001", "example_id": f"seg-{lang}-0001-{mode}",
        "source": {"source_id": "src-demo", "document_id": "doc-0001", "speaker_id": "spk-0001",
                   "license_id": "CC-BY-4.0", "redistribution_allowed": True, "source_record_id": "rec-anon-0001"},
        "audio": {
            "uri": "audio/ab/cd/segment-0001.flac", "start_sample": 0, "num_samples": n, "sample_rate": 16000,
            "duration": n / 16000, "channel": 0, "channel_policy": "mono_passthrough",
            "source_object_sha256": h("src"), "canonical_pcm_sha256": h("pcm"), "segment_pcm_sha256": h("seg"),
            "original_codec": "wav", "original_sample_rate": 16000, "effective_bandwidth_hz": 8000.0,
        },
        "language": {"source_lang": lang, "target_lang": lang, "script": script, "bcp47": f"{lang}-{script}"},
        "text": {"raw": text, "canonical": text, "normalizer_revision": "nfc-v1", "edit_trace_ref": "trace-0001",
                 "targets": {mode: {"text": text, "quality": "verified", "derivation": "human"}}},
        "task": "asr", "output_mode": mode,
        "label": {"kind": "human", "reviewed": True},
        "quality": {"decision": "pass", "reason_codes": []},
        "grouping": {"duplicate_cluster_id": "dup-0001", "split_group_id": "grp-0001", "split": "train"},
        "provenance": {"provenance_ref": "prov-0001", "stage_fingerprint": h("stage"), "final_fingerprint": h("final"),
                       "created_by": "indic-transcribe-data/1.0.0", "contract_version": CONTRACT_VERSION,
                       "minimum_finetune_version": "1.0.0"},
    }


def golden_qa_sidecar() -> dict:
    return {
        "schema_version": QA_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION, "segment_id": "seg-hi-0001",
        "qa_config_hash": h("qa"), "qa_code_commit": "0123456789abcdef0123456789abcdef01234567",
        "checks": [
            {"check_id": "audio.decode", "tier": "T1", "status": "pass", "learned": False},
            {"check_id": "audio.clipping", "tier": "T1", "status": "warn", "learned": False, "value": 0.0002,
             "threshold": 0.0001, "reason_code": "hard_clipping_warn"},
            {"check_id": "lid.audio", "tier": "T2", "status": "review", "learned": True, "value": 0.41,
             "reason_code": "lid_mismatch_review"},
            {"check_id": "vad.silero", "tier": "T2", "status": "skip", "learned": False, "detail": "T2 sampling not selected"},
        ],
        "decision": "review", "reason_codes": ["hard_clipping_warn", "lid_mismatch_review"],
        "learned_metrics": {"calibrated": False, "metrics": {"lid_confidence": 0.41}},
        "health_score": {"value": 88.0, "advisory_only": True},
    }


def golden_attestation() -> dict:
    from ..schema_defs import INVARIANTS
    return {
        "schema_version": ATTESTATION_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION, "status": "PASS",
        "model_family": "flex", "dataset_hash": h("ds"),
        "split_manifest_hashes": {"train": h("train"), "dev": h("dev"), "test": h("test")},
        "audio_content_root": h("root"), "tokenizer_hash": h("tok"), "model_prompt_schema_hash": h("prompt"),
        "qa_config_hash": h("qa"), "qa_code_commit": "0123456789abcdef0123456789abcdef01234567",
        "feature_model_hashes": {"vad": h("silero")},
        "invariants": {k: True for k in INVARIANTS},
        "warning_budgets": {"clipping": {"budget": 0.01, "observed": 0.002, "within": True}},
        "health_score": {"value": 91.0, "advisory_only": True},
        "created_at": "2026-01-01T00:00:00Z", "created_by": "indic-transcribe-data/1.0.0",
        "minimum_finetune_version": "1.0.0", "contracts_dependency": CONTRACTS_DEPENDENCY,
        "contracts_sha256": h("wheel"),
    }


def golden_run_manifest() -> dict:
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION,
        "contracts_dependency": CONTRACTS_DEPENDENCY, "contracts_sha256": h("wheel"),
        "run_id": "run-0001", "created_at": "2026-01-01T00:00:00Z",
        "model": {"family": "flex", "revision": "0123456789abcdef0123456789abcdef01234567",
                  "nemo_sha256": h("nemo"), "tokenizer_hash": h("tok"), "prompt_schema_hash": h("prompt")},
        "runtime": {"nemo": "3.1.0", "python": "3.12.0", "torch": "2.0.0", "cuda": "12.0", "cudnn": "9.0",
                    "lightning": "2.0.0", "lhotse": "1.0.0", "sentencepiece": "0.2.0", "ffmpeg_build": "example-build",
                    "soxr_build": "example-build", "container_digest": "sha256:" + h("container"),
                    "shim_commit": "0123456", "allow_untested": False},
        "data": {"attestation_sha256": h("att"), "attestation_status": "PASS", "dataset_hash": h("ds"),
                 "train_manifest_hashes": [h("train")]},
        "regime": "adapter_linear", "recipe_status": "starting_default",
        "output_modes": ["native", "itn", "romanized"], "flex_modes_unverified": False,
    }


def golden_license_registry() -> dict:
    return {
        "schema_version": LICENSE_REGISTRY_SCHEMA_VERSION, "contract_version": CONTRACT_VERSION,
        "policy": "allowlist_only",
        "entries": [{
            "artifact_kind": "dependency", "artifact_name": "example-lib", "artifact_version": "1.2.3",
            "artifact_digest": h("lib"), "license_id": "Apache-2.0", "license_text_sha256": h("lic"),
            "upstream_revision": "v1.2.3", "attribution": "Example authors", "redistribution": "allowed",
            "notice_required": True,
        }],
    }


GOLDEN = {
    "nemo_manifest_row": golden_nemo_row, "realtime_manifest_row": golden_realtime_row,
    "canonical_manifest_row": golden_canonical_row,
    "qa_sidecar": golden_qa_sidecar, "gate_attestation": golden_attestation,
    "run_manifest": golden_run_manifest, "license_registry": golden_license_registry,
}


def fresh(name: str, **kw) -> dict:
    return copy.deepcopy(GOLDEN[name](**kw))


def example_documents() -> dict[str, object]:
    """Filename -> document for the committed ``examples/`` golden set."""
    docs: dict[str, object] = {
        "nemo_row_core_hi_native.json": golden_nemo_row("hi", "native"),
        "nemo_row_flex_hi_itn.json": golden_nemo_row("hi", "itn"),
        "nemo_row_flex_hi_romanized.json": golden_nemo_row("hi", "romanized"),
        "realtime_row_hi.json": golden_realtime_row("hi"),
        "canonical_row_hi_native.json": golden_canonical_row("hi", "native"),
        "canonical_row_hi_itn.json": golden_canonical_row("hi", "itn"),
        "qa_sidecar.json": golden_qa_sidecar(),
        "gate_attestation.json": golden_attestation(),
        "run_manifest.json": golden_run_manifest(),
        "license_registry.json": golden_license_registry(),
    }
    return docs


def write_examples(out_dir) -> list:
    import json
    from pathlib import Path
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, doc in example_documents().items():
        p = d / name
        p.write_text(json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(p)
    return paths
