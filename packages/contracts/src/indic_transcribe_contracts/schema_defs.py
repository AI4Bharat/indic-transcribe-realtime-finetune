"""Programmatic definitions of the versioned JSON Schemas (draft 2020-12).

``schemas/*.json`` are generated from this module (``itcontracts build-schemas``)
and a test asserts the committed files equal the regenerated ones. Schemas are
additive-only within a major version: 1.x may add optional properties and enum
values, never remove or tighten anything. Within 1.0 unknown properties are errors.
"""
from __future__ import annotations

from . import policy
from .languages import FLEX_LANGUAGES, MODELS
from .modes import ALL_REGIMES
from .modes import MODE_NAMES
from .reason_codes import REASON_CODE_ENUM
from .scripts import SCRIPTS
from .version import (
    ATTESTATION_SCHEMA_VERSION, CANONICAL_SCHEMA_VERSION, CONTRACT_VERSION, CONTRACTS_DEPENDENCY,
    LICENSE_REGISTRY_SCHEMA_VERSION, NEMO_SCHEMA_VERSION, QA_SCHEMA_VERSION, REALTIME_SCHEMA_VERSION,
    RUN_MANIFEST_SCHEMA_VERSION,
)

DRAFT = "https://json-schema.org/draft/2020-12/schema"
SHA256 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
SAFE_REL_PATH = {
    "type": "string", "minLength": 1, "maxLength": 1024,
    "pattern": r"^(?![/\\])(?![A-Za-z]:)(?!.*(^|/)\.\.(/|$))[^\x00-\x1f\x7f\\]+$",
}
NONEMPTY = {"type": "string", "minLength": 1}
ID = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,255}$"}
LANG = {"type": "string", "enum": list(FLEX_LANGUAGES)}
MODE = {"type": "string", "enum": list(MODE_NAMES)}
PROB = {"type": "number", "minimum": 0, "maximum": 1}
NONNEG = {"type": "number", "minimum": 0}
SEMVER = {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+([.\-+][0-9A-Za-z.\-+]+)?$"}
DATETIME = {"type": "string", "format": "date-time",
            "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$"}
REASON = {"type": "string", "enum": list(REASON_CODE_ENUM)}
DECISION = {"type": "string", "enum": ["pass", "warn", "review", "quarantine", "fail"]}
SPLIT = {"type": "string", "enum": ["train", "dev", "test"]}
LID_DIST = {"type": "object", "additionalProperties": PROB, "propertyNames": {"pattern": "^[a-z]{2,3}$"}}


def obj(props: dict, required: list[str] | None = None, **extra) -> dict:
    d = {"type": "object", "properties": props, "required": required if required is not None else list(props),
         "additionalProperties": False}
    d.update(extra)
    return d


_END = r"(?![\s\S])"  # true end of input (Python's "$" also matches before a trailing newline)


def _anchor(node):
    """Replace a trailing ``$`` in every pattern with a portable end-of-input assertion."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "pattern" and isinstance(v, str) and v.endswith("$") and not v.endswith("\\$"):
                node[k] = v[:-1] + _END
            else:
                _anchor(v)
    elif isinstance(node, list):
        for v in node:
            _anchor(v)
    return node


def _wrap(name: str, version: str, title: str, body: dict) -> dict:
    return _anchor({
        "$schema": DRAFT,
        "$id": f"urn:indic-transcribe:schema:{name}:{version.split('/v')[-1]}",
        "title": title,
        "x-contract-version": CONTRACT_VERSION,
        "x-schema-version": version,
        **body,
    })


# --------------------------------------------------------------------------- NeMo
def nemo_row() -> dict:
    props = {
        "id": ID,
        "schema_version": {"const": NEMO_SCHEMA_VERSION},
        "audio_filepath": SAFE_REL_PATH,
        "duration": {"type": "number", "minimum": policy.DURATION["structural_min_sec"],
                     "maximum": policy.DURATION["absolute_max_sec"]},
        "text": NONEMPTY,
        "lang": LANG, "source_lang": LANG, "target_lang": LANG,
        "taskname": {"const": "asr"},
        "itn": {"enum": ["true", "false"]},
        "romanized": {"enum": ["true", "false"]},
        "pnc": {"const": "yes"},
        # 1.0.2: NeMo's tarred reader keys shards by integer id (parsed from audio_<k>.tar / manifest_<k>.json); a string id stays legal
        "shard_id": {"anyOf": [ID, {"type": "integer", "minimum": 0}]}, "segment_id": ID, "provenance_ref": NONEMPTY,
    }
    body = obj(props)
    body["not"] = {"properties": {"itn": {"const": "true"}, "romanized": {"const": "true"}},
                   "required": ["itn", "romanized"]}
    return _wrap("nemo-manifest-row", NEMO_SCHEMA_VERSION, "NeMo AED training manifest row", body)


# ----------------------------------------------------------------------- realtime
def _survival_entry() -> dict:
    """rows / quarantined of one language (or of all rows pooled). ``within``: rate <= threshold. ``judged``: rows >= min_rows."""
    return obj({"rows": {"type": "integer", "minimum": 0}, "quarantined": {"type": "integer", "minimum": 0},
                "rate": PROB, "judged": {"type": "boolean"}, "within": {"type": "boolean"},
                "top_reasons": {"type": "array", "items": obj({"code": REASON, "rows": {"type": "integer", "minimum": 1}})}})


def realtime_row() -> dict:
    """Training row of the realtime family (added in 1.0.4). The fields NeMo reads are ``audio_filepath``, ``duration``,
    ``text`` and ``target_lang`` (tokenizer key and prompt key); ``lang`` and ``source_lang`` mirror it as in the
    released model's own training manifests. There are no ``itn`` / ``romanized`` / ``pnc`` fields: the model has one
    output mode."""
    props = {
        "id": ID,
        "schema_version": {"const": REALTIME_SCHEMA_VERSION},
        "audio_filepath": SAFE_REL_PATH,
        "duration": {"type": "number", "minimum": policy.DURATION["structural_min_sec"],
                     "maximum": policy.DURATION["absolute_max_sec"]},
        "text": NONEMPTY,
        "lang": LANG, "source_lang": LANG, "target_lang": LANG,
        "taskname": {"const": "asr"},
        "shard_id": {"anyOf": [ID, {"type": "integer", "minimum": 0}]}, "segment_id": ID, "provenance_ref": NONEMPTY,
    }
    return _wrap("realtime-manifest-row", REALTIME_SCHEMA_VERSION, "NeMo realtime (prompt-index RNNT/CTC) training manifest row",
                 obj(props))


# ---------------------------------------------------------------------- canonical
def _target() -> dict:
    return obj({
        "text": NONEMPTY,
        "quality": {"enum": ["verified", "unverified", "review"]},
        "derivation": {"enum": list(policy.TARGET_DERIVATIONS_ALLOWED)},
        "confidence": PROB, "cycle_cer": NONNEG, "scheme": NONEMPTY,
    }, ["text", "quality", "derivation"])


def canonical_row() -> dict:
    src = obj({
        "source_id": ID, "document_id": ID, "speaker_id": ID, "license_id": NONEMPTY,
        "redistribution_allowed": {"type": "boolean"}, "source_record_id": ID,
    }, ["source_id", "license_id", "redistribution_allowed"])
    audio = obj({
        "uri": SAFE_REL_PATH, "start_sample": {"type": "integer", "minimum": 0},
        "num_samples": {"type": "integer", "minimum": 1},
        "sample_rate": {"const": policy.SAMPLE_RATE},
        "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": policy.DURATION["absolute_max_sec"]},
        "channel": {"type": "integer", "minimum": 0},
        "channel_policy": {"enum": ["mono_passthrough", "single_channel", "mean_downmix", "explicit_channel"]},
        "source_object_sha256": SHA256, "canonical_pcm_sha256": SHA256, "segment_pcm_sha256": SHA256,
        "original_codec": NONEMPTY, "original_sample_rate": {"type": "integer", "minimum": 1},
        "effective_bandwidth_hz": {"type": "number", "exclusiveMinimum": 0},
    }, ["uri", "start_sample", "num_samples", "sample_rate", "duration", "channel", "channel_policy",
        "source_object_sha256", "canonical_pcm_sha256", "segment_pcm_sha256", "original_codec",
        "original_sample_rate"])
    language = obj({
        "source_lang": LANG, "target_lang": LANG,
        "script": {"enum": sorted(SCRIPTS)}, "bcp47": {"type": "string", "pattern": "^[a-z]{2,3}-[A-Z][a-z]{3}$"},
        "audio_lid": LID_DIST, "text_lid": LID_DIST,
    }, ["source_lang", "target_lang", "script", "bcp47"])
    text = obj({
        "raw": {"type": "string"}, "canonical": NONEMPTY, "audit": obj({"changed": {"type": "boolean"}}),
        "normalizer_revision": NONEMPTY, "edit_trace_ref": NONEMPTY,
        "targets": obj({"native": _target(), "itn": _target(), "romanized": _target()}, [], minProperties=1),
    }, ["raw", "canonical", "normalizer_revision", "edit_trace_ref", "targets"])
    label = obj({
        "kind": {"enum": ["human", "pseudo", "derived"]}, "teacher_revision": NONEMPTY,
        "teacher_confidence": PROB, "reviewed": {"type": "boolean"},
    }, ["kind", "reviewed"])
    quality = obj({
        "decision": DECISION,
        "reason_codes": {"type": "array", "items": REASON, "uniqueItems": True},
        "alignment_confidence": PROB, "alignment_coverage": PROB, "verifier_cer": NONNEG, "verifier_wer": NONNEG,
        "graphemes_per_speech_sec": NONNEG, "vad_occupancy": PROB, "clipping_fraction": PROB,
    }, ["decision", "reason_codes"])
    grouping = obj({"duplicate_cluster_id": ID, "split_group_id": ID, "split": SPLIT})
    prov = obj({
        "provenance_ref": NONEMPTY, "stage_fingerprint": SHA256, "final_fingerprint": SHA256,
        "created_by": NONEMPTY, "contract_version": {"const": CONTRACT_VERSION},
        "minimum_finetune_version": SEMVER,
    })
    props = {
        "schema_version": {"const": CANONICAL_SCHEMA_VERSION},
        "contract_version": {"const": CONTRACT_VERSION},
        "segment_id": ID, "recording_id": ID, "example_id": ID,
        "source": src, "audio": audio, "language": language, "text": text,
        "task": {"const": "asr"}, "output_mode": MODE,
        "label": label, "quality": quality, "grouping": grouping, "provenance": prov,
    }
    return _wrap("canonical-manifest-row", CANONICAL_SCHEMA_VERSION, "Canonical manifest row", obj(props))


# --------------------------------------------------------------------------- QA
def qa_sidecar() -> dict:
    check = obj({
        "check_id": {"type": "string", "pattern": r"^[a-z][a-z0-9_.]{1,63}$"},
        "tier": {"enum": ["T0", "T1", "T2", "T3"]},
        "status": {"enum": ["pass", "warn", "fail", "skip", "review"]},
        "learned": {"type": "boolean"},
        "value": {"type": ["number", "string", "boolean", "null"]},
        "threshold": {"type": ["number", "string", "null"]},
        "reason_code": REASON, "detail": {"type": "string"},
    }, ["check_id", "tier", "status", "learned"])
    props = {
        "schema_version": {"const": QA_SCHEMA_VERSION},
        "contract_version": {"const": CONTRACT_VERSION},
        "segment_id": ID,
        "qa_config_hash": SHA256, "qa_code_commit": {"type": "string", "pattern": "^[0-9a-f]{7,40}$"},
        "checks": {"type": "array", "items": check, "minItems": 1},
        "decision": DECISION,
        "reason_codes": {"type": "array", "items": REASON, "uniqueItems": True},
        "learned_metrics": obj({"calibrated": {"const": False},
                                "metrics": {"type": "object", "additionalProperties": {"type": "number"}}}),
        "health_score": obj({"value": {"type": "number", "minimum": 0, "maximum": 100},
                             "advisory_only": {"const": True}}),
    }
    return _wrap("qa-sidecar", QA_SCHEMA_VERSION, "QA sidecar", obj(
        props, ["schema_version", "contract_version", "segment_id", "qa_config_hash", "qa_code_commit",
                "checks", "decision", "reason_codes"]))


# ------------------------------------------------------------------ reason codes
def reason_code_enum() -> dict:
    return {
        "$schema": DRAFT, "$id": "urn:indic-transcribe:schema:reason-codes:1.0",
        "title": "Reason codes", "x-contract-version": CONTRACT_VERSION,
        "enum": list(REASON_CODE_ENUM),
    }


# ------------------------------------------------------------------- attestation
INVARIANTS = (
    "schema_valid", "no_duplicate_ids", "audio_present_and_decodable", "audio_finite_nonzero",
    "audio_16k_mono", "duration_within_hard_bounds", "targets_nonempty_no_banned_tokens",
    "mode_tuples_valid", "native_digits_clean", "tokenizer_zero_unk", "tokenizer_fingerprint_matches",
    "script_mode_consistent", "exact_dedup_cross_split", "split_metadata_complete", "no_split_leakage",
    "shard_counts_match", "attestation_fresh",
)


def gate_attestation() -> dict:
    budget = obj({"budget": PROB, "observed": PROB, "within": {"type": "boolean"}})
    props = {
        "schema_version": {"const": ATTESTATION_SCHEMA_VERSION},
        "contract_version": {"const": CONTRACT_VERSION},
        "status": {"enum": ["PASS", "FAIL", "UNVERIFIED"]},
        "model_family": {"enum": list(MODELS)},   # 1.0.4: + realtime
        "dataset_hash": SHA256,
        "split_manifest_hashes": {"type": "object", "minProperties": 1,
                                  "propertyNames": {"enum": ["train", "dev", "test"]},
                                  "additionalProperties": SHA256},
        "audio_content_root": SHA256,
        "tokenizer_hash": SHA256, "model_prompt_schema_hash": SHA256, "qa_config_hash": SHA256,
        "qa_code_commit": {"type": "string", "pattern": "^[0-9a-f]{7,40}$"},
        "feature_model_hashes": {"type": "object", "additionalProperties": SHA256},
        "invariants": obj({k: {"type": "boolean"} for k in INVARIANTS}),
        "warning_budgets": {"type": "object", "additionalProperties": budget},
        "health_score": obj({"value": {"type": "number", "minimum": 0, "maximum": 100},
                             "advisory_only": {"const": True}}),
        "created_at": DATETIME, "created_by": NONEMPTY,
        "minimum_finetune_version": SEMVER,
        "contracts_dependency": {"const": CONTRACTS_DEPENDENCY},
        "contracts_sha256": SHA256,
        # added in 1.0.2 (additive, optional): bind the attestation to the exact packed bytes and the export policy
        "pack_index_sha256": SHA256, "artifact_closure_sha256": SHA256, "final_json_sha256": SHA256,
        "export_profile": {"enum": ["internal", "public"]},
        # added in 1.0.4 (additive, optional): per-language <unk> rates of the text gate, measured after normalisation on
        # every row that reached the text stage (packed rows always have zero <unk>: invariant tokenizer_zero_unk)
        "unk_rates": {"type": "object", "propertyNames": {"enum": list(FLEX_LANGUAGES)}, "additionalProperties": obj({
            "rows": {"type": "integer", "minimum": 0}, "rows_with_unk": {"type": "integer", "minimum": 0},
            "row_rate": PROB, "tokens": {"type": "integer", "minimum": 0},
            "unk_tokens": {"type": "integer", "minimum": 0}, "token_rate": PROB})},
        # added in 1.0.4: survival gate. A language that loses more than ``max_quarantine_fraction`` of its rows to
        # quarantine is not representative of the corpus any more (``within`` false -> the attestation cannot be PASS).
        # Languages with fewer than ``min_rows`` rows are recorded but not judged (``judged`` false).
        "survival": obj({
            "max_quarantine_fraction": PROB, "min_rows": {"type": "integer", "minimum": 1},
            "languages": {"type": "object", "propertyNames": {"enum": list(FLEX_LANGUAGES)}, "additionalProperties": _survival_entry()},
            "pooled": _survival_entry()}),
        # added in 1.0.4 (realtime): revision of the text-normaliser rules the targets were made with; the user's own label
        # for their transliteration command (``text.transliteration.version``, "" when none was configured); and a
        # PROVENANCE digest of that command (argv plus the files named in it, "" when none). The digest is recorded, not
        # verified: it does not change when a module, a program on PATH or a model file the command loads changes.
        "normalizer_revision": NONEMPTY, "transliteration_version": {"type": "string"},
        "transliteration_provenance_sha256": {"type": "string", "pattern": "^([0-9a-f]{64})?$"},
        # added in 1.0.4: opt-in text switches of the realtime text stage and how many rows each one touched
        "text_policy": obj({"zwnj": {"enum": ["quarantine", "delete"]}, "ctc_infeasible": {"enum": ["quarantine", "warn"]},
                            "zwnj_deleted_rows": {"type": "integer", "minimum": 0},
                            "ctc_infeasible_warned_rows": {"type": "integer", "minimum": 0}}),
        # added in 1.0.4: rows whose target is a user-supplied transliteration of Latin words (text origin, not model output)
        "transliterated_rows": {"type": "integer", "minimum": 0},
    }
    req = [k for k in props if k not in ("health_score", "pack_index_sha256", "artifact_closure_sha256", "final_json_sha256", "export_profile", "unk_rates", "survival", "transliterated_rows", "text_policy", "normalizer_revision", "transliteration_version", "transliteration_provenance_sha256")]
    return _wrap("gate-attestation", ATTESTATION_SCHEMA_VERSION, "Data gate attestation", obj(props, req))


# ------------------------------------------------------------------ run manifest
RUNTIME_FIELDS = ("nemo", "python", "torch", "cuda", "cudnn", "lightning", "lhotse", "sentencepiece",
                  "ffmpeg_build", "soxr_build", "container_digest", "shim_commit")


def run_manifest() -> dict:
    runtime = obj({k: NONEMPTY for k in RUNTIME_FIELDS} | {"allow_untested": {"const": False}})
    model = obj({
        "family": {"enum": list(MODELS)},   # 1.0.4: + realtime
        "revision": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
        "nemo_sha256": SHA256, "tokenizer_hash": SHA256, "prompt_schema_hash": SHA256,
    })
    data = obj({
        "attestation_sha256": SHA256, "attestation_status": {"enum": ["PASS", "UNVERIFIED"]},
        "dataset_hash": SHA256,
        "train_manifest_hashes": {"type": "array", "items": SHA256, "minItems": 1},
        "dev_manifest_hashes": {"type": "array", "items": SHA256},
    }, ["attestation_sha256", "attestation_status", "dataset_hash", "train_manifest_hashes"])
    props = {
        "schema_version": {"const": RUN_MANIFEST_SCHEMA_VERSION},
        "contract_version": {"const": CONTRACT_VERSION},
        "contracts_dependency": {"const": CONTRACTS_DEPENDENCY},
        "contracts_sha256": SHA256,
        "run_id": ID, "created_at": DATETIME,
        "model": model, "runtime": runtime, "data": data,
        "regime": {"enum": list(ALL_REGIMES)},   # per-family lists: modes.MODEL_REGIMES (1.0.4: + realtime regimes)
        "recipe_status": {"const": "starting_default"},
        "output_modes": {"type": "array", "items": MODE, "uniqueItems": True, "minItems": 1},
        "flex_modes_unverified": {"type": "boolean"},
        "checkpoints": {"type": "array", "items": obj({"path": SAFE_REL_PATH, "sha256": SHA256,
                                                       "step": {"type": "integer", "minimum": 0}})},
        # added in contracts 1.0.1 (additive, optional): sha256 of the redacted resolved run config
        "resolved_config_sha256": SHA256,
    }
    req = [k for k in props if k not in ("checkpoints", "resolved_config_sha256")]
    return _wrap("run-manifest", RUN_MANIFEST_SCHEMA_VERSION, "Fine-tune run manifest", obj(props, req))


# --------------------------------------------------------------- licence registry
def license_registry() -> dict:
    entry = obj({
        "artifact_kind": {"enum": ["dependency", "model", "dataset", "tool"]},
        "artifact_name": NONEMPTY, "artifact_version": NONEMPTY, "artifact_digest": SHA256,
        "license_id": NONEMPTY, "license_text_sha256": SHA256, "upstream_revision": NONEMPTY,
        "attribution": NONEMPTY, "redistribution": {"enum": ["allowed", "restricted", "forbidden"]},
        "notice_required": {"type": "boolean"},
    })
    props = {
        "schema_version": {"const": LICENSE_REGISTRY_SCHEMA_VERSION},
        "contract_version": {"const": CONTRACT_VERSION},
        "policy": {"const": "allowlist_only"},
        "entries": {"type": "array", "items": entry},
    }
    return _wrap("license-registry", LICENSE_REGISTRY_SCHEMA_VERSION, "Licence registry", obj(props))


SCHEMA_BUILDERS = {
    "canonical_manifest_row": canonical_row,
    "nemo_manifest_row": nemo_row,
    "realtime_manifest_row": realtime_row,
    "qa_sidecar": qa_sidecar,
    "reason_codes": reason_code_enum,
    "gate_attestation": gate_attestation,
    "run_manifest": run_manifest,
    "license_registry": license_registry,
}
