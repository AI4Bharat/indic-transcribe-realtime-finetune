import json
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from indic_transcribe_contracts import (CONTRACT_VERSION, SCHEMA_NAMES, ContractError, assert_valid, load_schema,
                                        validate)
from indic_transcribe_contracts.reason_codes import REASON_CODE_ENUM, REASON_CODES, SEVERITIES, severity, worst_severity
from indic_transcribe_contracts.schemas import build_schemas, render, schema_path
from indic_transcribe_contracts.testing.fixtures import GOLDEN, example_documents, fresh, golden_canonical_row, golden_nemo_row
from indic_transcribe_contracts.version import contract_major, is_compatible

ROW_SCHEMAS = [n for n in GOLDEN]


def test_schema_files_exist_and_are_current():
    assert set(SCHEMA_NAMES) == {"canonical_manifest_row", "nemo_manifest_row", "realtime_manifest_row", "qa_sidecar",
                                 "reason_codes", "gate_attestation", "run_manifest", "license_registry"}
    for n in SCHEMA_NAMES:
        assert schema_path(n).read_text(encoding="utf-8") == render(n), f"{n}.json is stale; run itcontracts build-schemas"


@pytest.mark.parametrize("name", SCHEMA_NAMES)
def test_schemas_are_valid_draft_2020_12(name):
    s = load_schema(name)
    Draft202012Validator.check_schema(s)
    assert s["x-contract-version"] == CONTRACT_VERSION
    assert s["$id"].startswith("urn:indic-transcribe:schema:")


@pytest.mark.parametrize("name", [n for n in SCHEMA_NAMES if n != "reason_codes"])
def test_unknown_properties_forbidden_everywhere(name):
    def walk(s):
        if isinstance(s, dict):
            if s.get("type") == "object" and "properties" in s:
                assert s.get("additionalProperties") is False
            for v in s.values():
                walk(v)
        elif isinstance(s, list):
            for v in s:
                walk(v)
    walk(load_schema(name))


@pytest.mark.parametrize("name", ROW_SCHEMAS)
def test_golden_documents_validate(name):
    assert validate(name, fresh(name)) == []


def test_examples_dir_matches_generator_and_validates():
    d = Path(str(resources.files("indic_transcribe_contracts").joinpath("examples")))
    for fname, doc in example_documents().items():
        on_disk = json.loads((d / fname).read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(doc))
        kind = next(k for pre, k in (("nemo_row", "nemo_manifest_row"), ("realtime_row", "realtime_manifest_row"),
                                     ("canonical_row", "canonical_manifest_row"),
                                     ("qa_sidecar", "qa_sidecar"), ("gate_attestation", "gate_attestation"),
                                     ("run_manifest", "run_manifest"), ("license_registry", "license_registry"))
                    if fname.startswith(pre))
        assert validate(kind, on_disk) == [], fname


def test_golden_rows_across_modes_and_models():
    assert validate("nemo_manifest_row", golden_nemo_row("hi", "native"), model="core") == []
    assert validate("nemo_manifest_row", golden_nemo_row("hi", "itn"), model="flex") == []
    assert validate("nemo_manifest_row", golden_nemo_row("hi", "itn"), model="core") != []
    assert validate("canonical_manifest_row", golden_canonical_row("hi", "romanized"), model="flex") == []
    assert validate("canonical_manifest_row", golden_canonical_row("hi", "romanized"), model="core") != []
    assert validate("canonical_manifest_row", golden_canonical_row("en", "native"), model="core") == []


def test_assert_valid_raises_with_errors():
    row = fresh("nemo_manifest_row")
    row["itn"] = "true"
    row["romanized"] = "true"
    with pytest.raises(ContractError) as ei:
        assert_valid("nemo_manifest_row", row)
    assert ei.value.errors


def test_nemo_duration_bounds():
    for dur, ok in ((0.29, False), (0.30, True), (40.0, True), (40.01, False)):
        r = fresh("nemo_manifest_row")
        r["duration"] = dur
        assert (validate("nemo_manifest_row", r) == []) is ok, dur


def test_native_digits_rejected_but_itn_digits_allowed():
    r = fresh("nemo_manifest_row")
    r["text"] = "आज 5 बजे है."
    assert validate("nemo_manifest_row", r)
    r2 = golden_nemo_row("hi", "itn")
    assert validate("nemo_manifest_row", r2) == []  # contains digits, itn mode


def test_banned_literal_and_markup():
    for bad in ("REDACTED", "आज <|itn|>", "<unk>"):
        r = fresh("nemo_manifest_row")
        r["text"] = bad
        assert validate("nemo_manifest_row", r)


def test_canonical_records_quarantine_defects():
    r = golden_canonical_row("hi", "native")
    r["text"]["targets"]["native"]["text"] = "आज hello world है."  # Latin run in native text
    assert validate("canonical_manifest_row", r)  # not recorded -> invalid
    r["quality"] = {"decision": "quarantine", "reason_codes": ["unexpected_script_run", "script_purity_quarantine"]}
    assert validate("canonical_manifest_row", r) == [], validate("canonical_manifest_row", r)


def test_hard_fail_text_defect_allowed_only_as_recorded_fail():
    r = golden_canonical_row("hi", "native")
    r["text"]["targets"]["native"]["text"] = "आज 5 बजे."
    assert validate("canonical_manifest_row", r)
    r["quality"] = {"decision": "fail", "reason_codes": ["native_residual_digit"]}
    assert validate("canonical_manifest_row", r) == []
    from indic_transcribe_contracts.validators import is_training_eligible
    assert not is_training_eligible(r)
    assert is_training_eligible(golden_canonical_row("hi", "native"))


def test_reason_codes():
    assert set(REASON_CODE_ENUM) == set(REASON_CODES) == set(load_schema("reason_codes")["enum"])
    assert all(v["severity"] in SEVERITIES and v["description"] for v in REASON_CODES.values())
    assert severity("native_residual_digit") == "hard_fail"
    assert severity("teacher_cer_review") == "review"  # D-7: never auto-reject on verifier error
    assert severity("rate_review") == "review" and severity("lid_mismatch_review") == "review"  # D-4/D-14
    assert worst_severity(["rate_warn", "duplicate_id"]) == "hard_fail"
    with pytest.raises(ValueError):
        severity("nope")
    for must in ("tokenizer_unk", "audio_missing", "audio_decode_failure", "audio_nonfinite", "audio_zero",
                 "duplicate_id", "invalid_mode", "native_residual_digit", "banned_token", "tokenizer_mismatch",
                 "attestation_stale"):
        assert severity(must) == "hard_fail"


def test_additive_only_version_rules():
    assert contract_major(CONTRACT_VERSION) == 1
    assert is_compatible("itcontracts/1.0") and not is_compatible("itcontracts/1.1")
    assert not is_compatible("itcontracts/2.0") and not is_compatible("garbage")
    assert is_compatible("itcontracts/1.0", "itcontracts/1.3")


def test_attestation_pass_requires_all_invariants():
    a = fresh("gate_attestation")
    a["status"] = "FAIL"
    a["invariants"]["tokenizer_zero_unk"] = False
    assert validate("gate_attestation", a) == []
    a["status"] = "UNVERIFIED"
    assert validate("gate_attestation", a) == []
    a["status"] = "PASS"
    assert validate("gate_attestation", a)


def test_run_manifest_runtime_fields_all_mandatory():
    m = fresh("run_manifest")
    for k in list(m["runtime"]):
        bad = json.loads(json.dumps(m))
        del bad["runtime"][k]
        assert validate("run_manifest", bad), k


def test_flex_native_only_requires_unverified_stamp():
    m = fresh("run_manifest")
    m["output_modes"] = ["native"]
    assert validate("run_manifest", m)
    m["flex_modes_unverified"] = True
    assert validate("run_manifest", m) == []


def test_qa_sidecar_learned_metrics_cannot_reject():
    q = fresh("qa_sidecar")
    q["checks"][2]["status"] = "fail"
    assert validate("qa_sidecar", q)


def test_build_schemas_is_idempotent(tmp_path):
    paths = build_schemas(tmp_path)
    for p in paths:
        assert p.read_text(encoding="utf-8") == schema_path(p.stem).read_text(encoding="utf-8")


def test_run_manifest_resolved_config_sha256_optional_additive():
    m = fresh("run_manifest")
    assert "resolved_config_sha256" not in m and validate("run_manifest", m) == []   # 1.0.0 documents stay valid
    m["resolved_config_sha256"] = "a" * 64
    assert validate("run_manifest", m) == []
    m["resolved_config_sha256"] = "xyz"
    assert validate("run_manifest", m)
