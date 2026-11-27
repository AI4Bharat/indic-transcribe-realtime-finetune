import json

import pytest

from indic_transcribe_contracts import TargetRegistry, build_lock, check_target_name, load_lock, verify_lock
from indic_transcribe_contracts import policy
from indic_transcribe_contracts.cli import main
from indic_transcribe_contracts.lockgen import lock_path, prompt_schema_hash, render_lock
from indic_transcribe_contracts.targets import TargetError


def test_policy_constants_match_decisions():
    assert policy.DURATION["hard_max_sec"] == 30 and policy.DURATION["absolute_max_sec"] == 40
    assert policy.DURATION["structural_min_sec"] == 0.30 and policy.DURATION["allow_overflow"] is False
    assert policy.SCRIPT_PURITY == {"warn_fraction": 0.99, "quarantine_fraction": 0.95, "unexpected_run_graphemes": 3}
    assert policy.SHARDS["target_shard_bytes"] == 1073741824 and policy.SHARDS["max_examples_per_shard"] == 5000
    assert policy.SHARDS["minimum_shards_per_rank"] == 8
    assert policy.TOKENIZER["expected_vocab_size"] == 7152 and policy.TOKENIZER["extension_enabled"] is False
    assert policy.NATIVE_DIGITS["allow_native_digits"] is False
    assert policy.TEACHER["reject_enabled"] is False


def test_target_registry_static_only():
    reg = TargetRegistry()
    reg.register("itdb.processors.normalize.Nfc", object())
    assert reg.resolve("itdb.processors.normalize.Nfc") is not None
    with pytest.raises(TargetError):
        reg.register("itdb.processors.normalize.Nfc", object())
    for bad in ("os.system", "subprocess.Popen", "itdb.processors", "itdb.processorsX.a", "itdb.processors.a;rm",
                "itdb.processors..a", "builtins.eval", "itdb.processors.__import__('os')", "", None, 3):
        with pytest.raises(TargetError):
            check_target_name(bad)
        with pytest.raises(TargetError):
            reg.resolve(bad)
    with pytest.raises(TargetError):
        reg.resolve("itdb.processors.unknown.Thing")
    reg.freeze()
    with pytest.raises(TargetError):
        reg.register("itdb.processors.x.Y", object())


def test_committed_lock_is_current():
    assert verify_lock() == []
    committed = load_lock()
    assert render_lock(build_lock(committed["tokenizer"]["lang_token_ids"])) == lock_path().read_text(encoding="utf-8")


def test_lock_contents():
    lock = load_lock()
    assert lock["contract_version"] == "itcontracts/1.0"
    assert lock["package"]["dependency"] == "indic-transcribe-contracts==1.0.4"
    assert lock["tokenizer"]["vocab_size"] == 7152
    assert lock["modes"]["tuples"] == {"native": ["false", "false"], "itn": ["true", "false"], "romanized": ["false", "true"]}
    assert lock["modes"]["model_modes"]["core"] == ["native"]
    assert set(lock["schemas"]) >= {"canonical_manifest_row", "nemo_manifest_row", "qa_sidecar", "gate_attestation",
                                    "run_manifest", "reason_codes"}
    assert len(lock["tokenizer"]["lang_token_ids"]["flex"]) == 27 and len(lock["tokenizer"]["lang_token_ids"]["core"]) == 25
    assert prompt_schema_hash("core") != prompt_schema_hash("flex")


def test_lock_changes_when_inputs_change(monkeypatch):
    base = render_lock(build_lock())
    from indic_transcribe_contracts import schema_defs
    orig = schema_defs.SCHEMA_BUILDERS["nemo_manifest_row"]

    def patched():
        d = orig()
        d["title"] += "!"
        return d
    monkeypatch.setitem(schema_defs.SCHEMA_BUILDERS, "nemo_manifest_row", patched)
    assert render_lock(build_lock()) != base


def test_cli_validate(tmp_path, capsys):
    from indic_transcribe_contracts.testing.fixtures import golden_nemo_row
    good = golden_nemo_row()
    bad = dict(good, itn="true", romanized="true")
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps(good, ensure_ascii=False) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    assert main(["validate", "nemo_manifest_row", str(f)]) == 1
    assert "line 2" in capsys.readouterr().out
    f.write_text(json.dumps(good, ensure_ascii=False) + "\n", encoding="utf-8")
    assert main(["validate", "nemo_manifest_row", str(f), "--model", "core"]) == 0
    assert main(["verify-lock"]) == 0
