"""Release hardening of the back half: verified FINAL guard, byte-closure attestation, public-export fail-closed, budgets."""
import json
import shutil

import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail

import synth
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.attest import verify_attestation
from indic_transcribe_data.attest.final import FinalError, load_verified_final
from indic_transcribe_data.attest.pipeline import run_backhalf
from indic_transcribe_data.doctor.cli import main
from indic_transcribe_data.split import SplitConfig

CFG = SplitConfig(ratios={"train": .6, "dev": .2, "test": .2})


@pytest.fixture(scope="module")
def tk():
    d = find_assets_dir("flex")
    if d is None:
        skip_or_fail("flex tokenizer not found")
    return d


def _run(run, out, tk, **kw):
    return run_backhalf(run, out, split_cfg=CFG, tokenizer_dir=tk, formats=("flat", "shar"), **kw)


def test_final_guard_status_hash_and_model(corpus, tmp_path):
    run, _, _ = corpus
    assert load_verified_final(run)["model"] == "flex"
    r2 = tmp_path / "r2"
    shutil.copytree(run, r2)
    synth.write_final(r2 / "final", status="HAS_HARD_FAILS")
    with pytest.raises(FinalError, match="refuses"):
        load_verified_final(r2)
    r3 = tmp_path / "r3"
    shutil.copytree(run, r3)
    (r3 / "final" / "canonical.parquet").write_bytes(b"tampered")
    with pytest.raises(FinalError, match="hashes"):
        load_verified_final(r3)
    assert main(["backhalf", str(r2), str(tmp_path / "o")]) == 3          # the CLI path uses the same guard
    assert main(["backhalf", str(r3), str(tmp_path / "o2")]) == 3


def test_attestation_binds_every_packed_byte(corpus, tmp_path, tk):
    run, _, _ = corpus
    out = tmp_path / "o"
    s = _run(run, out, tk)
    assert s["status"] == "PASS"
    att = json.loads((out / "gate_attestation.json").read_text())
    assert verify_attestation(att, out / "packed") == []
    shar = next((out / "packed" / "shar").rglob("recording.*.tar"))
    data = bytearray(shar.read_bytes())
    data[len(data) // 2] ^= 0xFF
    shar.write_bytes(bytes(data))
    assert any("attestation_stale" in e for e in verify_attestation(att, out / "packed"))


def test_split_registry_committed_only_on_pass(corpus, tmp_path, tk):
    run, _, _ = corpus
    reg = tmp_path / "reg.json"
    s = run_backhalf(run, tmp_path / "o1", split_cfg=CFG, registry_path=reg, formats=("flat", "shar"))   # no tokenizer: UNVERIFIED
    assert s["status"] == "UNVERIFIED" and not reg.exists()
    assert (tmp_path / "o1" / "split_registry.candidate.json").exists()
    s = _run(run, tmp_path / "o2", tk, registry_path=reg)
    assert s["status"] == "PASS" and reg.exists()


def test_public_export_fails_closed(corpus, tmp_path, tk):
    run, rows, _ = corpus
    s = _run(run, tmp_path / "pub", tk, export_profile="public")
    ev = json.loads((tmp_path / "pub" / "attestation_evidence.json").read_text())
    redistrib = all(r["source"].get("redistribution_allowed") for r in rows)
    assert (s["status"] == "PASS") == (redistrib and ev["export"]["ok"])
    if not redistrib:
        assert s["status"] == "FAIL" and ev["export"]["problems"]
    att = json.loads((tmp_path / "pub" / "gate_attestation.json").read_text())
    assert att["export_profile"] == "public"


def test_front_budget_exceedance_fails_the_gate(corpus, tmp_path, tk):
    run, _, _ = corpus
    r2 = tmp_path / "r2"
    shutil.copytree(run, r2)
    fj = json.loads((r2 / "final" / "FINAL.json").read_text())
    fj["warning_budgets"] = {"hi|native|src-a": {"rows": 40, "low_snr": {"flagged": 20, "fraction": 0.5, "budget": 0.15, "exceeded": True}}}
    (r2 / "final" / "FINAL.json").write_text(json.dumps(fj))
    s = _run(r2, tmp_path / "o", tk)
    assert s["status"] == "FAIL"
    att = json.loads((tmp_path / "o" / "gate_attestation.json").read_text())
    assert att["warning_budgets"]["front:hi|native|src-a:low_snr"]["within"] is False


def test_thin_stratum_exceedance_is_insufficient_evidence_and_unset_max_tokens_fails(corpus, tmp_path, tk):
    run, _, _ = corpus
    r2 = tmp_path / "r2"
    shutil.copytree(run, r2)
    fj = json.loads((r2 / "final" / "FINAL.json").read_text())
    fj["warning_budgets"] = {"hi|native|src-a": {"rows": 5, "low_snr": {"flagged": 5, "fraction": 1.0, "budget": 0.15, "exceeded": True}}}
    (r2 / "final" / "FINAL.json").write_text(json.dumps(fj))
    s = _run(r2, tmp_path / "o", tk)
    ev = json.loads((tmp_path / "o" / "attestation_evidence.json").read_text())
    assert s["status"] == "PASS" and ev["budgets_insufficient_evidence"]
    fj["max_tokens_unset"] = True
    (r2 / "final" / "FINAL.json").write_text(json.dumps(fj))
    assert _run(r2, tmp_path / "o2", tk)["status"] == "FAIL"
