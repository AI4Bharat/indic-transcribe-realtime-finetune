import copy
import json
import shutil

import pytest

from indic_transcribe_contracts import validate, validate_attestation
from indic_transcribe_contracts.testing.mutations import generate
from indic_transcribe_data.attest import build_attestation, verify_attestation, write_attestation
from indic_transcribe_data.attest import gate
from indic_transcribe_data.pack.common import read_sidecars
from indic_transcribe_data.split import check_leakage


@pytest.fixture()
def ctx(processed):
    leak = check_leakage(processed["keep"], processed["dd"].edges)
    sc = read_sidecars(processed["run"] / "final" / "qa_sidecar.parquet")
    return dict(rows=processed["keep"], pack_dir=processed["pack"], model="flex", readback=processed["readback"],
                leakage=leak, sidecars=sc, created_at="2026-01-01T00:00:00Z")


def test_without_tokenizer_evidence_status_is_unverified_not_pass(ctx):
    att, ev = build_attestation(**ctx)
    assert att["status"] == "UNVERIFIED"
    assert set(ev["unverified"]) == {"tokenizer_zero_unk", "tokenizer_fingerprint_matches"}
    assert att["invariants"]["tokenizer_zero_unk"] is False          # never claimed true without evidence
    assert validate_attestation(att) == []
    assert att["health_score"]["advisory_only"] is True


def _pass_ctx(ctx, monkeypatch):
    """Simulate a verified tokenizer (the real gate needs the released tokenizer files; see contracts tests)."""
    class Gate:
        def __init__(self, *a, **k): pass
        def check(self, text, lang, mode):
            class R: ok = True
            return R()
    monkeypatch.setattr(gate, "verify_tokenizer_dir", lambda d, m: [])
    import indic_transcribe_contracts as c
    monkeypatch.setattr(c, "TokenizerGate", Gate)
    return dict(ctx, tokenizer_dir="/nonexistent")


def test_pass_when_every_invariant_has_evidence(ctx, monkeypatch):
    att, ev = build_attestation(**_pass_ctx(ctx, monkeypatch))
    assert att["status"] == "PASS", ev["false"] + ev["unverified"]
    assert all(att["invariants"].values())
    assert validate("gate_attestation", att) == []
    assert not ev["false"] and not ev["unverified"]


def test_health_score_never_decides(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    for r in c["sidecars"]:
        r["health_score"] = 1.0                      # terrible advisory score
    att, _ = build_attestation(**c)
    assert att["status"] == "PASS" and att["health_score"]["value"] == 1.0
    c2 = _pass_ctx(ctx, monkeypatch)
    for r in c2["sidecars"]:
        r["health_score"] = 100.0
    c2["rows"] = copy.deepcopy(c2["rows"])
    c2["rows"][0]["text"]["targets"][c2["rows"][0]["output_mode"]]["text"] = ""   # one critical corruption
    att2, _ = build_attestation(**c2)
    assert att2["status"] == "FAIL"                  # perfect score cannot hide it


def test_fail_on_leakage(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    rows = copy.deepcopy(c["rows"])
    a = next(r for r in rows if r["grouping"]["split"] == "train")
    b = next(r for r in rows if r["grouping"]["split"] != "train")
    b["audio"]["segment_pcm_sha256"] = a["audio"]["segment_pcm_sha256"]
    c["leakage"] = check_leakage(rows)
    att, ev = build_attestation(**c)
    assert att["status"] == "FAIL" and "exact_dedup_cross_split" in ev["false"]


def test_fail_on_readback_error(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    rb = copy.copy(c["readback"])
    rb.errors = ["nemo_tar:x: decode failure (RuntimeError)", "x [shard_count_mismatch]"]
    c["readback"] = rb
    att, ev = build_attestation(**c)
    assert att["status"] == "FAIL" and {"audio_present_and_decodable", "shard_counts_match"} <= set(ev["false"])


def test_fail_on_duplicate_ids_and_native_digit_and_banned_token(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    rows = copy.deepcopy(c["rows"])
    rows.append(copy.deepcopy(rows[0]))
    c["rows"] = rows
    assert "no_duplicate_ids" in build_attestation(**c)[1]["false"]
    rows = copy.deepcopy(c["rows"][:-1])
    r = next(r for r in rows if r["output_mode"] == "native" and r["language"]["target_lang"] == "hi")
    r["text"]["targets"]["native"]["text"] = "आज ५ बजे है."
    c["rows"] = rows
    assert "native_digits_clean" in build_attestation(**c)[1]["false"]
    r["text"]["targets"]["native"]["text"] = "आज REDACTED है."
    assert "targets_nonempty_no_banned_tokens" in build_attestation(**c)[1]["false"]


def test_warning_budget_exceeded_fails(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    rows = copy.deepcopy(c["rows"])
    for r in rows:
        if r["quality"]["decision"] == "pass":
            r["quality"]["decision"] = "warn"
            r["quality"]["reason_codes"] = ["hard_clipping_warn"]
    c["rows"] = rows
    att, ev = build_attestation(**c)
    assert att["status"] == "FAIL" and "hard_clipping_warn" in ev["budgets_exceeded"]
    assert att["warning_budgets"]["hard_clipping_warn"]["within"] is False


def test_incomplete_split_metadata_fails(ctx, monkeypatch):
    c = _pass_ctx(ctx, monkeypatch)
    rows = copy.deepcopy(c["rows"])
    rows[0]["grouping"].pop("split_group_id")
    c["rows"] = rows
    assert "split_metadata_complete" in build_attestation(**c)[1]["false"]


def test_missing_qa_metadata_raises(ctx):
    c = dict(ctx, sidecars=None)
    with pytest.raises(ValueError, match="qa_config_hash"):
        build_attestation(**c)


def test_freshness_and_stale_detection(ctx, processed, tmp_path):
    att, ev = build_attestation(**ctx)
    assert verify_attestation(att, processed["pack"]) == []
    out = tmp_path / "p"
    shutil.copytree(processed["pack"], out)
    # change a manifest byte
    m = next(out.glob("flat/*.jsonl"))
    m.write_text(m.read_text(encoding="utf-8").replace("hi", "bn", 1), encoding="utf-8")
    errs = verify_attestation(att, out)
    assert any("attestation_stale" in e for e in errs)
    # dataset hash mutated
    bad = dict(att, dataset_hash="0" * 64)
    assert any("dataset_hash" in e for e in verify_attestation(bad, processed["pack"]))
    # a PASS claim with a false invariant is invalid per the contract
    forged = copy.deepcopy(att)
    forged["status"] = "PASS"
    assert validate_attestation(forged) != []


def test_write_attestation_roundtrip(ctx, tmp_path):
    att, ev = build_attestation(**ctx)
    h = write_attestation(tmp_path, att, ev)
    on_disk = json.loads((tmp_path / "gate_attestation.json").read_text())
    assert on_disk == att and len(h) == 64
    assert validate("gate_attestation", on_disk) == []
    assert (tmp_path / "attestation_evidence.json").exists()


def test_attestation_contract_mutations_rejected(ctx, monkeypatch):
    att, _ = build_attestation(**_pass_ctx(ctx, monkeypatch))
    assert att["status"] == "PASS"
    mutants = generate("gate_attestation", att, target=300)
    assert len(mutants) >= 300
    assert all(validate("gate_attestation", m.doc, **m.kw()) != [] for m in mutants)
