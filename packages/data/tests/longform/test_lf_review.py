import copy
import csv

import numpy as np
import pytest

from lfhelpers import make_processor, run
from indic_transcribe_contracts import validate_canonical_row
from indic_transcribe_data.longform import review
from indic_transcribe_data.longform import synthetic as syn


@pytest.fixture()
def rows(sentences, vocab):
    rng = np.random.default_rng(5)
    tx, em = syn.inject("wrong_language", sentences[:12], vocab, rng)
    q = run(make_processor(em, vocab), tx, em)
    tx2, em2 = syn.inject(None, sentences[:12], vocab, rng)
    ok = run(make_processor(em2, vocab), tx2, em2, rid="rec2")
    return q + ok


def _fill(path, mapping):
    with open(path, newline="", encoding="utf-8") as f:
        lines = list(csv.DictReader(f, delimiter="\t"))
    for ln in lines:
        ln.update(mapping(ln))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, review.COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(lines)


def test_export_contains_only_reviewable_rows_and_escapes_html(rows, tmp_path):
    rows = copy.deepcopy(rows)
    rows[0]["text"]["canonical"] = "<script>alert(1)</script>\tx\ny"
    n = review.export_review(rows, tmp_path / "q.tsv", tmp_path / "q.html", audio_root="audio")
    assert n == len(rows)
    page = (tmp_path / "q.html").read_text(encoding="utf-8")
    assert "<script>" not in page and "&lt;script&gt;" in page and "#t=" in page
    lines = list(csv.DictReader(open(tmp_path / "q.tsv", encoding="utf-8"), delimiter="\t"))
    assert len(lines) == n and "\n" not in lines[0]["text"] and "\t" not in lines[0]["text"]
    done = copy.deepcopy(rows)
    done[0]["quality"]["decision"] = "pass"
    done[0]["quality"]["reason_codes"] = []
    assert review.export_review(done, tmp_path / "q2.tsv") == len(rows) - 1


def test_roundtrip_accept_reject_hold(rows, tmp_path):
    review.export_review(rows, tmp_path / "q.tsv")
    quarantined = [r for r in rows if r["quality"]["decision"] == "quarantine"]
    assert quarantined
    ids = [r["example_id"] for r in rows]
    acts = {ids[0]: "accept", ids[1]: "reject", ids[2]: "hold"}
    _fill(tmp_path / "q.tsv", lambda ln: {"action": acts.get(ln["example_id"], ""), "reviewer": "rv1", "note": "ok"})
    out, ledger = review.import_decisions(rows, tmp_path / "q.tsv", now="2026-01-01T00:00:00+00:00")
    by = {r["example_id"]: r for r in out}
    assert by[ids[0]]["quality"]["decision"] in ("pass", "warn") and by[ids[0]]["label"]["reviewed"] is True
    assert not any(c.startswith("alignment_") for c in by[ids[0]]["quality"]["reason_codes"])
    assert by[ids[1]]["quality"]["decision"] == "fail"
    assert by[ids[2]] == [r for r in rows if r["example_id"] == ids[2]][0]
    assert {e["action"] for e in ledger} == {"accept", "reject", "hold"} and ledger[0]["removed_codes"]
    assert all(validate_canonical_row(r) == [] for r in out)
    assert rows[0]["quality"]["decision"] != "pass"  # input not mutated


def test_import_refuses_stale_unsigned_unknown_and_structural(rows, tmp_path):
    review.export_review(rows, tmp_path / "q.tsv")
    first = rows[0]["example_id"]
    only_first = lambda extra: (lambda ln: {"action": "accept", "reviewer": "r", **extra} if ln["example_id"] == first else {})
    _fill(tmp_path / "q.tsv", only_first({"reviewer": ""}))
    with pytest.raises(review.ReviewImportError, match="reviewer"):
        review.import_decisions(rows, tmp_path / "q.tsv")
    _fill(tmp_path / "q.tsv", only_first({"action": "approve"}))
    with pytest.raises(review.ReviewImportError, match="action"):
        review.import_decisions(rows, tmp_path / "q.tsv")
    _fill(tmp_path / "q.tsv", only_first({}))
    changed = copy.deepcopy(rows)
    changed[0]["quality"]["alignment_confidence"] = 0.99
    with pytest.raises(review.ReviewImportError, match="stale"):
        review.import_decisions(changed, tmp_path / "q.tsv")
    structural = copy.deepcopy(rows)
    structural[0]["quality"]["reason_codes"].append("hard_clipping_quarantine")
    structural[0]["quality"]["decision"] = "quarantine"
    review.export_review(structural, tmp_path / "s.tsv")
    _fill(tmp_path / "s.tsv", only_first({}))
    with pytest.raises(review.ReviewImportError, match="structural"):
        review.import_decisions(structural, tmp_path / "s.tsv")


def test_edit_with_accept_rechecks_text_and_rejects_native_digits(rows, tmp_path):
    review.export_review(rows, tmp_path / "q.tsv")
    first = rows[0]["example_id"]
    _fill(tmp_path / "q.tsv", lambda ln: {"action": "accept", "reviewer": "r", "edited_text": "आज मौसम अच्छा है।"} if ln["example_id"] == first else {})
    out, led = review.import_decisions(rows, tmp_path / "q.tsv")
    assert out[0]["text"]["canonical"] == "आज मौसम अच्छा है।" and led[0]["edited"] is True
    assert out[0]["provenance"]["final_fingerprint"] != rows[0]["provenance"]["final_fingerprint"]
    _fill(tmp_path / "q.tsv", lambda ln: {"action": "accept", "reviewer": "r", "edited_text": "आज 25 लोग"} if ln["example_id"] == first else {})
    with pytest.raises(review.ReviewImportError):
        review.import_decisions(rows, tmp_path / "q.tsv")


def test_audit_sample_sizes_follow_max_100_or_1pct_capped_500():
    assert review.audit_sample_size(50) == 50
    assert review.audit_sample_size(5_000) == 100
    assert review.audit_sample_size(30_000) == 300
    assert review.audit_sample_size(10_000_000) == 500


def test_audit_sample_is_stratified_and_deterministic(rows):
    big = []
    for i in range(250):
        r = copy.deepcopy(rows[0])
        r["example_id"] = f"ex{i}"
        r["output_mode"] = "native"
        big.append(r)
    s1, s2 = review.draw_audit_sample(big), review.draw_audit_sample(big)
    assert [r["example_id"] for r in s1] == [r["example_id"] for r in s2] and len(s1) == 100
