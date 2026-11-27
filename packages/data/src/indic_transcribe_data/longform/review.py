"""Human review workflow: export review/quarantine rows to TSV (+ HTML listing), re-import decisions.

Export is lossless for identification: every exported line carries ``row_sha`` (hash of the exact row) so a decision
made on stale data is refused at import. Decisions live in the TSV columns ``action`` (accept | reject | hold),
``edited_text`` (optional, applied with accept), ``reviewer`` (required) and ``note``. Importing never touches
structural defects: hard-fail codes and audio-level quarantine codes cannot be cleared by a reviewer.
Every applied decision is returned as a ledger entry (the canonical row schema has no room for it).
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from indic_transcribe_contracts import validate_canonical_row
from indic_transcribe_contracts.reason_codes import severity
from indic_transcribe_contracts.text_checks import check_target_text

COLUMNS = ["row_sha", "segment_id", "example_id", "recording_id", "lang", "mode", "decision", "reason_codes",
           "alignment_confidence", "alignment_coverage", "audio_uri", "start_sec", "end_sec", "text", "native_text",
           "itn_text", "romanized_text", "action", "edited_text", "reviewer", "note"]
ACTIONS = ("accept", "reject", "hold")
REVIEWABLE = ("review", "quarantine")
NOT_HUMAN_CLEARABLE = frozenset({"duration_above_hard_max", "hard_clipping_quarantine", "clipping_run_fail",
                                 "provenance_missing"})


class ReviewImportError(ValueError):
    pass


def row_sha(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def needs_review(row: dict) -> bool:
    return row["quality"]["decision"] in REVIEWABLE


def _flat(s: str) -> str:
    return s.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _line(row: dict) -> dict:
    t = row["text"]["targets"]
    a = row["audio"]
    q = row["quality"]
    sr = a["sample_rate"]
    return {
        "row_sha": row_sha(row), "segment_id": row["segment_id"], "example_id": row["example_id"],
        "recording_id": row["recording_id"], "lang": row["language"]["target_lang"], "mode": row["output_mode"],
        "decision": q["decision"], "reason_codes": ";".join(q["reason_codes"]),
        "alignment_confidence": q.get("alignment_confidence", ""), "alignment_coverage": q.get("alignment_coverage", ""),
        "audio_uri": a["uri"], "start_sec": f"{a['start_sample'] / sr:.3f}",
        "end_sec": f"{(a['start_sample'] + a['num_samples']) / sr:.3f}",
        "text": _flat(row["text"]["canonical"]), "native_text": _flat(t.get("native", {}).get("text", "")),
        "itn_text": _flat(t.get("itn", {}).get("text", "")), "romanized_text": _flat(t.get("romanized", {}).get("text", "")),
        "action": "", "edited_text": "", "reviewer": "", "note": "",
    }


def export_review(rows: Iterable[dict], tsv_path, html_path=None, *, audio_root: str = "", include_decisions=REVIEWABLE) -> int:
    """Write the review TSV (and an HTML listing with seekable audio players). Returns the number of rows exported."""
    lines = [_line(r) for r in rows if r["quality"]["decision"] in include_decisions]
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(lines)
    if html_path:
        _write_html(lines, html_path, audio_root)
    return len(lines)


def _write_html(lines, path, audio_root):
    head = ("<!doctype html><meta charset='utf-8'><title>Review</title><style>body{font:14px sans-serif}"
            "td,th{border:1px solid #bbb;padding:4px;vertical-align:top}.quarantine{background:#fdd}.review{background:#ffd}"
            "table{border-collapse:collapse}</style><h1>Review queue</h1>"
            "<p>Decide in the TSV (<code>action</code>, <code>reviewer</code>); this page is a listening aid.</p><table>"
            "<tr><th>segment</th><th>decision</th><th>codes</th><th>conf/cov</th><th>text</th><th>audio</th></tr>")
    body = []
    root = audio_root.rstrip("/") + "/" if audio_root else ""
    for ln in lines:
        src = html.escape(f"{root}{ln['audio_uri']}#t={ln['start_sec']},{ln['end_sec']}", quote=True)
        body.append(
            f"<tr class='{html.escape(ln['decision'])}'><td>{html.escape(ln['segment_id'])}</td>"
            f"<td>{html.escape(ln['decision'])}</td><td>{html.escape(ln['reason_codes'])}</td>"
            f"<td>{html.escape(str(ln['alignment_confidence']))}/{html.escape(str(ln['alignment_coverage']))}</td>"
            f"<td lang='{html.escape(ln['lang'])}'>{html.escape(ln['text'])}</td>"
            f"<td><audio controls preload='none' src=\"{src}\"></audio></td></tr>")
    Path(path).write_text(head + "".join(body) + "</table>", encoding="utf-8")


def read_decisions(tsv_path) -> list[dict]:
    with open(tsv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        missing = set(COLUMNS) - set(rd.fieldnames or [])
        if missing:
            raise ReviewImportError(f"decision file lacks columns {sorted(missing)}")
        return [r for r in rd if (r["action"] or "").strip()]


def import_decisions(rows: Iterable[dict], tsv_path, *, now: Optional[str] = None) -> tuple[list[dict], list[dict]]:
    """Apply decisions. Returns (all rows with decisions applied, ledger entries). Raises ReviewImportError on any
    bad/stale/forbidden decision: import is all-or-nothing."""
    rows = [json.loads(json.dumps(r)) for r in rows]
    by_id = {r["example_id"]: i for i, r in enumerate(rows)}
    stamp = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger, seen = [], set()
    for d in read_decisions(tsv_path):
        ex, action = d["example_id"], d["action"].strip().lower()
        if ex in seen:
            raise ReviewImportError(f"{ex}: more than one decision")
        seen.add(ex)
        if action not in ACTIONS:
            raise ReviewImportError(f"{ex}: action {action!r} not in {ACTIONS}")
        if ex not in by_id:
            raise ReviewImportError(f"{ex}: row not found")
        i = by_id[ex]
        row = rows[i]
        if row_sha(row) != d["row_sha"]:
            raise ReviewImportError(f"{ex}: row changed since export (stale decision)")
        reviewer = (d["reviewer"] or "").strip()
        if not reviewer:
            raise ReviewImportError(f"{ex}: reviewer is required")
        entry = {"example_id": ex, "segment_id": row["segment_id"], "action": action, "reviewer": reviewer,
                 "note": d["note"], "at": stamp, "row_sha_before": d["row_sha"], "removed_codes": [], "edited": False}
        if action == "reject":
            row["quality"]["decision"] = "fail"
        elif action == "accept":
            _accept(row, d["edited_text"], entry)
        errs = validate_canonical_row(row)
        if errs:
            raise ReviewImportError(f"{ex}: result violates the contract: {errs[:3]}")
        entry["row_sha_after"] = row_sha(row)
        ledger.append(entry)
    return rows, ledger


def _accept(row: dict, edited: str, entry: dict) -> None:
    q, mode, lang = row["quality"], row["output_mode"], row["language"]["target_lang"]
    codes = list(q["reason_codes"])
    if edited.strip():
        new = unicodedata.normalize("NFC", edited.strip())
        old = row["text"]["canonical"]
        old_text_codes = set(check_target_text(old, lang, mode).reasons)
        new_text_codes = check_target_text(new, lang, mode).reasons
        codes = [c for c in codes if c not in old_text_codes] + [c for c in new_text_codes if c not in codes]
        row["text"]["canonical"] = row["text"]["raw"] = new
        row["text"]["targets"][mode]["text"] = new
        sid = row["segment_id"]
        row["provenance"]["final_fingerprint"] = hashlib.sha256((row["provenance"]["stage_fingerprint"] + sid + new).encode()).hexdigest()
        entry["edited"] = True
    bad = [c for c in codes if severity(c) == "hard_fail" or c in NOT_HUMAN_CLEARABLE]
    if bad:
        raise ReviewImportError(f"{row['example_id']}: cannot accept with {bad}; structural defects are not reviewer-clearable")
    removed = [c for c in codes if severity(c) in ("review", "quarantine")]
    keep = [c for c in codes if c not in removed]
    entry["removed_codes"] = removed
    q["reason_codes"] = sorted(keep)
    q["decision"] = "warn" if keep else "pass"
    row["label"]["reviewed"] = True
    row["text"]["targets"][mode]["quality"] = "verified"


def audit_sample_size(n: int) -> int:
    """max(100, 1%) per language/source/mode stratum, capped at 500 (and at the stratum size)."""
    return min(n, min(500, max(100, math.ceil(0.01 * n))))


def draw_audit_sample(rows: Iterable[dict], seed: str = "audit-v1") -> list[dict]:
    """Deterministic stratified sample (language, source, mode) sized by ``audit_sample_size``."""
    strata: dict[tuple, list] = {}
    for r in rows:
        strata.setdefault((r["language"]["target_lang"], r["source"]["source_id"], r["output_mode"]), []).append(r)
    out = []
    for key in sorted(strata):
        grp = sorted(strata[key], key=lambda r: hashlib.sha256((seed + r["example_id"]).encode()).hexdigest())
        out.extend(grp[:audit_sample_size(len(grp))])
    return out
