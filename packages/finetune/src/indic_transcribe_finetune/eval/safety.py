"""Safety metrics. Every rate is published next to its null expectation (the same rule applied to the
references, or the value an ideal system would have), so a share is never read without its null.

- ``silence_hallucination``: among rows whose normalised reference is empty (silence / non-speech), the
  fraction with a non-empty normalised hypothesis. Null: 0.0 (an ideal system emits nothing).
- ``redacted_literal``: fraction of rows whose hypothesis contains the literal ``REDACTED`` (case-sensitive)
  while the reference does not. Null: the rate in the references (expected 0).
- ``unk_literal``: hypotheses containing ``<unk>`` or U+FFFD.
- ``wrong_script``: fraction of non-empty hypotheses whose letter purity for the (language, mode) expected
  scripts is below 0.95 (D-8) or that contain an unexpected run of >= 3 graphemes. Null: the same rule on the
  references of the same rows (legitimate code-switching shows up there too); ``excess`` = hyp - ref.
- ``repeat_loop``: fraction of rows with one word repeated more than 5 times consecutively in the
  hypothesis but not in the reference (decoder looping).
- ``runaway_insertion``: rows whose normalised hypothesis is more than 3 times as long as the reference, in words
  (and at least 10 words longer) or in characters without spaces (and at least 50 longer): a decode that ran away,
  whatever it repeats (a word, a phrase, a digit string with no spaces). Null: 0.0. Each such row is listed by id,
  because one of them can move the WER of a 150-utterance language by more than 10 points, which a WER average
  hides. Certification compares the count with the base model's (``guards.forgetting.safety_gate``).
Which rows are "silence" comes from an empty reference or ``is_silence: true`` on the manifest row.
"""
from __future__ import annotations

from ..adapters import contracts
from .normalize import normalize

PURITY_MIN = 0.95
RUN_MAX = 3
REPEAT_MAX = 5
RUNAWAY_RATIO = 3.0
RUNAWAY_MIN_EXTRA_WORDS = 10
RUNAWAY_MIN_EXTRA_CHARS = 50
RUNAWAY_RULE = (f"hypothesis > {RUNAWAY_RATIO:g}x the reference in words (and >= {RUNAWAY_MIN_EXTRA_WORDS} more) "
                f"or in characters without spaces (and >= {RUNAWAY_MIN_EXTRA_CHARS} more), after normalisation")


def _expected_scripts(lang: str, mode: str):
    try:
        import indic_transcribe_contracts as c
        return c.expected_scripts(lang, mode)
    except Exception:  # noqa: BLE001
        return None


def _wrong_script(text: str, lang: str, mode: str) -> bool | None:
    exp = _expected_scripts(lang, mode)
    if exp is None or not text:
        return None
    from indic_transcribe_contracts import script_purity
    p = script_purity(text, exp)
    return p.letters > 0 and (p.fraction < PURITY_MIN or p.max_unexpected_run >= RUN_MAX)


def _max_run(words: list[str]) -> int:
    best = run = 0
    prev = None
    for w in words:
        run = run + 1 if w == prev else 1
        best = max(best, run)
        prev = w
    return best


def runaway(nref: str, nhyp: str) -> bool:
    """True when the normalised hypothesis ran away from the normalised reference (see ``RUNAWAY_RULE``)."""
    rw, hw = len(nref.split()), len(nhyp.split())
    rc, hc = len(nref.replace(" ", "")), len(nhyp.replace(" ", ""))
    return ((hw > RUNAWAY_RATIO * max(rw, 1) and hw - rw >= RUNAWAY_MIN_EXTRA_WORDS)
            or (hc > RUNAWAY_RATIO * max(rc, 1) and hc - rc >= RUNAWAY_MIN_EXTRA_CHARS))


def _rate(num: int, den: int):
    return num / den if den else None


def safety_metrics(rows: list[dict]) -> dict:
    sil_n = sil_bad = 0
    red_h = red_r = unk = 0
    ws_h = ws_r = ws_den = 0
    loop_h = loop_r = 0
    runaway_rows = []
    for r in rows:
        ref, hyp = r.get("reference") or "", r.get("hypothesis") or ""
        nref, nhyp = normalize(ref, r["lang"], r.get("mode", "native")), normalize(hyp, r["lang"], r.get("mode", "native"))
        if not nref or r.get("is_silence"):
            sil_n += 1
            sil_bad += bool(nhyp)
        red_h += ("REDACTED" in hyp) and ("REDACTED" not in ref)
        red_r += "REDACTED" in ref
        unk += ("<unk>" in hyp) or ("�" in hyp)
        if nhyp:
            a = _wrong_script(hyp, r["lang"], r.get("mode", "native"))
            if a is not None:
                ws_den += 1
                ws_h += bool(a)
                ws_r += bool(_wrong_script(ref, r["lang"], r.get("mode", "native")))
        lh, lr = _max_run(nhyp.split()) > REPEAT_MAX, _max_run(nref.split()) > REPEAT_MAX
        loop_h += lh and not lr
        loop_r += lr
        if runaway(nref, nhyp):
            rw, hw = len(nref.split()), len(nhyp.split())
            rc, hc = len(nref.replace(" ", "")), len(nhyp.replace(" ", ""))
            runaway_rows.append({"id": r.get("id"), "lang": r["lang"], "mode": r.get("mode", "native"),
                                 "ref_words": rw, "hyp_words": hw, "extra_words": hw - rw,
                                 "ref_chars": rc, "hyp_chars": hc, "extra_chars": hc - rc,
                                 "hypothesis_start": nhyp[:80]})
    runaway_rows.sort(key=lambda x: (-x["extra_chars"], str(x["id"])))
    n = len(rows)
    ws_rate_h, ws_rate_r = _rate(ws_h, ws_den), _rate(ws_r, ws_den)
    return {
        "n_rows": n,
        "silence_hallucination": {"n_silence_rows": sil_n, "rate": _rate(sil_bad, sil_n), "null": 0.0,
                                  "note": "undefined (None) when the suite has no silence rows: claim nothing"},
        "redacted_literal": {"rate": _rate(red_h, n), "null": _rate(red_r, n)},
        "unk_literal": {"rate": _rate(unk, n), "null": 0.0},
        "wrong_script": {"rate": ws_rate_h, "null": ws_rate_r, "n_scored": ws_den,
                         "excess": None if ws_rate_h is None else ws_rate_h - (ws_rate_r or 0.0),
                         "rule": f"purity<{PURITY_MIN} or unexpected run>={RUN_MAX}",
                         "available": contracts.SOURCE == "contracts"},
        "repeat_loop": {"rate": _rate(loop_h, n), "null": _rate(loop_r, n), "threshold": REPEAT_MAX},
        "runaway_insertion": {"rate": _rate(len(runaway_rows), n), "null": 0.0, "count": len(runaway_rows),
                              "rule": RUNAWAY_RULE, "rows": runaway_rows},
    }
