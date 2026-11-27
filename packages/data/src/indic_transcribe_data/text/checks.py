"""Target-text checks with the WP2 language-profile overrides (Sindhi is Devanagari-primary: see docs/data/known_limitations.md).
Mirrors `indic_transcribe_contracts.text_checks.check_target_text` (same primitives and thresholds) but takes the
effective expected scripts explicitly."""
from __future__ import annotations

import re
import unicodedata

import regex

from indic_transcribe_contracts import policy
from indic_transcribe_contracts.languages import get_language
from indic_transcribe_contracts.scripts import SCRIPTS, residual_digits, script_purity
from indic_transcribe_contracts.text_checks import banned_token_hits, has_control_chars

# Sindhi is Devanagari-primary in contracts >= 1.0.2 (the released tokenizer cannot encode Arabic-script Sindhi).

_EXTRA_BANNED = [re.compile(p, re.I) for p in (r"\bREDACTED\b", r"\[noise\]", r"<noise>", r"\[inaudible\]", r"\[pii\]",
                                                r"\[unk\]", r"\[music\]")]


def primary_script(lang: str) -> str:
    return get_language(lang).primary_script


def effective_scripts(lang: str, mode: str) -> tuple[str, ...]:
    p = primary_script(lang)
    if mode == "native":
        return (p,)
    if mode == "itn":
        return tuple(dict.fromkeys((p, "Latn")))
    if mode == "romanized":
        return ("Latn",)
    raise ValueError(mode)


def row_script(lang: str, mode: str) -> str:
    return "Latn" if mode == "romanized" else primary_script(lang)


def banned_hits(text: str) -> list[str]:
    hits = banned_token_hits(text)
    folded = text
    hits += [m.group(0) for p in _EXTRA_BANNED for m in p.finditer(folded)]
    return hits


def check_target(text: str, lang: str, mode: str, *, code_switch_allowed: bool = False) -> tuple[list[str], dict]:
    """Returns (reason_codes, info). info has script purity numbers."""
    reasons: list[str] = []
    info: dict = {}
    if not text.strip():
        return ["empty_target"], info
    if unicodedata.normalize("NFC", text) != text:
        reasons.append("not_nfc")
    if has_control_chars(text):
        reasons.append("unexpected_control_chars")
    if banned_hits(text):
        reasons.append("banned_token")
    if mode == "native" and residual_digits(text):
        reasons.append("native_residual_digit")
    scripts = effective_scripts(lang, mode)
    if code_switch_allowed and "Latn" not in scripts:   # allowlisted code-switching: Latin letters are intentional, count them as expected
        scripts = (*scripts, "Latn")
    rep = script_purity(text, scripts)
    info.update(script_purity=rep.fraction, letters=rep.letters, max_unexpected_run=rep.max_unexpected_run)
    if rep.fraction < policy.SCRIPT_PURITY["quarantine_fraction"]:
        reasons.append("script_purity_quarantine")
    elif rep.fraction < policy.SCRIPT_PURITY["warn_fraction"]:
        reasons.append("script_purity_warn")
    if rep.max_unexpected_run >= policy.SCRIPT_PURITY["unexpected_run_graphemes"] and not code_switch_allowed:
        reasons.append("unexpected_script_run")
    return reasons, info


def arabic_fraction(text: str) -> float:
    rep = script_purity(text, ("Arab",))
    return rep.fraction if rep.letters else 0.0


def graphemes(text: str) -> int:
    """Grapheme clusters excluding whitespace and ASCII punctuation (for chars/second)."""
    return sum(1 for g in regex.findall(r"\X", text) if not g.isspace() and not (len(g) == 1 and unicodedata.category(g)[0] == "P"))
