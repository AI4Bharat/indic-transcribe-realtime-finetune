"""Deterministic text checks that depend only on the contracts (no tokenizer needed)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from . import policy
from .languages import expected_scripts, get_language
from .scripts import residual_digits, script_purity

_SPECIAL_MARKUP = re.compile(r"<\|[^|<>]*\|>")


def banned_token_hits(text: str) -> list[str]:
    hits = [m.group(0) for m in _SPECIAL_MARKUP.finditer(text)]
    hits += [b for b in policy.BANNED_LITERALS if b in text]
    return hits


def has_control_chars(text: str) -> bool:
    """Cc (incl. tab/newline), Cs, Co, Cn code points. ZWJ/ZWNJ (Cf) are allowed."""
    return any(unicodedata.category(c) in ("Cc", "Cs", "Co", "Cn") for c in text)


@dataclass
class TextCheck:
    reasons: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        from .reason_codes import severity
        return not any(severity(r) == "hard_fail" for r in self.reasons)


def check_target_text(text: str, lang: str, mode: str, *, code_switch_allowed: bool = False) -> TextCheck:
    """Contract-level checks on one target string. Returns reason codes; the caller
    maps severities to decisions. ``code_switch_allowed`` reflects a source allowlist
    (D-8) and disables the unexpected-run quarantine only."""
    get_language(lang)
    out = TextCheck()
    if not text.strip():
        out.reasons.append("empty_target")
        return out
    if unicodedata.normalize("NFC", text) != text:
        out.reasons.append("not_nfc")
    if has_control_chars(text):
        out.reasons.append("unexpected_control_chars")
    if banned_token_hits(text):
        out.reasons.append("banned_token")
    if mode == "native" and residual_digits(text):
        out.reasons.append("native_residual_digit")
    rep = script_purity(text, expected_scripts(lang, mode))
    if rep.fraction < policy.SCRIPT_PURITY["quarantine_fraction"]:
        out.reasons.append("script_purity_quarantine")
    elif rep.fraction < policy.SCRIPT_PURITY["warn_fraction"]:
        out.reasons.append("script_purity_warn")
    if rep.max_unexpected_run >= policy.SCRIPT_PURITY["unexpected_run_graphemes"] and not code_switch_allowed:
        out.reasons.append("unexpected_script_run")
    return out
