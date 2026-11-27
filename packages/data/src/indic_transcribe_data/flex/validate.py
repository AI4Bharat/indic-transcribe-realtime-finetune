"""Pass-through validation of user-supplied ITN / romanized targets (D-9, D-10, D-11). Nothing is generated.

Every finding carries a registered contract reason code (``code``) plus a ``check`` id that tells
the reviewer which test fired. Contracts >= 1.0.2 has dedicated flex codes:

    script / digit / purity / NFC / banned ...  -> the contract's own codes (check_target_text)
    sibling word-count or length ratio          -> flex_itn_native_length_* / flex_romanized_native_length_*
    sibling content divergence                  -> flex_itn_native_content_* / flex_itn_romanized_content_*
    number tokens not aligned across targets    -> flex_number_mismatch_review
    derivation not human / imported_verified    -> target_untrusted_derivation
    unknown mode name (incl. mixed_itn alias)   -> invalid_mode ; true,true tuple -> mode_tuple_invalid

All bands below are PROVISIONAL starting values (no audited gold set exists yet); they route to review/warn, never reject.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional

from indic_transcribe_contracts import policy
from indic_transcribe_contracts.languages import get_language, is_supported
from indic_transcribe_contracts.modes import MODE_NAMES, modes_for
from indic_transcribe_contracts.reason_codes import severity
from indic_transcribe_contracts.scripts import SCRIPTS, script_of
from indic_transcribe_contracts.text_checks import check_target_text

BANDS = {
    "itn_native_words": {"warn": (0.6, 1.2), "review": (0.4, 1.5)},  # ITN merges number words: ratio <= ~1
    "rom_native_words": {"warn": (0.85, 1.18), "review": (0.7, 1.4)},  # words map 1:1
    "rom_native_chars_brahmic": {"warn": (0.8, 2.2), "review": (0.5, 3.5)},
    "rom_native_chars_arab": {"warn": (0.8, 3.0), "review": (0.5, 5.0)},
    "itn_native_script_unmatched": {"warn": 0.05, "review": 0.20},  # native-script ITN tokens absent from native
    "itn_latin_unmatched": {"warn": 0.10, "review": 0.30},  # ITN Latin tokens absent from romanized
    "native_letter_fraction_min": 0.5,  # below -> wrong script for this mode
}
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Finding:
    check: str
    code: str
    detail: str = ""

    @property
    def severity(self) -> str:
        return severity(self.code)


@dataclass
class FlexReport:
    findings: list = field(default_factory=list)

    @property
    def codes(self) -> list:
        return sorted({f.code for f in self.findings})

    def worst(self) -> Optional[str]:
        from indic_transcribe_contracts.reason_codes import worst_severity
        return worst_severity(self.codes)

    def add(self, check, code, detail=""):
        self.findings.append(Finding(check, code, detail))


def _letters(text: str):
    return [c for c in text if unicodedata.category(c)[0] == "L"]


def digit_groups(text: str) -> list[str]:
    """Numbers as ASCII digit strings; native-script digits are converted (decimal value kept)."""
    out = []
    for m in _NUM.finditer(text):
        out.append("".join(str(unicodedata.decimal(c)) if c.isdigit() else c for c in m.group(0)))
    return out


def _band(report: FlexReport, check: str, value: float, band: Mapping, detail: str, stem: str):
    lo, hi = band["review"]
    if not (lo <= value <= hi):
        report.add(check, f"{stem}_review", f"{detail}={value:.2f} outside review band {band['review']}")
        return
    lo, hi = band["warn"]
    if not (lo <= value <= hi):
        report.add(check, f"{stem}_warn", f"{detail}={value:.2f} outside warn band {band['warn']}")


def validate_mode(report: FlexReport, mode: str, lang: str, model: str, itn_flag=None, romanized_flag=None) -> bool:
    """Mode name / tuple / model support. Returns False if the mode is unusable."""
    if mode not in MODE_NAMES:
        report.add("mode_name", "invalid_mode", f"{mode!r} is not one of {MODE_NAMES} (aliases such as mixed_itn are docs-only)")
        return False
    if itn_flag is True and romanized_flag is True:
        report.add("mode_tuple", "mode_tuple_invalid", "itn=true,romanized=true is forbidden")
        return False
    if not is_supported(lang, model):
        report.add("language", "language_unsupported_for_model", f"{lang} not in {model} inventory")
        return False
    if mode not in modes_for(model):
        report.add("mode_model", "mode_unsupported_for_model", f"{mode} not supported by {model}")
        return False
    return True


def validate_target(text: str, lang: str, mode: str, *, derivation: Optional[str] = None, model: str = "flex",
                    code_switch_allowed: bool = False, report: Optional[FlexReport] = None) -> FlexReport:
    """Script consistency for one target in its mode (native: no digits; itn: native + Latin + digits; romanized: Latin)."""
    rep = report if report is not None else FlexReport()
    if not validate_mode(rep, mode, lang, model):
        return rep
    if derivation not in policy.TARGET_DERIVATIONS_ALLOWED:
        rep.add(f"{mode}.derivation", "target_untrusted_derivation", f"derivation={derivation!r}; allowed {policy.TARGET_DERIVATIONS_ALLOWED}")
    for c in check_target_text(text, lang, mode, code_switch_allowed=code_switch_allowed).reasons:
        rep.add(f"{mode}.text", c)
    L = get_language(lang)
    letters = _letters(text)
    if letters:
        native = [c for c in letters if script_of(c) in L.scripts]
        latin = [c for c in letters if script_of(c) == "Latn"]
        if mode == "romanized" and L.primary_script != "Latn" and len(latin) / len(letters) < BANDS["native_letter_fraction_min"]:
            rep.add("romanized.script", "script_mismatch_hard", "romanized target is mostly non-Latin")
        if mode == "itn" and L.primary_script != "Latn" and len(native) / len(letters) < BANDS["native_letter_fraction_min"]:
            rep.add("itn.script", "script_mismatch_hard", "itn target has too little native-script text (looks romanized/English)")
        if mode == "native" and L.primary_script != "Latn" and len(native) / len(letters) < BANDS["native_letter_fraction_min"]:
            rep.add("native.script", "script_mismatch_hard", "native target is mostly outside the language script")
    return rep


def _tokens(text: str) -> list[str]:
    return text.split()


def _is_native_token(tok: str, scripts) -> bool:
    ls = _letters(tok)
    return bool(ls) and all(script_of(c) in scripts for c in ls)


def _is_latin_token(tok: str) -> bool:
    ls = _letters(tok)
    return bool(ls) and all(script_of(c) == "Latn" for c in ls)


def _clean(tok: str) -> str:
    return "".join(c for c in tok if unicodedata.category(c)[0] in "LMN").casefold()


def crosscheck(targets: Mapping[str, str], lang: str, *,
               verbalizer: Optional[Callable[[str, str], Iterable[str]]] = None,
               report: Optional[FlexReport] = None) -> FlexReport:
    """Consistency of sibling targets of the same audio. ``targets`` maps mode -> text.

    ``verbalizer(number, lang)`` (optional, user supplied; none is bundled) returns acceptable spoken forms of an ITN
    number; each ITN number is then required to have one of them in the native target. Without it, numbers are only
    checked for agreement between ITN and romanized.
    """
    rep = report if report is not None else FlexReport()
    L = get_language(lang)
    nat, itn, rom = targets.get("native"), targets.get("itn"), targets.get("romanized")
    if nat and itn:
        wn, wi = len(_tokens(nat)), len(_tokens(itn))
        if wn:
            _band(rep, "itn_native.word_ratio", wi / wn, BANDS["itn_native_words"], "itn/native words",
                  "flex_itn_native_length")
        itn_native = [_clean(t) for t in _tokens(itn) if _is_native_token(t, L.scripts)]
        if itn_native:
            have = Counter(_clean(t) for t in _tokens(nat))
            miss = 0
            for t in itn_native:
                if have[t] > 0:
                    have[t] -= 1
                else:
                    miss += 1
            frac = miss / len(itn_native)
            b = BANDS["itn_native_script_unmatched"]
            if frac > b["review"]:
                rep.add("itn_native.content", "flex_itn_native_content_review", f"{frac:.2f} of native-script ITN tokens absent from native")
            elif frac > b["warn"]:
                rep.add("itn_native.content", "flex_itn_native_content_warn", f"{frac:.2f} of native-script ITN tokens absent from native")
        if verbalizer is not None:
            for num in digit_groups(itn):
                forms = [f for f in verbalizer(num, lang) if f]
                if not any(f in nat for f in forms):
                    rep.add("itn_native.number", "flex_number_mismatch_review", f"no spoken form of {num} found in native")
    if nat and rom:
        wn, wr = len(_tokens(nat)), len(_tokens(rom))
        if wn:
            _band(rep, "rom_native.word_ratio", wr / wn, BANDS["rom_native_words"], "romanized/native words",
                  "flex_romanized_native_length")
        ln, lr = len(_letters(nat)) + sum(unicodedata.category(c)[0] == "M" for c in nat), len(_letters(rom))
        if ln:
            key = "rom_native_chars_arab" if L.primary_script == "Arab" else "rom_native_chars_brahmic"
            if L.primary_script != "Latn":
                _band(rep, "rom_native.char_ratio", lr / ln, BANDS[key], "romanized/native letters",
                      "flex_romanized_native_length")
    if itn and rom:
        a, b = digit_groups(itn), digit_groups(rom)
        if sorted(a) != sorted(b):
            rep.add("itn_rom.number", "flex_number_mismatch_review", f"number tokens differ: itn={a} romanized={b}")
        lat = [_clean(t) for t in _tokens(itn) if _is_latin_token(t)]
        if lat:
            have = Counter(_clean(t) for t in _tokens(rom))
            miss = 0
            for t in lat:
                if have[t] > 0:
                    have[t] -= 1
                else:
                    miss += 1
            frac = miss / len(lat)
            bd = BANDS["itn_latin_unmatched"]
            if frac > bd["review"]:
                rep.add("itn_rom.english", "flex_itn_romanized_content_review", f"{frac:.2f} of ITN Latin tokens absent from romanized")
            elif frac > bd["warn"]:
                rep.add("itn_rom.english", "flex_itn_romanized_content_warn", f"{frac:.2f} of ITN Latin tokens absent from romanized")
    return rep


def validate_targets(lang: str, targets: Mapping[str, Mapping], *, model: str = "flex",
                     verbalizer=None, code_switch_allowed: bool = False) -> FlexReport:
    """targets: mode -> {"text": str, "derivation": "human"|"imported_verified"}. Per-target then cross-target checks."""
    rep = FlexReport()
    texts = {}
    for mode, t in targets.items():
        validate_target(t["text"], lang, mode, derivation=t.get("derivation"), model=model,
                        code_switch_allowed=code_switch_allowed, report=rep)
        if mode in MODE_NAMES:
            texts[mode] = t["text"]
    crosscheck(texts, lang, verbalizer=verbalizer, report=rep)
    return rep
