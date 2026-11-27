"""Script profiles: Unicode ranges, digit ranges and purity measurement (D-8, D-9)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

Range = tuple[int, int]


@dataclass(frozen=True)
class ScriptProfile:
    code: str  # ISO 15924
    name: str
    ranges: tuple[Range, ...]
    digit_range: Range | None  # script-native decimal digits, if any

    def contains(self, ch: str) -> bool:
        cp = ord(ch)
        return any(lo <= cp <= hi for lo, hi in self.ranges)

    @property
    def native_digits(self) -> str:
        if self.digit_range is None:
            return ""
        lo, hi = self.digit_range
        return "".join(chr(c) for c in range(lo, hi + 1))


SCRIPTS: dict[str, ScriptProfile] = {
    p.code: p
    for p in (
        ScriptProfile("Deva", "Devanagari", ((0x0900, 0x097F), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF)), (0x0966, 0x096F)),
        ScriptProfile("Beng", "Bengali-Assamese", ((0x0980, 0x09FF),), (0x09E6, 0x09EF)),
        ScriptProfile("Guru", "Gurmukhi", ((0x0A00, 0x0A7F),), (0x0A66, 0x0A6F)),
        ScriptProfile("Gujr", "Gujarati", ((0x0A80, 0x0AFF),), (0x0AE6, 0x0AEF)),
        ScriptProfile("Orya", "Odia", ((0x0B00, 0x0B7F),), (0x0B66, 0x0B6F)),
        ScriptProfile("Taml", "Tamil", ((0x0B80, 0x0BFF),), (0x0BE6, 0x0BEF)),
        ScriptProfile("Telu", "Telugu", ((0x0C00, 0x0C7F),), (0x0C66, 0x0C6F)),
        ScriptProfile("Knda", "Kannada", ((0x0C80, 0x0CFF),), (0x0CE6, 0x0CEF)),
        ScriptProfile("Mlym", "Malayalam", ((0x0D00, 0x0D7F),), (0x0D66, 0x0D6F)),
        ScriptProfile(
            "Arab", "Perso-Arabic",
            ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
            (0x06F0, 0x06F9),  # Extended Arabic-Indic; Arabic-Indic 0660-0669 also recognised as digits
        ),
        ScriptProfile("Olck", "Ol Chiki", ((0x1C50, 0x1C7F),), (0x1C50, 0x1C59)),
        ScriptProfile("Mtei", "Meetei Mayek", ((0xABC0, 0xABFF), (0xAAE0, 0xAAFF)), (0xABF0, 0xABF9)),
        ScriptProfile("Latn", "Latin", ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF), (0x0300, 0x036F)), None),
    )
}


def script_of(ch: str) -> str | None:
    """Script code of a character by range, or None if outside every profile."""
    for code, prof in SCRIPTS.items():
        if prof.contains(ch):
            return code
    return None


def is_decimal_digit(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


def residual_digits(text: str) -> list[str]:
    """Every Unicode decimal digit (category Nd), ASCII included (D-9)."""
    return [c for c in text if is_decimal_digit(c)]


def _letters(text: str):
    # Letters and combining marks carry script; everything else is neutral.
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] == "L":
            yield ch, True
        elif cat[0] == "M":
            yield ch, False
        else:
            yield ch, None


@dataclass(frozen=True)
class PurityReport:
    letters: int
    in_script: int
    fraction: float
    max_unexpected_run: int  # longest run of consecutive unexpected-script graphemes


def script_purity(text: str, expected_scripts: tuple[str, ...]) -> PurityReport:
    """Fraction of letters/marks inside ``expected_scripts`` and the longest
    unexpected run. A run counts base letters (marks attach, neutrals break it)."""
    profs = [SCRIPTS[s] for s in expected_scripts]
    total = inside = 0
    run = max_run = 0
    for ch, is_base in _letters(text):
        if is_base is None:
            run = 0
            continue
        total += 1
        ok = any(p.contains(ch) for p in profs)
        if ok:
            inside += 1
            run = 0
        elif is_base:
            run += 1
            max_run = max(max_run, run)
    frac = inside / total if total else 1.0
    return PurityReport(total, inside, frac, max_run)
