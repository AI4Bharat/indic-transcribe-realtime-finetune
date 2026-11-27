"""Text normalisation for scoring. Profile ``oiwer_compatible_v1`` (documented in docs/finetune/evaluation.md).

Applied identically to references and hypotheses, per (language, mode):

1. strip ``<|...|>`` special-token literals;
2. Unicode NFC;
3. casefold Latin letters only (per character; never Indic/Arabic letters);
4. drop apostrophes (U+0027, U+2019, U+02BC) so "don't" == "dont";
5. every other Unicode punctuation/symbol character (categories P*, S*, which includes the danda
   U+0964/U+0965, the Arabic comma/semicolon/question mark and the Latin marks) becomes a space;
6. collapse whitespace.

Deliberately NOT done: combining marks and ZWJ/ZWNJ are kept (they change Indic orthography; Kashmiri
diacritics must survive, D-decisions "Orthographies"); digits are never converted between scripts or to
words (native-mode numeral policy must not leak into Flex ITN scoring); no transliteration.
Raw (un-normalised) metrics are always reported alongside the normalised ones.
"""
from __future__ import annotations

import re
import unicodedata

PROFILE = "oiwer_compatible_v1"
_SPECIAL = re.compile(r"<\|[^|<>]*\|>")
_APOS = {"'", "’", "ʼ"}
_WS = re.compile(r"\s+")


def _is_latin(ch: str) -> bool:
    cp = ord(ch)
    return (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A) or (0xC0 <= cp <= 0x24F) or (0x1E00 <= cp <= 0x1EFF)


def normalize(text: str | None, lang: str | None = None, mode: str = "native") -> str:
    """Normalise ``text``. ``lang``/``mode`` are accepted so per-language profiles can diverge;
    in profile v1 the rules are uniform across languages (Kashmiri marks are kept for all)."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", _SPECIAL.sub(" ", text))
    out = []
    for ch in t:
        if ch in _APOS:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in "PS":
            out.append(" ")
        elif _is_latin(ch):
            out.append(ch.casefold())
        else:
            out.append(ch)
    return _WS.sub(" ", "".join(out)).strip()
