"""One global character coordinate space for the transcript (DESIGN 1.5.1).

Words are whitespace tokens of the canonical text. Tokens whose comparison view is
empty (lone punctuation) are merged into the neighbouring word so every character
of the transcript belongs to exactly one word span and segment text can always be
sliced from the canonical view.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .types import LongformError, comparison_view

_TOKEN = re.compile(r"\S+")


@dataclass(frozen=True)
class TWord:
    index: int
    char_start: int
    char_end: int
    surface: str
    cmp: str


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple

    @classmethod
    def from_text(cls, text: str) -> "Transcript":
        if unicodedata.normalize("NFC", text) != text:
            raise LongformError("transcript must be NFC-normalised before alignment")
        spans: list[list] = []
        pending_start = None
        for m in _TOKEN.finditer(text):
            cmp = comparison_view(m.group(0))
            if cmp:
                start = pending_start if pending_start is not None else m.start()
                spans.append([start, m.end(), cmp])
                pending_start = None
            elif spans:
                spans[-1][1] = m.end()
            elif pending_start is None:
                pending_start = m.start()
        if not spans:
            raise LongformError("transcript has no alignable words")
        words = tuple(TWord(i, s, e, text[s:e], c) for i, (s, e, c) in enumerate(spans))
        return cls(text, words)

    def slice(self, first: int, last_excl: int) -> str:
        return self.text[self.words[first].char_start:self.words[last_excl - 1].char_end]
