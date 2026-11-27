"""Text normaliser of the realtime family: make the target what the released model writes for that audio.

The released realtime model emits letters and spaces only (English in lower case), plus the apostrophe in the six
languages of ``contracts.realtime.APOSTROPHE_LANGUAGES``. It never emits other punctuation, digits or Latin letters in a
non-English language, even in the languages whose 256-piece vocabulary happens to hold such pieces. The normaliser
therefore follows the model's output convention, not tokenizer coverage.

It does only what cannot change the words that were spoken, and records every edit as an ``Op`` (same trace format and
step semantics as ``normalize.py``: offsets are code-point offsets into that step's input):

  1 invisible  BOM, bidi controls, ZWSP, word joiner, soft hyphen, variation selectors are removed
  2 apostrophe look-alike apostrophes that NFKC would mangle or that are letters (U+02BC, U+00B4, U+FF07) become U+0027;
               double primes (which NFKC would turn into two primes) become a double quote
  3 nfkc       NFKC per whitespace-delimited token: the tokenizer applies NFKC itself, so the stored target is made the
               fixed point (ligatures, full-width forms, presentation forms; composed forms stay NFC). A non-letter that
               NFKC would turn INTO letters (trade mark sign -> "tm") is left alone: the row is quarantined instead
  4 case       English only: lower case (the tokenizer folds case, the model's English output is lower case)
  5 punct      every punctuation mark and every symbol that is not read aloud becomes a space, in every language.
               Apostrophe between two letters: kept (as U+0027) in an apostrophe language, DELETED elsewhere so the
               word stays one word. Every single-quote-like mark counts as an apostrophe there (U+2019, U+2018, U+201B,
               U+201A, U+2032, U+2035, U+275B, U+275C, U+05F3, U+055A-U+055C, U+2039, U+203A, grave); an opening one that a
               closing mark follows later is flagged ``ambiguous_apostrophe`` instead. Apostrophe at the end of a word: kept in an apostrophe language unless it closes
               a quotation, a space elsewhere
  6 settle     a ZWJ / ZWNJ that does not stand between two letters or marks is removed (what an emoji sequence or a
               stripped mark leaves behind), then NFKC again per token (a deleted apostrophe or joiner can leave two
               combining marks side by side, which NFC composes). This makes the normaliser idempotent
  7 space      runs of white space collapse to one space, edges are trimmed

It never touches: letters and combining marks, digits, symbols that are read aloud (currency, percent, maths, ``& @ #``),
annotation markup (``[ ] { } < > ( ) *`` and every other Ps / Pe bracket, ``contracts.realtime.is_markup_char``), ZWJ and ZWNJ between letters. Those are decisions about content, so the row is quarantined with a
reason code by the text stage instead (``RealtimeTextNormalizer``); the text is left as it is.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unicodedata
from pathlib import Path

from indic_transcribe_contracts import realtime as rt

from .normalize import _INVISIBLE, _SPACES, JOINERS, NormResult, Op, _charmap, _space

#: apostrophes and closing single quotes: an apostrophe after a letter (inside or at the end of a word)
_APOSTROPHE_LIKE = frozenset("'\u2019\u2032`\u055a\u275c\u05f3\u055b\u055c\u203a")
#: opening single quotes. Between two letters they are apostrophes too (a quote opens after a space), unless a closing
#: mark follows later in the text: then "opening quote typed without its space" cannot be told from "apostrophe", and
#: the row is flagged ``ambiguous_apostrophe`` instead of guessed
_OPENING_QUOTE = frozenset("\u2018\u201a\u201b\u2035\u275b\u2039")
_SINGLE_QUOTE_LIKE = _APOSTROPHE_LIKE | _OPENING_QUOTE
#: apostrophe look-alikes that must be mapped BEFORE NFKC: U+02BC is a letter (Lm), NFKC turns U+00B4 into space + U+0301.
#: Double primes are double quotes: NFKC would turn them into two primes, that is two apostrophes
_APOSTROPHE_PRE = {"ʼ": "'", "´": "'", "＇": "'", "\u2033": '"', "\u2034": '"', "\u2036": '"', "\u2037": '"'}
_VARIATION_SELECTORS = {"︎": "variation_selector_removed", "️": "variation_selector_removed"}
AMBIGUOUS_APOSTROPHE = "ambiguous_apostrophe"


def _is_space(ch: str) -> bool:
    return ch in _SPACES or ch.isspace()


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM"


def _tokenwise(text: str, step: str, fn, rule: str) -> tuple[str, list[Op]]:
    out, ops, i, n = [], [], 0, len(text)
    while i < n:
        if _is_space(text[i]):
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and not _is_space(text[j]):
            j += 1
        tok = text[i:j]
        new = fn(tok)
        if new != tok:
            ops.append(Op(step, "replace", i, j, tok, new, rule))
        out.append(new)
        i = j
    return "".join(out), ops


def _nfkc(tok: str) -> str:
    """NFKC of one token, leaving alone every non-letter that NFKC would rewrite into letters."""
    if not any(rt.nfkc_invents_letters(c) for c in tok):
        return unicodedata.normalize("NFKC", tok)
    out, seg = [], []
    for c in tok:
        if rt.nfkc_invents_letters(c):
            out.append(unicodedata.normalize("NFKC", "".join(seg)) + c)
            seg = []
        else:
            seg.append(c)
    return "".join(out) + unicodedata.normalize("NFKC", "".join(seg))


def _stray_joiners(text: str) -> tuple[str, list[Op]]:
    """Remove a ZWJ / ZWNJ that is not between two letters or marks: it joins nothing (emoji sequences, word edges)."""
    out, ops, n = [], [], len(text)
    for i, ch in enumerate(text):
        if ch in JOINERS and not (0 < i < n - 1 and _is_letter(text[i - 1]) and _is_letter(text[i + 1])):
            ops.append(Op("invisible", "delete", i, i + 1, ch, "", "stray_joiner_removed"))
        else:
            out.append(ch)
    return "".join(out), ops


def _is_strippable(ch: str) -> bool:
    """Punctuation, or a symbol that is neither read aloud nor annotation markup."""
    if unicodedata.category(ch)[0] not in "PS":
        return False
    return not rt.is_spoken_symbol(ch) and not rt.is_markup_char(ch)


def _punct(text: str, lang: str) -> tuple[str, list[Op], set[str]]:
    keep_apostrophe = lang in rt.APOSTROPHE_LANGUAGES
    out, ops, flags, n = [], [], set(), len(text)
    letter_at = lambda k: 0 <= k < n and _is_letter(text[k])
    # positions of word-final apostrophe candidates (letter before, no letter after)
    finals = [i for i, ch in enumerate(text) if ch in _SINGLE_QUOTE_LIKE and letter_at(i - 1) and not letter_at(i + 1)]
    open_quote = False
    for i, ch in enumerate(text):
        if not _is_strippable(ch):
            out.append(ch)
            continue
        prev_letter, next_letter = letter_at(i - 1), letter_at(i + 1)
        repl = " "
        if ch in _OPENING_QUOTE and prev_letter and next_letter and any(j > i for j in finals):
            flags.add(AMBIGUOUS_APOSTROPHE)                              # a quotation opened without a space, or an apostrophe?
            open_quote, rule = True, "quote_removed"
        elif ch in _SINGLE_QUOTE_LIKE and prev_letter and next_letter:   # inside a word: an apostrophe, whatever its shape
            if keep_apostrophe:
                if ch != "'":
                    ops.append(Op("punct", "replace", i, i + 1, ch, "'", "apostrophe_to_ascii"))
                out.append("'")
                continue
            repl, rule = "", "apostrophe_removed_word_joined"           # never split a word in two
        elif ch in _APOSTROPHE_LIKE and prev_letter:                     # end of a word
            if keep_apostrophe and not open_quote:
                if ch != "'":
                    ops.append(Op("punct", "replace", i, i + 1, ch, "'", "apostrophe_to_ascii"))
                out.append("'")
                continue
            if keep_apostrophe and any(j > i for j in finals):           # which one closes the quotation? undecidable
                flags.add(AMBIGUOUS_APOSTROPHE)
            open_quote = False
            rule = "quote_removed" if keep_apostrophe else "apostrophe_removed"
        elif ch in _APOSTROPHE_LIKE or ch in _OPENING_QUOTE:
            if next_letter:
                open_quote = True
            rule = "quote_removed"
        else:
            rule = "punctuation_removed"
        ops.append(Op("punct", "replace" if repl else "delete", i, i + 1, ch, repl, rule))
        out.append(repl)
    return "".join(out), ops, flags


def normalize_realtime(raw: str, lang: str, zwnj: str = "keep") -> NormResult:
    """Normalise one realtime transcript of ``lang``. Deterministic and idempotent; the caller keeps ``raw``.
    ``zwnj="delete"`` (opt-in, ``text.zwnj: delete``) removes U+200C, joining its neighbours; default keeps it.
    ``flags`` may hold ``ambiguous_apostrophe``: the text stage quarantines such a row."""
    if lang not in rt.PROMPT_INDEX:
        raise ValueError(f"language {lang!r} is not supported by realtime")
    res = NormResult(raw)
    t = raw
    inv = {**_INVISIBLE, **_VARIATION_SELECTORS}
    t, ops = _charmap(t, "invisible", {c: "" for c in inv if c in t}, lambda ch: inv[ch])
    res.ops += ops
    if zwnj == "delete" and "‌" in t:
        t, ops = _charmap(t, "joiner", {"‌": ""}, lambda ch: "zwnj_deleted")
        res.ops += ops
    t, ops = _charmap(t, "apostrophe", {c: v for c, v in _APOSTROPHE_PRE.items() if c in t}, lambda ch: "double_prime_to_quote" if _APOSTROPHE_PRE[ch] == '"' else "apostrophe_variant_to_ascii")
    res.ops += ops
    t, ops = _tokenwise(t, "nfkc", _nfkc, "nfkc")
    res.ops += ops
    if lang == "en":
        t, ops = _tokenwise(t, "case", str.lower, "lowercase")
        res.ops += ops
        t, ops = _tokenwise(t, "nfkc", _nfkc, "nfkc")   # lower-casing can decompose
        res.ops += ops
    t, ops, flags = _punct(t, lang)
    res.ops += ops
    res.flags |= flags
    # after punctuation: a joiner next to a mark that was just stripped (U+02BC is a letter until it is mapped and
    # stripped) is now at a word edge; a deleted apostrophe or joiner can leave two combining marks adjacent, which NFC
    # composes. Both are settled here, so a second pass finds nothing to do.
    t, ops = _stray_joiners(t)
    res.ops += ops
    t, ops = _tokenwise(t, "settle", _nfkc, "nfkc")
    res.ops += ops
    t, ops = _space(t)
    res.ops += ops
    res.text = t
    return res


def has_latin(text: str) -> bool:
    return any(rt.is_latin_letter(c) for c in text)


# ------------------------------------------------------------------------------------------ revision of these rules
#: everything outside this file that decides what the normaliser does: rule tables and functions of the contracts
#: package, helpers shared with the Core/Flex normaliser. This file is hashed whole.
_CONTRACT_TABLES = ("APOSTROPHE_LANGUAGES", "MARKUP_CHARS", "QUOTES_IN_PS_PE", "_SPOKEN_EXTRA", "_NOT_SPOKEN")
_CONTRACT_FUNCTIONS = ("is_spoken_symbol", "nfkc_invents_letters", "is_markup_char", "is_latin_letter")
_LOCAL_TABLES = ("_APOSTROPHE_LIKE", "_OPENING_QUOTE", "_SINGLE_QUOTE_LIKE", "_APOSTROPHE_PRE", "_VARIATION_SELECTORS",
                 "_INVISIBLE", "_SPACES", "JOINERS")
_LOCAL_FUNCTIONS = ("_is_space", "_is_letter", "_tokenwise", "_nfkc", "_stray_joiners", "_is_strippable", "_punct",
                    "normalize_realtime", "_charmap", "_space")


def _canonical(v) -> str:
    if isinstance(v, (set, frozenset)):
        v = sorted(v)
    elif isinstance(v, dict):
        v = sorted(v.items())
    elif isinstance(v, tuple):
        v = list(v)
    return json.dumps(v, ensure_ascii=True)


def _source(obj) -> str:
    return inspect.getsource(obj).replace("\r\n", "\n")


def normalizer_fingerprint() -> str:
    """16 hex digits of sha256 over this file, the helpers it calls and the contracts rule tables it reads (live values,
    so a change anywhere in them gives a different fingerprint). The Python Unicode database is NOT included."""
    me = sys.modules[__name__]
    h = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    for name in _LOCAL_TABLES:
        h.update(f"\0data.{name}=".encode() + _canonical(getattr(me, name)).encode())
    for name in _LOCAL_FUNCTIONS:
        h.update(f"\0data.{name}:".encode() + _source(getattr(me, name)).encode())
    for name in _CONTRACT_TABLES:
        h.update(f"\0contracts.{name}=".encode() + _canonical(getattr(rt, name)).encode())
    for name in _CONTRACT_FUNCTIONS:
        h.update(f"\0contracts.{name}:".encode() + _source(getattr(rt, name)).encode())
    h.update(b"\0contracts.languages=" + _canonical(list(rt.PROMPT_INDEX)).encode())
    return h.hexdigest()[:16]


try:
    #: the revision these rules record in every row and attestation: computed, never typed by hand
    REALTIME_NORMALIZER_REVISION = f"{rt.NORMALIZER_VERSION}+{normalizer_fingerprint()}"
except OSError:   # installed without source files: the fingerprint cannot be computed, realtime recipes are refused
    REALTIME_NORMALIZER_REVISION = f"{rt.NORMALIZER_VERSION}+unavailable"


def revision_problem() -> str | None:
    """None when the computed revision equals the contracts pin; else what to do about it."""
    if REALTIME_NORMALIZER_REVISION == rt.NORMALIZER_REVISION:
        return None
    return (f"the realtime text normaliser of this installation has revision {REALTIME_NORMALIZER_REVISION!r}, the "
            f"contracts package pins {rt.NORMALIZER_REVISION!r}. Install matching versions of indic-transcribe-data and "
            "indic-transcribe-contracts. If you changed the normaliser on purpose: set NORMALIZER_FINGERPRINT in "
            "contracts/realtime.py to the new fingerprint, bump NORMALIZER_VERSION, rebuild schemas and lock")
