"""NFC-only text normalisation with per-(language, script) profiles and a sequential edit trace.

Principles: NFC never NFKC (except the explicit Urdu presentation-form rule on a closed code-point range); every change
is an `Op`; the raw string is always kept by the caller; nothing that is a letter or a combining mark is ever deleted
without an approved rule (the Urdu tatweel is a Lm-class joiner and has one); normalisation must be idempotent.

Steps (each op's offsets are code-point offsets into that step's INPUT string, so applying the steps in order replays
the whole trace):  1 invisible  2 nfc  3 punct  4 space  5 profile.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

NORMALIZER_REVISION = "itdb-nfc-v2"   # v2: ZWJ/ZWNJ preserved (v1 deleted them)

# Step 1: characters removed (recorded): BOM, bidi controls, ZWSP, word joiner, soft hyphen.
# ZWJ (U+200D) and ZWNJ (U+200C) are NOT removed: they carry orthographic / morphological meaning (Indic conjunct
# control, Perso-Arabic morphology). The released tokenizer cannot represent them (ZWJ encodes to <unk>, ZWNJ decodes as a
# space; both measured), so ScriptAwareNormalizer quarantines such rows with the original text and trace intact instead of
# silently packing an altered target. An approved corrected target must be supplied explicitly to get such a row packed.
JOINERS = ("\u200d", "\u200c")
_INVISIBLE = {
    "\ufeff": "bom_removed", "\u200e": "bidi_control_removed", "\u200f": "bidi_control_removed",
    "\u061c": "bidi_control_removed", "\u200b": "zero_width_space_removed", "\u2060": "word_joiner_removed",
    "\u00ad": "soft_hyphen_removed",
    **{chr(c): "bidi_control_removed" for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))},
}

# Step 3: punctuation the released tokenizer cannot encode (each key measured to produce <unk>) -> ASCII.
_PUNCT = {
    "\u0964": ".", "\u0965": ".", "\u06d4": ".",                       # danda, double danda, Arabic full stop
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
}
_PUNCT_RULE = {"\u0964": "danda_to_period", "\u0965": "danda_to_period", "\u06d4": "arabic_full_stop_to_period"}

_SPACE_CODEPOINTS = [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xA0, 0x85]
_SPACES = {chr(c) for c in _SPACE_CODEPOINTS}

RUPEE = "\u20b9"


@dataclass
class Op:
    step: str
    op: str          # delete | replace
    start: int
    end: int
    before: str
    after: str
    rule: str

    def to_dict(self) -> dict:
        return {"step": self.step, "op": self.op, "start": self.start, "end": self.end,
                "before": self.before, "after": self.after, "rule": self.rule}


@dataclass
class NormResult:
    text: str
    ops: list[Op] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)

    @property
    def changed(self) -> bool:
        return bool(self.ops)


def profile_id(lang: str, script: str) -> str:
    return f"{lang}-{script}"


def _charmap(text: str, step: str, table: dict[str, str], rules) -> tuple[str, list[Op]]:
    out, ops = [], []
    for i, ch in enumerate(text):
        if ch in table:
            rep = table[ch]
            rule = rules(ch) if callable(rules) else rules
            ops.append(Op(step, "delete" if rep == "" else "replace", i, i + 1, ch, rep, rule))
            out.append(rep)
        else:
            out.append(ch)
    return "".join(out), ops


def _nfc(text: str) -> tuple[str, list[Op]]:
    out, ops, i, n = [], [], 0, len(text)
    while i < n:
        if text[i] in _SPACES or text[i].isspace():
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and not (text[j] in _SPACES or text[j].isspace()):
            j += 1
        tok = text[i:j]
        nt = unicodedata.normalize("NFC", tok)
        if nt != tok:
            ops.append(Op("nfc", "replace", i, j, tok, nt, "nfc"))
        out.append(nt)
        i = j
    return "".join(out), ops


def _space(text: str) -> tuple[str, list[Op]]:
    out, ops = [], []
    i, n = 0, len(text)
    # trim + collapse; every changed run is one op
    k = 0
    while i < n:
        if text[i] in _SPACES or text[i] == " ":
            j = i
            while j < n and (text[j] in _SPACES or text[j] == " "):
                j += 1
            run = text[i:j]
            edge = i == 0 or j == n
            new = "" if edge else " "
            if run != new:
                ops.append(Op("space", "delete" if new == "" else "replace", i, j, run, new,
                              "trim_whitespace" if edge else "collapse_whitespace"))
            out.append(new)
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out), ops


def _profile(text: str, lang: str, script: str) -> tuple[str, list[Op]]:
    ops: list[Op] = []
    if lang == "ur" and script == "Arab":
        out = []
        for i, ch in enumerate(text):
            cp = ord(ch)
            if ch == "\u0640":
                ops.append(Op("profile", "delete", i, i + 1, ch, "", "urdu_tatweel_removed"))
            elif 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
                rep = unicodedata.normalize("NFKC", ch)
                ops.append(Op("profile", "replace", i, i + 1, ch, rep, "urdu_presentation_form"))
                out.append(rep)
            else:
                out.append(ch)
        return "".join(out), ops
    return text, ops   # every other profile is NFC-only; ks keeps all marks (D: strip_diacritics false)


def normalize_text(raw: str, lang: str, script: str, *, rupee_policy: str = "review") -> NormResult:
    """Normalise one transcript. `script` is the row's script (e.g. Deva, Arab, Latn)."""
    res = NormResult(raw)
    t = raw
    t, ops = _charmap(t, "invisible", {c: "" for c in _INVISIBLE if c in t}, lambda ch: _INVISIBLE[ch])
    res.ops += ops
    t, ops = _nfc(t)
    res.ops += ops
    tbl = {c: v for c, v in _PUNCT.items() if c in t}
    t, ops = _charmap(t, "punct", tbl, lambda ch: _PUNCT_RULE.get(ch, "typographic_to_ascii"))
    res.ops += ops
    if RUPEE in t:
        res.flags.add("rupee_sign")
        if rupee_policy == "review":
            t, ops = _charmap(t, "punct", {RUPEE: ""}, "rupee_sign_removed_flagged")
            res.ops += ops
    t, ops = _space(t)
    res.ops += ops
    t, ops = _profile(t, lang, script)
    res.ops += ops
    t, ops = _nfc(t)     # profile deletions can bring marks together: re-compose (keeps NFC a fixed point)
    res.ops += ops
    t, ops = _space(t)   # ... and can leave double spaces
    res.ops += ops
    res.text = t
    return res
