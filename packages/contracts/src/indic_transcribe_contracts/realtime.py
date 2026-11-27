"""Contracts of the ``realtime`` family (Indic-Transcribe Realtime, added in 1.0.4).

The released model is a cache-aware FastConformer with hybrid RNNT + CTC heads, ASR only, native script only. It differs
from Core/Flex in three ways that matter to data:

* **Tokenizer.** One SentencePiece BPE model per language (27 models, 256 pieces each, normaliser ``nmt_nfkc_cf``, piece 0
  is ``<unk>``). There is no shared vocabulary and no control tokens. A transcript is encoded with the model of its own
  language; the model-side ("multisoftmax") global id is ``language index * 256 + local id`` with the language order of
  ``REALTIME_LANGUAGES``. The blank is the shared class 256.
* **Language selection.** No prompt tokens. The manifest field ``target_lang`` selects the language; training turns it
  into a one-hot prompt index (``PROMPT_INDEX``, 128 slots) and into the tokenizer key.
* **Text contract.** A training target is what the released model writes for that audio, not what the tokenizer could
  encode: letters and spaces in every language (English lower-case), plus the apostrophe in the six languages where
  the model emits it. No other punctuation, no digits, no Latin in a non-English row, even where a vocabulary happens
  to hold such pieces (English, Bhojpuri, Bhili). ``check_realtime_text`` holds the tokenizer-free rules;
  ``RealtimeTokenizerGate`` is the zero-``<unk>`` / round-trip gate against the locked models.

Every table in this module was measured on the released tokenizer files and is asserted against them in
``tests/test_realtime.py`` (the tests skip when the files are not available).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

from .languages import REALTIME_LANGUAGES
from .scripts import SCRIPTS
from .text_checks import TextCheck, check_target_text
from .tokenizer_lock import GateResult, sha256_file

MODEL = "realtime"

# ---------------------------------------------------------------------------------------------------- model constants
VOCAB_PER_LANG = 256                      # pieces per language, ``<unk>`` included
NUM_LANGS = len(REALTIME_LANGUAGES)       # 27
UNK_ID = 0                                # local id of ``<unk>`` in every language
BLANK_ID = VOCAB_PER_LANG                 # shared blank class (local id 256)
MULTISOFTMAX_VOCAB = VOCAB_PER_LANG * NUM_LANGS   # 6912 global ids, blank excluded
NUM_PROMPTS = 128                         # width of the one-hot language prompt
LANG_FIELD = "target_lang"                # manifest field that selects tokenizer and prompt (train_ds.lang_field)
#: Revision of the realtime text-normaliser RULES (data builder, ``text/realtime.py``): a readable version plus a
#: fingerprint. The data builder computes the fingerprint itself (``text.realtime.normalizer_fingerprint``: sha256 of the
#: normaliser's source, of the helpers it calls and of the rule tables here, such as ``APOSTROPHE_LANGUAGES``,
#: ``MARKUP_CHARS`` and the spoken-symbol table) and records the computed revision in every row and attestation. It
#: refuses a realtime recipe when its computed revision differs from this pin, so a behaviour change cannot ship
#: without a new revision here. ``validate_attestation`` refuses any other revision: datasets normalised under other
#: rules must be rebuilt. To change the rules: edit, run the data tests, copy the fingerprint they print into
#: ``NORMALIZER_FINGERPRINT``, bump ``NORMALIZER_VERSION``, then ``itcontracts build-schemas && itcontracts build-lock``.
#: Not covered: the Unicode database of the Python that runs the builder (NFKC and character categories come from it).
NORMALIZER_VERSION = "itdb-rt-v2"
NORMALIZER_FINGERPRINT = "1dfc4ae5dfb7ddb3"
NORMALIZER_REVISION = f"{NORMALIZER_VERSION}+{NORMALIZER_FINGERPRINT}"
MAX_TRANSCRIPT_TOKENS = 1000              # the training dataset drops samples with more tokens than this

#: language code -> prompt index, copied from ``train_ds.prompt_dictionary`` of the released ``model_config.yaml``
PROMPT_INDEX: dict[str, int] = {
    "as": 63, "bn": 36, "brx": 75, "doi": 76, "gu": 42, "hi": 6, "kn": 43, "ks": 79, "kok": 78, "mai": 84, "ml": 44,
    "mni": 85, "mr": 41, "ne": 46, "or": 59, "pa": 86, "sa": 87, "sat": 88, "sd": 89, "ta": 39, "te": 40, "ur": 37,
    "en": 0, "bho": 74, "bhb": 73, "bgc": 72, "hne": 77,
}
assert tuple(PROMPT_INDEX) == REALTIME_LANGUAGES and len(set(PROMPT_INDEX.values())) == NUM_LANGS
assert all(0 <= v < NUM_PROMPTS for v in PROMPT_INDEX.values())


def token_id_offset(lang: str) -> int:
    """Offset of ``lang``'s 256 ids in the model's global id space."""
    return REALTIME_LANGUAGES.index(_known(lang)) * VOCAB_PER_LANG


def _known(lang: str) -> str:
    if lang not in PROMPT_INDEX:
        raise ValueError(f"language {lang!r} is not supported by realtime")
    return lang


# ------------------------------------------------------------------------------------------------------ tokenizer lock
#: One file per language under ``<dir>/<lang>/tokenizer.model`` (what ``hub.extract_tokenizer(..., "realtime")`` writes).
TOKENIZER_FILE = "tokenizer.model"

#: sha256 of the 27 SentencePiece models embedded in the released ``indic_transcribe_rt.nemo``.
REALTIME_TOKENIZER_SHA256: dict[str, str] = {
    "as": "ddf2634eba994fed43b3dd9fb591ccda494f9cf3d19768cd2c4b8d0f834c85de",
    "bn": "4a987b6323709f953535a3c36eeef24e4f94110765ad87fe30c208ff00b9ff2c",
    "brx": "40079256cbaf789f78d1bc6488af4093af7572334908f6633727bf0589dc7349",
    "doi": "9b02f7414a855de4ad04724a42452d7349440f226aba847ea33dd5afa7671846",
    "gu": "462bb2b2e22e94573eeb9c416d3f360d8cae6ae9cdd722f756f4ab116b253e47",
    "hi": "240cee093c7635e65256f74cef6e66012f210d112210d8ffcf2990441be666cd",
    "kn": "ac6058f4f6fc7d59374e47cf4ae510106f4217dfc0d6ce6178109c09454ab02c",
    "ks": "9eed7512746edf90e64351bf05fa1690df1807280a47b99dc18ae88d9463ed3a",
    "kok": "04a86f3d405b47182b942c587484cbbc08b52c26d40dbb6b9e889cd33f8d06f8",
    "mai": "4e9a6ad613b9ac3b923524e23108e7d339d74eed756f08bd77cdf930cec65212",
    "ml": "c7d25359abe29280e0f10763ca87749b353d8622412a5f4aab116ef20723595e",
    "mni": "2e577f4bd1f0e7d755915edf55c36303eb2d65ef07e98f1902af0e967e147e4a",
    "mr": "ee1d3bbd8a09419d830f60ebd8b3b003106c5aa998b2e2ebee1a90cc54cb32fa",
    "ne": "9f1e6cfd471c87b6184edd1fb7d0a46b447dc889b5258b17f7ed7aa9655bd9a6",
    "or": "8b56caf6a827da59f838b2e92b7cca24f217cf2be8e9faac50628b722587a50a",
    "pa": "f9325a604bbbfb2646a970d4ecd7c5b134cc6b83a4e8058eb66d219d26f8c45c",
    "sa": "78c35cbe22ee712ff2a38c1f50002026da46e246f17d7b7d0363242f0aa2856b",
    "sat": "258b6da955bc017683c706c9488baa3b46358e7d1c398cad5ffbc98abe350d41",
    "sd": "8e73b553b10af69ecbd5e34ee2823470e8c2c9005685f423365ae89675628b6c",
    "ta": "cc3d482cae7f0a02ed9648c3b2c92af6f2f0d235ffb745f31a15e11455984828",
    "te": "2830f644d9f4f9519928c7854b89ff56fef9fbe2ccde884bda75264f5510ae28",
    "ur": "4f2d5600f49d2949c75ef838214c816fae92912a252aa6c138635c7374f1f077",
    "en": "e7109c37d438948b5bf12149f97695c554f6da34194ef28d1e56ae3ce6cb6335",
    "bho": "ad77d53740c5cee1d1a926a0e5f2641ca2bbfea2ab91269ac51230c0e4862a69",
    "bhb": "187786bc7bdfec748a5855cc2f90af46f6d7ef5718f51c409d95c5cc164c59b8",
    "bgc": "b7a3d148e3789dcd6876f20ce23e0a60aa9aab61a1e1ccf8f840799d1b11b1de",
    "hne": "3dd99f0c9cb7268ad3bff7068223f42efa24294484a67b2aea7510fab4d1f59c",
}
assert tuple(REALTIME_TOKENIZER_SHA256) == REALTIME_LANGUAGES


def tokenizer_path(directory: str | os.PathLike, lang: str) -> Path:
    return Path(directory) / _known(lang) / TOKENIZER_FILE


def verify_tokenizer_files(file_sha256: dict[str, str]) -> list[str]:
    """Problems for observed ``{language: sha256 of its SentencePiece model}`` ([] = the locked release)."""
    problems = []
    for lang, expected in REALTIME_TOKENIZER_SHA256.items():
        got = file_sha256.get(lang)
        if got is None:
            problems.append(f"missing {lang}/{TOKENIZER_FILE}")
        elif got != expected:
            problems.append(f"{lang}/{TOKENIZER_FILE}: sha256 {got} != locked {expected}")
    extra = sorted(set(file_sha256) - set(REALTIME_TOKENIZER_SHA256))
    if extra:
        problems.append(f"unexpected tokenizer language(s) {extra}: the released model has exactly {NUM_LANGS}")
    return problems


def verify_tokenizer_dir(directory: str | os.PathLike) -> list[str]:
    """Problems for a ``<dir>/<lang>/tokenizer.model`` directory ([] = locked tokenizers verified)."""
    d = Path(directory)
    seen = {lang: sha256_file(tokenizer_path(d, lang)) for lang in REALTIME_LANGUAGES if tokenizer_path(d, lang).is_file()}
    return verify_tokenizer_files(seen)


def tokenizer_hash() -> str:
    """Single fingerprint of the locked tokenizer identity: the 27 (language, sha256) pairs in vocabulary-offset order."""
    h = hashlib.sha256()
    for lang in REALTIME_LANGUAGES:
        h.update(lang.encode() + b"\0" + REALTIME_TOKENIZER_SHA256[lang].encode() + b"\0")
    return h.hexdigest()


def prompt_schema_hash() -> str:
    """Hash of everything that maps a manifest row to model inputs other than the audio: language order (vocabulary
    offsets), prompt indices, per-language vocabulary size, the language field name and the supported modes."""
    doc = {"model": MODEL, "modes": ["native"], "languages": list(REALTIME_LANGUAGES), "prompt_index": PROMPT_INDEX,
           "num_prompts": NUM_PROMPTS, "vocab_per_lang": VOCAB_PER_LANG, "blank_id": BLANK_ID, "lang_field": LANG_FIELD}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------------------------------------- text contract
#: Languages in which the ASCII apostrophe U+0027 is part of the target. Criterion: the released model emits it there
#: (it is orthographic: word-internal or word-final, for example Assamese, Bodo, Dogri) AND the tokenizer has the piece.
#: Hindi and Bhojpuri have the piece too, but the model never emits it, so it is removed there like everywhere else.
APOSTROPHE_LANGUAGES: tuple[str, ...] = ("as", "brx", "doi", "or", "pa", "en")
#: every language whose tokenizer can encode U+0027 (measured; a superset of ``APOSTROPHE_LANGUAGES``)
APOSTROPHE_ENCODABLE: tuple[str, ...] = ("as", "brx", "doi", "hi", "or", "pa", "en", "bho")

#: Languages whose tokenizer has a piece for the zero-width joiner U+200D. Everywhere else ZWJ is ``<unk>``.
#: The zero-width non-joiner U+200C is representable in NO language: the tokenizer's normaliser turns it into a space.
ZWJ_LANGUAGES: tuple[str, ...] = ("bn", "hi", "kn", "ml", "mr", "or", "te")

#: CTC feasibility: the encoder emits one frame per 80 ms; a row needs at least ``tokens + adjacent repeats`` frames.
FRAME_SEC = 0.08

#: Bracket and emphasis characters that mark annotation in transcripts (``[noise]``, ``<laugh>``, ``{um}``, ``(laughs)``,
#: ``*cough*``). Removing only the brackets would turn the tag into spoken words, so a target that contains one is
#: quarantined, never unwrapped. Parentheses are included: a transcript cannot tell "(laughs)" from a spoken aside.
MARKUP_CHARS = frozenset("[]{}<>*()")
#: Beyond those, EVERY opening or closing bracket (Unicode categories Ps / Pe: ``⟨⟩ 【】 「」 ⸨⸩ ﴾﴿`` ...) is markup too;
#: ``⸨ ⸩`` for example marks uncertain speech. Quotation marks are Pi / Pf and not affected, except these few that
#: Unicode files under Ps / Pe: low-9 and double-prime quotation marks are quotes, stripped like any other.
QUOTES_IN_PS_PE = frozenset("\u201a\u201e\u2e42\u301d\u301e\u301f")


def is_markup_char(ch: str) -> bool:
    """Annotation markup: the ASCII brackets and ``*`` of ``MARKUP_CHARS``, or any Ps / Pe bracket that is not a quote."""
    return ch in MARKUP_CHARS or (unicodedata.category(ch) in ("Ps", "Pe") and ch not in QUOTES_IN_PS_PE)


# % permille & @ # degree numero degC degF, Arabic percent / per-mille / per-ten-thousand
_SPOKEN_EXTRA = frozenset("%\u2030&@#\u00b0\u2116\u2103\u2109\u066a\u0609\u060a")
_NOT_SPOKEN = frozenset("|~") | MARKUP_CHARS                       # Sm characters that are used as punctuation / markup


def is_spoken_symbol(ch: str) -> bool:
    """A symbol that is read aloud (currency, mathematics, percent, ampersand, at, hash, degree): it stands for words
    the transcript does not spell out, so it can be neither kept (unencodable or untrained) nor silently removed."""
    if ch in _NOT_SPOKEN:
        return False
    return ch in _SPOKEN_EXTRA or unicodedata.category(ch) in ("Sc", "Sm") or nfkc_invents_letters(ch)


def nfkc_invents_letters(ch: str) -> bool:
    """A non-letter that NFKC (which the tokenizer applies) would rewrite into letters: the trade mark sign becomes "tm",
    the square kg sign "kg". Such a character stands for words; it is neither normalised nor removed, the row is
    quarantined (``symbol_needs_verbalisation``)."""
    if unicodedata.category(ch)[0] in "LMNZC":
        return False
    return any(unicodedata.category(c)[0] == "L" for c in unicodedata.normalize("NFKC", ch))


def is_latin_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L" and SCRIPTS["Latn"].contains(ch)


_REDACTED = re.compile(r"(?<![A-Za-z])REDACTED(?![A-Za-z])", re.IGNORECASE)


def has_redacted(text: str) -> bool:
    """The literal placeholder ``REDACTED`` as a word, in any case (check the RAW transcript: English is lower-cased)."""
    return bool(_REDACTED.search(text))


def check_realtime_text(text: str, lang: str) -> TextCheck:
    """Tokenizer-free contract checks on one realtime target. Returns reason codes.

    On top of the native-mode checks shared with Core (non-empty, NFC, no control characters, no banned tokens, no
    decimal digits, script purity) a realtime target must not contain Latin letters unless the language is English
    (``latin_in_native_target``), symbols that are read aloud (``symbol_needs_verbalisation``) or annotation markup
    (``annotation_markup``, see ``is_markup_char``). Encodability itself is the tokenizer gate's job.
    """
    _known(lang)
    out = check_target_text(text, lang, "native")
    if out.reasons == ["empty_target"]:
        return out
    if lang != "en" and any(is_latin_letter(c) for c in text):
        out.reasons.append("latin_in_native_target")
    if has_redacted(text):   # any case: English targets are lower-cased
        out.reasons.append("redacted_token")
    if any(is_spoken_symbol(c) for c in text):
        out.reasons.append("symbol_needs_verbalisation")
    if any(is_markup_char(c) for c in text):
        out.reasons.append("annotation_markup")
    if any(unicodedata.category(c)[0] in "PS" and not (c == "'" and lang in APOSTROPHE_LANGUAGES)
           and not is_spoken_symbol(c) and not is_markup_char(c) for c in text):
        out.reasons.append("punctuation_in_realtime_target")
    return out


def ctc_frames(duration: float) -> int:
    return int(duration / FRAME_SEC + 1e-9)


def ctc_infeasible(local_ids, duration: float) -> bool:
    """True when the CTC head cannot align the labels: tokens plus adjacent repeats exceed the 80 ms frames."""
    ids = list(local_ids)
    repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return len(ids) + repeats > ctc_frames(duration)


def text_contract() -> dict:
    """The frozen text-contract tables (goes into ``contracts.lock.json``)."""
    return {"punctuation": "strip_all_except_apostrophe_languages", "apostrophe_languages": list(APOSTROPHE_LANGUAGES),
            "zwj_languages": list(ZWJ_LANGUAGES), "frame_sec": FRAME_SEC,
            "markup_chars": "".join(sorted(MARKUP_CHARS)), "markup_categories": ["Ps", "Pe"],
            "quotes_in_ps_pe": "".join(sorted(QUOTES_IN_PS_PE)), "spoken_extra": "".join(sorted(_SPOKEN_EXTRA)),
            "not_spoken": "".join(sorted(_NOT_SPOKEN)), "max_transcript_tokens": MAX_TRANSCRIPT_TOKENS,
            "normalizer_revision": NORMALIZER_REVISION}


# ---------------------------------------------------------------------------------------------------------------- gate
class RealtimeTokenizerGate:
    """Loads the 27 locked SentencePiece models and checks ``(text, lang)``: zero ``<unk>`` and an exact round trip.

    Mirrors ``tokenizer_lock.TokenizerGate`` (``check`` / ``assert_ok`` return the same ``GateResult``); ids are the
    LOCAL ids ``0..255`` the training labels use. ``prompt_ids`` holds the single language prompt index.
    """

    model = MODEL

    def __init__(self, directory: str | os.PathLike, model: str = MODEL, *, verify_lock: bool = True):
        import sentencepiece as spm  # optional dependency (extra: tokenizer)

        if model != MODEL:
            raise ValueError(f"RealtimeTokenizerGate serves the realtime model only, not {model!r}")
        d = Path(directory)
        self.lock_problems = verify_tokenizer_dir(d) if verify_lock else []
        if self.lock_problems:
            raise ValueError("tokenizer does not match the locked release: " + "; ".join(self.lock_problems[:5]))
        self.sp = {lang: spm.SentencePieceProcessor(model_file=str(tokenizer_path(d, lang))) for lang in REALTIME_LANGUAGES}
        for lang, sp in self.sp.items():
            if sp.get_piece_size() != VOCAB_PER_LANG or sp.unk_id() != UNK_ID:
                raise ValueError(f"{lang}: expected {VOCAB_PER_LANG} pieces with <unk> = {UNK_ID}, got "
                                 f"{sp.get_piece_size()} pieces, <unk> = {sp.unk_id()}")
        self.vocab_size = MULTISOFTMAX_VOCAB

    # ---- ids ---------------------------------------------------------------
    def encode(self, text: str, lang: str) -> list[int]:
        """Local ids (0..255) of ``text`` in ``lang``'s own vocabulary, exactly what the training labels are."""
        return list(self.sp[_known(lang)].encode(text))

    def global_ids(self, text: str, lang: str) -> list[int]:
        off = token_id_offset(lang)
        return [off + i for i in self.encode(text, lang)]

    def decode(self, ids, lang: str) -> str:
        ids = [int(i) for i in ids]
        if any(not 0 <= i < VOCAB_PER_LANG for i in ids):
            raise ValueError("token id out of range")
        return self.sp[_known(lang)].decode(ids)

    def unk_codepoints(self, text: str, lang: str) -> list[str]:
        """The distinct characters of ``text`` that ``lang``'s tokenizer cannot encode, as ``U+XXXX``."""
        sp = self.sp[_known(lang)]
        return [f"U+{ord(ch):04X}" for ch in sorted(set(text)) if not ch.isspace() and UNK_ID in sp.encode(ch)]

    # ---- gate ----------------------------------------------------------------
    def check(self, text: str, lang: str, mode: str = "native") -> GateResult:
        """Encode -> ids -> decode round trip plus zero-<unk> check."""
        res = GateResult(ok=False)
        if lang not in PROMPT_INDEX:
            res.reasons.append("language_unsupported_for_model")
            return res
        if mode != "native":
            res.reasons.append("mode_unsupported_for_model")
            return res
        res.prompt_ids = [PROMPT_INDEX[lang]]
        res.ids = self.encode(text, lang)
        res.unk_positions = [k for k, i in enumerate(res.ids) if i == UNK_ID]
        res.n_unk = len(res.unk_positions)
        res.decoded = self.decode(res.ids, lang)
        if res.n_unk:
            res.reasons.append("tokenizer_unk")
        elif res.decoded != text.strip():   # the tokenizer normalises (NFKC, case folding, ZWNJ -> space): not a fixed point
            res.reasons.append("tokenizer_roundtrip_failed")
        if not res.ids:
            res.reasons.append("empty_target")
        res.ok = not res.reasons
        return res

    def assert_ok(self, text: str, lang: str, mode: str = "native") -> GateResult:
        res = self.check(text, lang, mode)
        if not res.ok:
            raise ValueError(f"tokenizer gate failed for lang={lang} mode={mode}: {res.reasons}")
        return res


__all__ = [n for n in dir() if not n.startswith("_")]
