"""Tokenizer lock and zero-<unk> gate for the released models.

The released models use an aggregate tokenizer: ids [0, 1152) come from the
``spl_tokens`` SentencePiece model (control/language/prompt tokens, differs per
model), ids [1152, 7152) from one shared multilingual SentencePiece model.
Decoding is piece-join (``''.join(pieces).replace('▁', ' ').strip()``), as in
the released ``tokenization_indic_canary.py``.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import policy
from .languages import languages_for
from .modes import PROMPT_LENGTH, modes_for, prompt_tokens

SPL_FILE = "tokenizer_spl_tokens.model"
MULTI_FILE = "tokenizer_multilingual.model"
CONFIG_FILE = "tokenizer_config.json"
CODE_FILE = "tokenization_indic_canary.py"

SPL_SIZE = 1152
MULTI_SIZE = 6000
VOCAB_SIZE = 7152
assert SPL_SIZE + MULTI_SIZE == VOCAB_SIZE == policy.TOKENIZER["expected_vocab_size"]

# sha256 of the released files. The two .model files are the identity of the
# tokenizer; config and code are locked as informational (checked if present).
TOKENIZER_LOCK: dict[str, dict[str, str]] = {
    "core": {
        SPL_FILE: "9284f78edfa1f1ffa27d392ff83808f201159054866e07ea07584254718445b1",
        MULTI_FILE: "caac4b6023fe90422bd2658f89e18b9eda53b78bb54be85a212ebba480dc29bd",
        CONFIG_FILE: "171cea93b631eeaaf468911568602ae9c917dc340de375573244e59fb3c79d3a",
        CODE_FILE: "7dd544fb33112d16312be6093c388e4ea44e218bf4c751919b53ca733e92985e",
    },
    "flex": {
        SPL_FILE: "1fa35f710e3c6ee823923a2454a7ecc5245f3878d5e8ed46c24dfe3170e248f5",
        MULTI_FILE: "caac4b6023fe90422bd2658f89e18b9eda53b78bb54be85a212ebba480dc29bd",
        CONFIG_FILE: "7a1ab1b57c723512d10313953b327449e124c3f9be9273c6ee1bdf219576cf3c",
        CODE_FILE: "7dd544fb33112d16312be6093c388e4ea44e218bf4c751919b53ca733e92985e",
    },
}
REQUIRED_FILES = (SPL_FILE, MULTI_FILE)

#: sha256 of the sentencepiece files EMBEDDED in the released .nemo archives (added in 1.0.3). They differ from the
#: HF-file lock only in piece 0 (`<unk>` vs the HF unk-fix space piece); vocab size, ids, scores and control flags are
#: identical. ``verify_tokenizer_dir`` accepts either variant per file; ``tokenizer_hash`` stays the canonical one.
NEMO_TOKENIZER_SHA256: dict[str, dict[str, str]] = {
    "core": {SPL_FILE: "3fa810f43cc30edc9a4412a49f31151119b597da45781e784527f7ae8d7687a0",
             MULTI_FILE: "ecc9e3ac089156dc93b8af55f90a0f294b446c3303855f261e224073b167f1c4"},
    "flex": {SPL_FILE: "c9832ecf59f4732d8dbd05bfe1cfdb4bd338b246787ce8ebae4c95708fae923c",
             MULTI_FILE: "ecc9e3ac089156dc93b8af55f90a0f294b446c3303855f261e224073b167f1c4"},
}


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tokenizer_dir(directory: str | os.PathLike, model: str) -> list[str]:
    """Return a list of problems (empty = locked tokenizer verified).

    Core/Flex: each file may equal the released HF file (``TOKENIZER_LOCK``) or the variant embedded in the released
    ``.nemo`` (``NEMO_TOKENIZER_SHA256``). Realtime: the 27 per-language models of ``realtime.REALTIME_TOKENIZER_SHA256``.
    """
    if model == "realtime":
        from . import realtime
        return realtime.verify_tokenizer_dir(directory)
    d = Path(directory)
    lock = TOKENIZER_LOCK[model]
    nemo = NEMO_TOKENIZER_SHA256.get(model, {})
    problems = []
    for name, expected in lock.items():
        p = d / name
        if not p.exists():
            if name in REQUIRED_FILES:
                problems.append(f"missing {name}")
            continue
        got = sha256_file(p)
        if got != expected and got != nemo.get(name):
            problems.append(f"{name}: sha256 {got} != locked {expected}")
    return problems


def tokenizer_hash(model: str) -> str:
    """Single fingerprint of the locked tokenizer identity (core/flex: spl + multilingual sha256; realtime: the 27
    per-language models)."""
    if model == "realtime":
        from . import realtime
        return realtime.tokenizer_hash()
    lock = TOKENIZER_LOCK[model]
    h = hashlib.sha256()
    for name in REQUIRED_FILES:
        h.update(name.encode() + b"\0" + lock[name].encode() + b"\0")
    return h.hexdigest()


@dataclass
class GateResult:
    ok: bool
    ids: list[int] = field(default_factory=list)
    prompt_ids: list[int] = field(default_factory=list)
    n_unk: int = 0
    unk_positions: list[int] = field(default_factory=list)
    decoded: str = ""
    reasons: list[str] = field(default_factory=list)


def _squash(text: str) -> str:
    return text.strip()


class TokenizerGate:
    """Loads the locked tokenizer and checks (text, lang, mode) for the given model."""

    def __init__(self, directory: str | os.PathLike, model: str, *, verify_lock: bool = True):
        import sentencepiece as spm  # optional dependency (extra: tokenizer)

        if model not in TOKENIZER_LOCK:
            raise ValueError(f"unknown model {model!r}")
        self.model = model
        d = Path(directory)
        self.lock_problems = verify_tokenizer_dir(d, model) if verify_lock else []
        if self.lock_problems:
            raise ValueError("tokenizer does not match the locked release: " + "; ".join(self.lock_problems))
        self.spl = spm.SentencePieceProcessor(model_file=str(d / SPL_FILE))
        self.multi = spm.SentencePieceProcessor(model_file=str(d / MULTI_FILE))
        self.spl_size = self.spl.get_piece_size()
        self.multi_size = self.multi.get_piece_size()
        self.vocab_size = self.spl_size + self.multi_size
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"vocab size {self.vocab_size} != {VOCAB_SIZE}")
        self.multi_unk = self.multi.unk_id()

    # ---- ids ---------------------------------------------------------------
    def lang_token_id(self, lang: str) -> int:
        return self.spl.piece_to_id(f"<|{lang}|>")

    def encode(self, text: str) -> list[int]:
        return [i + self.spl_size for i in self.multi.encode(text)]

    def decode(self, ids) -> str:
        pieces = []
        for i in ids:
            i = int(i)
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} out of range")
            pieces.append(self.spl.id_to_piece(i) if i < self.spl_size else self.multi.id_to_piece(i - self.spl_size))
        return "".join(pieces).replace("▁", " ").strip()

    def prompt_ids(self, lang: str, mode: str = "native") -> list[int]:
        toks = prompt_tokens(lang, mode, self.model)
        ids = [self.spl.piece_to_id(t) for t in toks]
        if any(i == self.spl.unk_id() for i in ids):
            missing = [t for t, i in zip(toks, ids) if i == self.spl.unk_id()]
            raise ValueError(f"prompt token(s) missing from spl tokenizer: {missing}")
        assert len(ids) == PROMPT_LENGTH
        return ids

    # ---- gate ----------------------------------------------------------------
    def check(self, text: str, lang: str, mode: str = "native") -> GateResult:
        """Encode -> ids -> decode round trip plus zero-<unk> check."""
        res = GateResult(ok=False)
        if lang not in languages_for(self.model):
            res.reasons.append("language_unsupported_for_model")
            return res
        if mode not in modes_for(self.model):
            res.reasons.append("mode_unsupported_for_model")
            return res
        if self.lang_token_id(lang) == self.spl.unk_id():
            res.reasons.append("tokenizer_lang_token_missing")
            return res
        res.prompt_ids = self.prompt_ids(lang, mode)
        res.ids = self.encode(text)
        res.unk_positions = [k for k, i in enumerate(res.ids) if i - self.spl_size == self.multi_unk]
        res.n_unk = len(res.unk_positions)
        res.decoded = self.decode(res.ids)
        if res.n_unk:
            res.reasons.append("tokenizer_unk")
        if res.decoded != _squash(text) and "tokenizer_unk" not in res.reasons:
            res.reasons.append("tokenizer_roundtrip_failed")
        elif res.decoded != _squash(text):
            pass  # a lossy round trip is already explained by the <unk>
        if not res.ids:
            res.reasons.append("empty_target")
        res.ok = not res.reasons
        return res

    def assert_ok(self, text: str, lang: str, mode: str = "native") -> GateResult:
        res = self.check(text, lang, mode)
        if not res.ok:
            raise ValueError(f"tokenizer gate failed for lang={lang} mode={mode}: {res.reasons}")
        return res


def tokenizer_gate(directory: str | os.PathLike, model: str, *, verify_lock: bool = True):
    """The zero-<unk> gate of ``model``: ``TokenizerGate`` for core/flex, ``RealtimeTokenizerGate`` for realtime.
    Both expose ``check(text, lang, mode) -> GateResult`` and ``assert_ok``."""
    if model == "realtime":
        from .realtime import RealtimeTokenizerGate
        return RealtimeTokenizerGate(directory, model, verify_lock=verify_lock)
    return TokenizerGate(directory, model, verify_lock=verify_lock)


def marker_file(model: str) -> str:
    """A file whose presence identifies ``<dir>`` as the tokenizer directory of ``model`` (relative path)."""
    if model == "realtime":
        from .languages import REALTIME_LANGUAGES
        from .realtime import TOKENIZER_FILE
        return f"{REALTIME_LANGUAGES[0]}/{TOKENIZER_FILE}"
    return SPL_FILE


def find_assets_dir(model: str) -> Path | None:
    """Locate released tokenizer files for tests/tools: $INDIC_TRANSCRIBE_TOKENIZER_DIR/<model>,
    else a ``design/assets/<model>`` directory found by walking up from the CWD."""
    marker = marker_file(model)
    env = os.environ.get("INDIC_TRANSCRIBE_TOKENIZER_DIR")
    if env and (Path(env) / model / marker).exists():
        return Path(env) / model
    for base in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        cand = base / "design" / "assets" / model
        if (cand / marker).exists():
            return cand
    return None


__all__ = [n for n in dir() if not n.startswith("_")]
