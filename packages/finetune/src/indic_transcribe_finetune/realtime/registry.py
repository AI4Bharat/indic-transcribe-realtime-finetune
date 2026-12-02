"""Registry of the Indic-Transcribe Realtime model contract as the fine-tune runtime uses it.

Languages, prompt indices, the tokenizer lock and the two identity hashes come from the shared contracts package
(``indic_transcribe_contracts.realtime``, contracts 1.0.4 or newer), so a data-gate attestation built by the data
builder and a run inspected here agree. This module adds what only the model runtime needs (attention contexts,
loss settings, evaluation cell names). The literal tables below are the fallback for an environment without the
contracts package and are asserted equal to the contracts values in the tests.

Pure Python: no torch, no NeMo.
"""
from __future__ import annotations

import hashlib
import json

FAMILY = "realtime"
EXPECTED_ARCH = "EncDecHybridRNNTCTCBPEModelWithPrompt"
TARGET = "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt." + EXPECTED_ARCH

#: tokenizer languages IN ORDER. The order is the vocabulary layout (global id = index * 256 + local id): never reorder.
LANGUAGES: tuple[str, ...] = ("as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai", "ml", "mni", "mr", "ne",
                              "or", "pa", "sa", "sat", "sd", "ta", "te", "ur", "en", "bho", "bhb", "bgc", "hne")
VOCAB_PER_LANG = 256
NUM_LANGS = len(LANGUAGES)
VOCAB_SIZE = VOCAB_PER_LANG * NUM_LANGS          # 6912; the shared blank is one extra class
#: index of each language in the 128-slot one-hot language prompt (``model_defaults.prompt_dictionary``)
PROMPT_INDEX: dict[str, int] = {"as": 63, "bn": 36, "brx": 75, "doi": 76, "gu": 42, "hi": 6, "kn": 43, "ks": 79, "kok": 78, "mai": 84, "ml": 44, "mni": 85, "mr": 41, "ne": 46, "or": 59, "pa": 86, "sa": 87, "sat": 88, "sd": 89, "ta": 39, "te": 40, "ur": 37, "en": 0, "bho": 74, "bhb": 73, "bgc": 72, "hne": 77}
NUM_PROMPTS = 128

#: ``encoder.att_context_size``: [left, right] in 80 ms encoder frames; one is sampled per training batch
ATT_CONTEXT_SIZES: tuple[tuple[int, int], ...] = ((96, 47), (96, 23), (96, 15), (96, 7), (96, 3), (96, 1), (96, 0))
LEFT_CONTEXT = 96
LOOKAHEADS: tuple[int, ...] = tuple(r for _, r in ATT_CONTEXT_SIZES)      # right context, largest first
FRAME_MS = 80
ATT_CONTEXT_STYLE = "chunked_limited"
DECODERS: tuple[str, ...] = ("rnnt", "ctc")

#: loss settings of the released model, kept by every fine-tune regime
FASTEMIT_LAMBDA = 0.005
CTC_LOSS_WEIGHT = 0.3
#: encoder width of the released model; NoamAnnealing needs it (used when the model config does not state it)
ENCODER_D_MODEL = 1024

#: sha256 of each language's SentencePiece model (``<hash>_tokenizer.model``) inside the released .nemo
TOKENIZER_SHA256: dict[str, str] = {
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


def tokenizer_file(lang: str) -> str:
    """Contract file name used for a language's SentencePiece model in hashes and reports."""
    return f"{lang}.model"


ROLE_FILES: dict[str, str] = {lang: tokenizer_file(lang) for lang in LANGUAGES}


def chunk_ms(lookahead: int) -> int:
    """Chunk size in ms for a right context of ``lookahead`` frames (47 -> 3840 ms, 0 -> 80 ms)."""
    return (int(lookahead) + 1) * FRAME_MS


def default_lookaheads() -> tuple[int, ...]:
    """Largest, the middle one, smallest."""
    return (LOOKAHEADS[0], LOOKAHEADS[len(LOOKAHEADS) // 2], LOOKAHEADS[-1])


def cell_mode(decoder: str, lookahead: int) -> str:
    """Name of an evaluation condition; with the language it forms a cell ``<lang>|<decoder>-k<lookahead>``."""
    if decoder not in DECODERS:
        raise ValueError(f"unknown decoder {decoder!r}; expected one of {DECODERS}")
    if int(lookahead) not in LOOKAHEADS:
        raise ValueError(f"lookahead {lookahead!r} is not one of the trained right contexts {LOOKAHEADS}")
    return f"{decoder}-k{int(lookahead)}"


def parse_cell_mode(mode: str) -> tuple[str, int]:
    dec, _, k = mode.partition("-k")
    return dec, int(k)


try:      # single source of truth when the contracts package describes this family
    from indic_transcribe_contracts import realtime as _cr
    LANGUAGES, PROMPT_INDEX, TOKENIZER_SHA256 = tuple(_cr.REALTIME_LANGUAGES), dict(_cr.PROMPT_INDEX), dict(_cr.REALTIME_TOKENIZER_SHA256)
    ROLE_FILES = {lang: tokenizer_file(lang) for lang in LANGUAGES}
except ImportError:  # pragma: no cover
    _cr = None


def _digest(sha_by_lang) -> str:
    """Same formula as ``indic_transcribe_contracts.realtime.tokenizer_hash``: (language, sha256) pairs in vocabulary order."""
    h = hashlib.sha256()
    for lang in LANGUAGES:
        h.update(lang.encode() + b"\0" + sha_by_lang.get(lang, "").encode() + b"\0")
    return h.hexdigest()


def locked_tokenizer_hash() -> str:
    return _digest(TOKENIZER_SHA256)


def tokenizer_identity(file_sha256) -> tuple[str, list[str]]:
    """(observed hash, problems) for ``{<lang>.model: sha256}`` read from a .nemo, against the lock."""
    seen = {lang: file_sha256[tokenizer_file(lang)] for lang in LANGUAGES if tokenizer_file(lang) in file_sha256}
    problems = []
    for lang in LANGUAGES:
        if lang not in seen:
            problems.append(f"tokenizer model for language {lang!r} not found in the archive")
        elif seen[lang] != TOKENIZER_SHA256[lang]:
            problems.append(f"{tokenizer_file(lang)}: sha256 {seen[lang]} != locked {TOKENIZER_SHA256[lang]}")
    return _digest(seen), problems


def prompt_schema_hash() -> str:
    """Same document as ``indic_transcribe_contracts.realtime.prompt_schema_hash`` (the attestation carries that value)."""
    if _cr is not None:
        return _cr.prompt_schema_hash()
    doc = {"model": FAMILY, "modes": ["native"], "languages": list(LANGUAGES), "prompt_index": PROMPT_INDEX,
           "num_prompts": NUM_PROMPTS, "vocab_per_lang": VOCAB_PER_LANG, "blank_id": VOCAB_PER_LANG, "lang_field": "target_lang"}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
