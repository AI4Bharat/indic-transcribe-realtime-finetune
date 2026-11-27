"""Exact language registries for the released models (frozen v1 inventory)."""
from __future__ import annotations

from dataclasses import dataclass

from .scripts import SCRIPTS

CORE_LANGUAGES: tuple[str, ...] = tuple(
    "as bn brx doi gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur en bho bhb".split()
)
FLEX_LANGUAGES: tuple[str, ...] = CORE_LANGUAGES + ("hne", "bgc")
# Realtime: the same 27 languages as flex, in the order of the released model's ``tokenizer.langs`` (bgc before hne).
# The order is the per-language vocabulary offset order (global id = index * 256 + local id): never reorder.
REALTIME_LANGUAGES: tuple[str, ...] = CORE_LANGUAGES + ("bgc", "hne")

MODELS: tuple[str, ...] = ("core", "flex", "realtime")
MODEL_LANGUAGES: dict[str, tuple[str, ...]] = {"core": CORE_LANGUAGES, "flex": FLEX_LANGUAGES,
                                               "realtime": REALTIME_LANGUAGES}


@dataclass(frozen=True)
class Language:
    code: str  # the code used in the <|code|> prompt token
    name: str
    iso639_3: str
    scripts: tuple[str, ...]  # accepted script profile codes (ISO 15924)
    group: str  # language family / group
    digit_sets: tuple[str, ...]  # script-native decimal digit strings (ASCII 0-9 always also exist)
    strip_diacritics: bool = False  # never true in v1 (ks diacritics must be preserved)

    @property
    def primary_script(self) -> str:
        return self.scripts[0]

    @property
    def bcp47(self) -> str:
        return f"{self.code}-{self.primary_script}"

    @property
    def prompt_token(self) -> str:
        return f"<|{self.code}|>"


_ARAB_IN = "٠١٢٣٤٥٦٧٨٩"  # Arabic-Indic digits


def _mk(code, name, iso3, script, group, extra_scripts=()):
    prof = SCRIPTS[script]
    digits = (prof.native_digits,) if prof.native_digits else ()
    if script == "Arab":
        digits = (prof.native_digits, _ARAB_IN)
    for s in extra_scripts:   # secondary scripts contribute their native digits too
        d = SCRIPTS[s].native_digits
        if d and d not in digits:
            digits = digits + (d,)
        if s == "Arab" and _ARAB_IN not in digits:
            digits = digits + (_ARAB_IN,)
    return Language(code, name, iso3, (script,) + tuple(extra_scripts), group, digits)


_LANGS = [
    _mk("as", "Assamese", "asm", "Beng", "indo-aryan"),
    _mk("bn", "Bengali", "ben", "Beng", "indo-aryan"),
    _mk("brx", "Bodo", "brx", "Deva", "tibeto-burman"),
    _mk("doi", "Dogri", "doi", "Deva", "indo-aryan"),
    _mk("gu", "Gujarati", "guj", "Gujr", "indo-aryan"),
    _mk("hi", "Hindi", "hin", "Deva", "indo-aryan"),
    _mk("kn", "Kannada", "kan", "Knda", "dravidian"),
    _mk("ks", "Kashmiri", "kas", "Arab", "indo-aryan"),
    _mk("kok", "Konkani", "kok", "Deva", "indo-aryan"),
    _mk("mai", "Maithili", "mai", "Deva", "indo-aryan"),
    _mk("ml", "Malayalam", "mal", "Mlym", "dravidian"),
    _mk("mni", "Manipuri (Meitei)", "mni", "Mtei", "tibeto-burman"),
    _mk("mr", "Marathi", "mar", "Deva", "indo-aryan"),
    _mk("ne", "Nepali", "nep", "Deva", "indo-aryan"),
    _mk("or", "Odia", "ory", "Orya", "indo-aryan"),
    _mk("pa", "Punjabi", "pan", "Guru", "indo-aryan"),
    _mk("sa", "Sanskrit", "san", "Deva", "indo-aryan"),
    _mk("sat", "Santali", "sat", "Olck", "austroasiatic"),
    _mk("sd", "Sindhi", "snd", "Deva", "indo-aryan", ("Arab",)),
    _mk("ta", "Tamil", "tam", "Taml", "dravidian"),
    _mk("te", "Telugu", "tel", "Telu", "dravidian"),
    _mk("ur", "Urdu", "urd", "Arab", "indo-aryan"),
    _mk("en", "English (Indian)", "eng", "Latn", "germanic"),
    _mk("bho", "Bhojpuri", "bho", "Deva", "indo-aryan"),
    _mk("bhb", "Bhili", "bhb", "Deva", "indo-aryan"),
    _mk("hne", "Chhattisgarhi", "hne", "Deva", "indo-aryan"),
    _mk("bgc", "Haryanvi", "bgc", "Deva", "indo-aryan"),
]

LANGUAGES: dict[str, Language] = {lang.code: lang for lang in _LANGS}
assert set(LANGUAGES) == set(FLEX_LANGUAGES) == set(REALTIME_LANGUAGES) and len(FLEX_LANGUAGES) == 27 and len(CORE_LANGUAGES) == 25

GROUPS: tuple[str, ...] = tuple(sorted({lang.group for lang in _LANGS}))


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(f"unknown language code {code!r}") from None


def languages_for(model: str) -> tuple[str, ...]:
    try:
        return MODEL_LANGUAGES[model]
    except KeyError:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}") from None


def is_supported(code: str, model: str) -> bool:
    return code in languages_for(model)


def expected_scripts(code: str, mode: str = "native") -> tuple[str, ...]:
    """Script profiles a transcript in (language, mode) may contain.

    native: the language's script(s). itn: those plus Latin (English words,
    Latin numerals/entities). romanized: Latin only.
    """
    lang = get_language(code)
    if mode == "native":
        return lang.scripts
    if mode == "itn":
        return tuple(dict.fromkeys(lang.scripts + ("Latn",)))
    if mode == "romanized":
        return ("Latn",)
    raise ValueError(f"unknown mode {mode!r}")
