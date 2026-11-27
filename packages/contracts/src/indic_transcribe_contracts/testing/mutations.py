"""Deterministic mutation generator: every mutant it yields must be rejected.

Single-field mutations are derived from the JSON Schema itself (delete required
keys, wrong types, out-of-range numbers, bad enum/pattern/length values, unknown
keys, key typos) plus hand-written semantic mutations for cross-field rules.
Compound mutants apply two or three single mutations at unrelated paths.
"""
from __future__ import annotations

import copy
import itertools
import json
import random
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from ..schemas import load_schema

Path = tuple


@dataclass(frozen=True)
class Mutant:
    name: str
    doc: Any
    kwargs: tuple = ()  # extra validator kwargs as sorted items, e.g. (("model", "core"),)

    def kw(self) -> dict:
        return dict(self.kwargs)


# ----------------------------------------------------------------------- helpers
def _sub(schema: dict, path: Path) -> dict:
    s = schema
    for key in path:
        if not isinstance(s, dict):
            return {}
        if isinstance(key, int):
            s = s.get("items", {})
        elif "properties" in s and key in s["properties"]:
            s = s["properties"][key]
        else:
            ap = s.get("additionalProperties")
            s = ap if isinstance(ap, dict) else {}
    return s


def _walk(doc, path: Path = ()) -> Iterator[tuple[Path, Any]]:
    yield path, doc
    if isinstance(doc, dict):
        for k, v in doc.items():
            yield from _walk(v, path + (k,))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            yield from _walk(v, path + (i,))


def _get(doc, path):
    for k in path:
        doc = doc[k]
    return doc


def _set(doc, path, value):
    if not path:
        return value
    _get(doc, path[:-1])[path[-1]] = value
    return doc


def _types(s: dict) -> set[str]:
    t = s.get("type")
    return set(t) if isinstance(t, list) else ({t} if t else set())


def _jt(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    return {str: "string", list: "array", dict: "object"}[type(v)]


def _typo_keys(key: str) -> list[str]:
    out = {key[:-1], key + "x", key.upper(), key[1:], key.replace("_", "")}
    if len(key) > 2:
        out.add(key[:1] + key[2:])
        out.add(key[1] + key[0] + key[2:])
    return sorted(k for k in out if k and k != key)


# ---------------------------------------------------------- single-node mutations
def node_mutations(schema: dict, doc, path: Path, value, key_sub: dict) -> list[tuple[str, Callable]]:
    """(label, fn(doc)->doc) mutations of the node at ``path``; each is invalid by construction."""
    s = key_sub
    muts: list[tuple[str, Callable]] = []
    types = _types(s)
    label = "/".join(map(str, path)) or "<root>"
    parent_s = _sub(schema, path[:-1]) if path else {}

    def add(tag, new):
        if tag.startswith("type_") and types and _jt(new) in types | ({"number"} if "integer" in types else set()):
            return
        muts.append((f"{label}:{tag}", lambda d, p=path, n=new: _set(d, p, copy.deepcopy(n))))

    # delete required key
    if path and isinstance(path[-1], str) and path[-1] in parent_s.get("required", []):
        muts.append((f"{label}:delete", lambda d, p=path: (_get(d, p[:-1]).pop(p[-1]), d)[1]))
    if "const" in s:
        add("const_bad", "__invalid__" if not isinstance(s["const"], bool) else not s["const"])
    elif "enum" in s:
        add("enum_bad", "__invalid__")
        if isinstance(value, str):
            add("enum_case", value.upper() if value.upper() != value else value.title() + "_")
            add("enum_space", value + " ")
    # wrong types
    if isinstance(value, str) and "enum" not in s and "const" not in s:
        if "anyOf" not in s:    # shard_id (1.0.2) legitimately accepts an integer
            add("type_int", 7)
        add("type_list", [value])
    elif isinstance(value, bool):
        add("type_str", "true")
        add("type_int", 1)
    elif isinstance(value, (int, float)):
        add("type_str", str(value))
        add("type_bool", True)
    if isinstance(value, (dict, list)):
        add("type_none", None)
        add("type_str", "x")
    else:
        if "null" not in types:
            add("type_none", None)
    if isinstance(value, dict):
        add("type_list", [])
    if isinstance(value, list):
        add("type_dict", {})
    # numbers
    if isinstance(value, (int, float)) and not isinstance(value, bool) and "const" not in s:
        add("nan", float("nan"))
        add("inf", float("inf"))
        if "minimum" in s:
            add("below_min", s["minimum"] - 1)
        elif "exclusiveMinimum" in s:
            add("at_excl_min", s["exclusiveMinimum"])
        else:
            pass
        if "maximum" in s:
            add("above_max", s["maximum"] + 1)
        if "integer" in types and isinstance(value, int):
            add("non_integer", value + 0.5)
        if s.get("minimum", None) is not None or s.get("exclusiveMinimum") is not None:
            add("negative", -abs(value) - 1)
    # strings
    if isinstance(value, str) and "enum" not in s and "const" not in s:
        if s.get("minLength", 0) >= 1 or "pattern" in s:
            add("empty", "")
        if "pattern" in s:
            add("bad_pattern", "bad value!\n")
            add("ctrl", "\x00" + value)
        if s.get("pattern") == "^[0-9a-f]{64}$":
            add("hex_short", value[:-1])
            add("hex_long", value + "0")
            add("hex_upper", value.upper())
            add("hex_nonhex", "g" * 64)
        if s.get("minLength") == 1 and s.get("maxLength") == 1024:  # safe relative path
            for bad in ("../x.flac", "/abs/x.flac", "a/../../x", "C:\\x", "a\\b", "..", "a/..", "x\x00y"):
                add("path_" + bad[:6], bad)
        if s.get("format") == "date-time":
            add("bad_datetime", "yesterday")
    # arrays
    if isinstance(value, list):
        if s.get("minItems", 0) >= 1:
            add("empty_array", [])
        if s.get("uniqueItems") and value:
            add("dup_items", value + [value[0]])
        item_s = s.get("items", {})
        if "enum" in item_s:
            add("bad_item", value + ["__invalid__"])
    # objects
    if isinstance(value, dict):
        if s.get("additionalProperties") is False:
            add("unknown_key", {**value, "zz_unknown": 1})
        if "properties" in s and s.get("additionalProperties") is False:
            for k in list(value):
                for t in _typo_keys(k)[:3]:
                    if t in s["properties"]:
                        continue
                    new = {(t if kk == k else kk): vv for kk, vv in value.items()}
                    add(f"typo[{k}->{t}]", new)
        if s.get("minProperties"):
            add("empty_obj", {})
        if "propertyNames" in s and value:
            add("bad_prop_name", {**value, "ZZ!": next(iter(value.values()))})
    return muts


def schema_mutations(name: str, doc) -> list[tuple[str, Callable]]:
    schema = load_schema(name)
    out = []
    for path, value in _walk(doc):
        out.extend(node_mutations(schema, doc, path, value, _sub(schema, path)))
    return out


def _apply(doc, fn):
    d = copy.deepcopy(doc)
    try:
        r = fn(d)
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return r


# --------------------------------------------------------------- semantic mutants
def _upd(path, value):
    return lambda d: _set(d, path, value)


NEMO_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("both_flags_true", lambda d: (d.update(itn="true", romanized="true"), d)[1], {}),
    ("lang_mismatch_source", _upd(("source_lang",), "en"), {}),
    ("lang_mismatch_target", lambda d: _set(d, ("target_lang",), "en" if d["lang"] != "en" else "hi"), {}),
    ("native_ascii_digit", lambda d: _set(d, ("text",), "आज 5 बजे है."), {}),
    ("native_devanagari_digit", lambda d: _set(d, ("text",), "आज ५ बजे है."), {}),
    ("banned_redacted", lambda d: _set(d, ("text",), "मेरा नाम REDACTED है."), {}),
    ("special_token_markup", lambda d: _set(d, ("text",), "आज <|itn|> है."), {}),
    ("control_char", lambda d: _set(d, ("text",), "आज\tमौसम"), {}),
    ("newline", lambda d: _set(d, ("text",), "आज\nमौसम"), {}),
    ("non_nfc", lambda d: _set(d, ("text",), "e\u0301"), {}),
    ("replacement_char", lambda d: _set(d, ("text",), "आज \ufffd है"), {}),
    ("whitespace_only", _upd(("text",), "   "), {}),
    ("script_mismatch_latin_native", _upd(("text",), "this is clearly english text"), {}),
    ("core_itn", lambda d: (d.update(itn="true", romanized="false"), d)[1], {"model": "core"}),
    ("core_romanized", lambda d: (d.update(itn="false", romanized="true"), d)[1], {"model": "core"}),
    ("core_hne", lambda d: (d.update(lang="hne", source_lang="hne", target_lang="hne"), d)[1], {"model": "core"}),
    ("core_bgc", lambda d: (d.update(lang="bgc", source_lang="bgc", target_lang="bgc"), d)[1], {"model": "core"}),
    ("unknown_model", lambda d: d, {"model": "ultra"}),
    ("pnc_no", _upd(("pnc",), "no"), {}),
    ("bool_flags", lambda d: (d.update(itn=True, romanized=False), d)[1], {}),
    ("itn_uppercase", _upd(("itn",), "True"), {}),
]

# realtime rows (added in 1.0.4): letters-only text contract, one output mode, no AED flags
REALTIME_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("lang_mismatch_source", _upd(("source_lang",), "en"), {}),
    ("lang_mismatch_target", _upd(("target_lang",), "ta"), {}),
    ("lang_mismatch_lang", _upd(("lang",), "bn"), {}),
    ("ascii_digit", lambda d: _set(d, ("text",), "आज 5 बजे है"), {}),
    ("devanagari_digit", lambda d: _set(d, ("text",), "आज ५ बजे है"), {}),
    ("banned_redacted", lambda d: _set(d, ("text",), "मेरा नाम REDACTED है"), {}),
    ("control_char", lambda d: _set(d, ("text",), "आज\tमौसम"), {}),
    ("non_nfc", lambda d: _set(d, ("text",), "आज e\u0301"), {}),
    ("whitespace_only", _upd(("text",), "   "), {}),
    ("latin_word_in_native", lambda d: _set(d, ("text",), "आज का weather बहुत अच्छा है और मैं बाहर जाऊँगा"), {}),
    ("single_latin_letter", lambda d: _set(d, ("text",), "आज का मौसम बहुत अच्छा है और मैं बाहर जाऊँगा a"), {}),
    ("all_latin", _upd(("text",), "this is clearly english text"), {}),
    ("currency_symbol", lambda d: _set(d, ("text",), "दाम सौ ₹ है"), {}),
    ("percent_symbol", lambda d: _set(d, ("text",), "सौ % सही है"), {}),
    ("ampersand", lambda d: _set(d, ("text",), "राम & श्याम"), {}),
    ("plus_sign", lambda d: _set(d, ("text",), "दो + दो"), {}),
    ("angle_markup", lambda d: _set(d, ("text",), "आज <हँसी> मौसम अच्छा है"), {}),
    ("square_markup", lambda d: _set(d, ("text",), "आज [हँसी] मौसम अच्छा है"), {}),
    ("star_markup", lambda d: _set(d, ("text",), "आज *हँसी* मौसम अच्छा है"), {}),
    ("aed_schema_version", _upd(("schema_version",), "itdb.nemo-aed/v1.0"), {}),
    ("core_model", lambda d: d, {"model": "core"}),
    ("flex_model", lambda d: d, {"model": "flex"}),
    ("unknown_model", lambda d: d, {"model": "ultra"}),
]

CANONICAL_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("mixed_itn_alias_stored", _upd(("output_mode",), "mixed_itn"), {}),
    ("both_mode_string", _upd(("output_mode",), "itn,romanized"), {}),
    ("duration_mismatch", _upd(("audio", "duration"), 3.0), {}),
    ("num_samples_mismatch", _upd(("audio", "num_samples"), 100), {}),
    ("src_ne_tgt", _upd(("language", "target_lang"), "en"), {}),
    ("wrong_script", _upd(("language", "script"), "Arab"), {}),
    ("bcp47_mismatch", _upd(("language", "bcp47"), "hi-Beng"), {}),
    ("target_missing_for_mode", lambda d: (d["text"]["targets"].pop("native"), d["text"]["targets"].update(itn=dict(text="x 5", quality="verified", derivation="human")), d)[2], {}),
    ("native_digit_but_pass", lambda d: _set(d, ("text", "targets", "native", "text"), "आज 5 बजे."), {}),
    ("banned_but_pass", lambda d: _set(d, ("text", "targets", "native", "text"), "REDACTED नाम"), {}),
    ("rate_pass_with_quarantine_code", lambda d: _set(d, ("quality", "reason_codes"), ["script_purity_quarantine"]), {}),
    ("pass_with_warn_code", lambda d: _set(d, ("quality", "reason_codes"), ["rate_warn"]), {}),
    ("warn_with_hardfail_code", lambda d: (d["quality"].update(decision="warn", reason_codes=["audio_missing"]), d)[1], {}),
    ("review_with_quarantine_code", lambda d: (d["quality"].update(decision="review", reason_codes=["unexpected_script_run"]), d)[1], {}),
    ("pseudo_in_dev", lambda d: (d["label"].update(kind="pseudo"), d["grouping"].update(split="dev"), d)[2], {}),
    ("pseudo_in_test", lambda d: (d["label"].update(kind="pseudo"), d["grouping"].update(split="test"), d)[2], {}),
    ("prov_contract_version_differs", _upd(("provenance", "contract_version"), "itcontracts/2.0"), {}),
    ("contract_v2", _upd(("contract_version",), "itcontracts/2.0"), {}),
    ("derivation_model", _upd(("text", "targets", "native", "derivation"), "model"), {}),
    ("core_itn_row", lambda d: d, {"model": "core"}),  # base row replaced below for itn
    ("unknown_model", lambda d: d, {"model": "ultra"}),
    ("hne_on_core", lambda d: (d["language"].update(source_lang="hne", target_lang="hne", bcp47="hne-Deva"), d)[1], {"model": "core"}),
    ("min_duration", lambda d: (d["audio"].update(num_samples=1000, duration=1000 / 16000), d)[1], {}),
    ("sample_rate_8k", _upd(("audio", "sample_rate"), 8000), {}),
]

QA_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("learned_fail", lambda d: (d["checks"][2].update(status="fail", reason_code="lid_mismatch_review"), d)[1], {}),
    ("learned_rejecting_code", lambda d: (d["checks"][2].update(reason_code="exact_cross_split_duplicate"), d)[1], {}),
    ("fail_without_code", lambda d: (d["checks"][1].pop("reason_code"), d)[1], {}),
    ("skip_without_detail", lambda d: (d["checks"][3].pop("detail"), d)[1], {}),
    ("duplicate_check_id", lambda d: (d["checks"].append(copy.deepcopy(d["checks"][0])), d)[1], {}),
    ("decision_milder_than_codes", lambda d: (d.update(decision="warn"), d)[1], {}),
    ("pass_with_codes", lambda d: (d.update(decision="pass"), d)[1], {}),
    ("codes_missing_check_code", lambda d: (d.update(reason_codes=["lid_mismatch_review"]), d)[1], {}),
    ("calibrated_true", lambda d: (d["learned_metrics"].update(calibrated=True), d)[1], {}),
    ("health_not_advisory", lambda d: (d["health_score"].update(advisory_only=False), d)[1], {}),
]

ATTEST_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("pass_with_false_invariant", lambda d: (d["invariants"].update(tokenizer_zero_unk=False), d)[1], {}),
    ("pass_with_stale", lambda d: (d["invariants"].update(attestation_fresh=False), d)[1], {}),
    ("pass_budget_exceeded", lambda d: (d["warning_budgets"]["clipping"].update(observed=0.5, within=False), d)[1], {}),
    ("within_disagrees", lambda d: (d["warning_budgets"]["clipping"].update(within=False), d)[1], {}),
    ("health_used_as_gate", lambda d: (d["health_score"].update(advisory_only=False), d)[1], {}),
    ("wrong_dependency", _upd(("contracts_dependency",), "indic-transcribe-contracts==0.9.0"), {}),
    ("lowercase_status", _upd(("status",), "pass"), {}),
]

RUN_SEMANTIC: list[tuple[str, Callable, dict]] = [
    ("core_with_itn", lambda d: (d["model"].update(family="core"), d)[1], {}),
    ("flex_native_only_unstamped", lambda d: (d.update(output_modes=["native"]), d)[1], {}),
    ("allow_untested", lambda d: (d["runtime"].update(allow_untested=True), d)[1], {}),
    ("extra_runtime_key", lambda d: (d["runtime"].update(gpu="h100"), d)[1], {}),
    ("recipe_calibrated", _upd(("recipe_status",), "calibrated"), {}),
    ("missing_contracts_sha", lambda d: (d.pop("contracts_sha256"), d)[1], {}),
    ("lora_regime", _upd(("regime",), "lora"), {}),
    ("realtime_regime_on_flex", _upd(("regime",), "heads_only"), {}),
    ("realtime_with_flex_modes", lambda d: (d["model"].update(family="realtime"), d)[1], {}),
    ("realtime_with_aed_regime", lambda d: (d["model"].update(family="realtime"), d.update(output_modes=["native"], regime="decoder_only"), d)[2], {}),
]

SEMANTIC = {
    "nemo_manifest_row": NEMO_SEMANTIC, "realtime_manifest_row": REALTIME_SEMANTIC,
    "canonical_manifest_row": CANONICAL_SEMANTIC,
    "qa_sidecar": QA_SEMANTIC, "gate_attestation": ATTEST_SEMANTIC, "run_manifest": RUN_SEMANTIC,
}


NATIVE_ONLY = {"native_ascii_digit", "native_devanagari_digit", "script_mismatch_latin_native"}


def _semantic_mutants(name: str, doc) -> list[Mutant]:
    out = []
    is_native = name != "nemo_manifest_row" or (doc.get("itn"), doc.get("romanized")) == ("false", "false")
    for label, fn, kw in SEMANTIC.get(name, []):
        if label in NATIVE_ONLY and not is_native:
            continue
        base = doc
        if name == "canonical_manifest_row" and label == "core_itn_row":
            from .fixtures import golden_canonical_row
            base = golden_canonical_row("hi", "itn")
        d = _apply(base, fn)
        if d is not None:
            out.append(Mutant(f"semantic:{label}", d, tuple(sorted(kw.items()))))
    return out


def single_mutants(name: str, doc) -> list[Mutant]:
    out = []
    for label, fn in schema_mutations(name, doc):
        d = _apply(doc, fn)
        if d is not None:
            out.append(Mutant(label, d))
    out.extend(_semantic_mutants(name, doc))
    return out


def _top(label: str) -> str:
    return label.split(":", 1)[0].split("/")[0]


def generate(name: str, doc, target: int = 10_000, seed: int = 20260101) -> list[Mutant]:
    """At least ``target`` distinct invalid mutants (singles + pairs + triples)."""
    out, seen = [], set()
    for m in single_mutants(name, doc):
        key = json.dumps(m.doc, sort_keys=True, default=str) + repr(m.kwargs)
        if key not in seen:
            seen.add(key)
            out.append(m)
    rng = random.Random(seed)
    sch = [(l, f) for l, f in schema_mutations(name, doc)]

    def prefix_related(a: str, b: str) -> bool:
        pa, pb = a.split(":", 1)[0], b.split(":", 1)[0]
        return pa == pb or pa.startswith(pb + "/") or pb.startswith(pa + "/")

    tries = 0
    while len(out) < target and tries < target * 40:
        tries += 1
        k = rng.choice((2, 3, 3, 4))
        picks = rng.sample(sch, k) if len(sch) >= k else []
        if any(prefix_related(a[0], b[0]) for a, b in itertools.combinations(picks, 2)):
            continue
        d = copy.deepcopy(doc)
        ok = True
        for _, fn in picks:
            try:
                d = fn(d)
            except (KeyError, IndexError, TypeError, AttributeError):
                ok = False
                break
        if not ok:
            continue
        key = json.dumps(d, sort_keys=True, default=str) + repr(())
        if key in seen:
            continue
        seen.add(key)
        out.append(Mutant("+".join(p[0] for p in picks), d))
    return out
