"""Strict recipe parsing: unknown keys, wrong types, duplicate keys, `_target_` registry-only (D-24)."""
import copy

import pytest
import yaml

from indic_transcribe_data.config import RecipeError, parse_recipe, resolve_processor
from indic_transcribe_data.testing.synth import default_recipe_doc

SRC = [{"id": "s", "format": "jsonl", "path": "m.jsonl", "language": "hi", "license_id": "CC0-1.0"}]


def doc(**over):
    d = default_recipe_doc("r", copy.deepcopy(SRC), "tok", "core")
    d.update(over)
    return d


def parse(d):
    return parse_recipe(yaml.safe_dump(d, allow_unicode=True))


def test_valid_recipe_roundtrips_and_hash_is_stable():
    a, b = parse(doc()), parse(doc())
    assert a.recipe_hash() == b.recipe_hash() and len(a.recipe_hash()) == 64


@pytest.mark.parametrize("mut,frag", [
    (lambda d: d.update(bogus=1), "bogus"),
    (lambda d: d["run"].update(sead=1), "sead"),
    (lambda d: d["models"]["tokenizer"].update(extra=1), "extra"),
    (lambda d: d["sources"][0].update(unknown="x"), "unknown"),
    (lambda d: d.update(audio={"sample_rate": 22050}), "sample_rate"),
    (lambda d: d.update(audio={"resampler": "linear"}), "resampler"),
    (lambda d: d.update(audio={"normalize_loudness": True}), "normalize_loudness"),
    (lambda d: d["run"].update(seed="1729"), "seed"),                        # no str -> int coercion
    (lambda d: d["run"].update(chunk_size=True), "chunk_size"),              # no bool -> int coercion
    (lambda d: d["sources"][0].update(language="xx"), "language"),
    (lambda d: d["sources"][0].update(language="hne"), "not supported by model"),   # hne is flex-only
    (lambda d: d["sources"][0].update(mode="itn"), "native-only"),
    (lambda d: d["sources"][0].update(mode="mixed_itn"), "mode"),
    (lambda d: d["sources"][0].update(columns={"nope": "x"}), "unknown column"),
    (lambda d: d["models"]["tokenizer"].update(require_zero_unk=False), "require_zero_unk"),
    (lambda d: d["models"]["tokenizer"].update(model="large"), "model"),
    (lambda d: d.update(schema_version="itdb.pipeline/v2"), "schema_version"),
    (lambda d: d.update(text={"unicode_form": "NFKC"}), "unicode_form"),
    (lambda d: d.update(processors_to_run=["ingest", "nope"]), "processors_to_run"),
    (lambda d: d["processors"].append(dict(d["processors"][0])), "duplicate processor id"),
    (lambda d: d["processors"][0].update(strict_utf8=True), "strict_utf8"),     # unknown processor param
    (lambda d: d.update(audio={"channel_policy": "explicit_channel"}), "channel_index"),
    (lambda d: d.update(sources=[]), "sources"),
])
def test_rejects_bad_recipes(mut, frag):
    d = doc()
    mut(d)
    with pytest.raises(RecipeError) as e:
        parse(d)
    assert frag in str(e.value), str(e.value)


@pytest.mark.parametrize("target", ["os.system", "subprocess.Popen", "itdb.processors.DoesNotExist", "itdb.processors.",
                                    "itdb.processors.Ingest; import os", "builtins.eval", "indic_transcribe_data.processors.Ingest",
                                    "itdb.processors.Ingest.__init__.__globals__", "../itdb.processors.Ingest", ""])
def test_target_registry_only(target):
    d = doc()
    d["processors"][0]["_target_"] = target
    with pytest.raises(RecipeError) as e:
        parse(d)
    assert "unregistered_target" in str(e.value)


def test_missing_target_and_non_string_target():
    d = doc()
    del d["processors"][0]["_target_"]
    with pytest.raises(RecipeError):
        parse(d)
    d = doc()
    d["processors"][0]["_target_"] = 7
    with pytest.raises(RecipeError):
        parse(d)


def test_duplicate_yaml_keys_and_yaml_traps_are_errors():
    with pytest.raises(RecipeError) as e:
        parse_recipe("schema_version: itdb.pipeline/v1\nschema_version: itdb.pipeline/v1\n")
    assert "duplicate key" in str(e.value)
    with pytest.raises(RecipeError):
        parse_recipe("- just\n- a list\n")
    # YAML 1.1 booleans: `no`/`on` stay strings, so the strict bool field rejects them
    d = yaml.safe_dump(doc()).replace("redistribution_allowed: false", "redistribution_allowed: no")
    d = yaml.safe_dump(doc()) if "redistribution" not in d else d
    d2 = doc()
    d2["sources"][0]["redistribution_allowed"] = "no"
    with pytest.raises(RecipeError):
        parse(d2)
    with pytest.raises(RecipeError):
        parse_recipe(yaml.safe_dump(doc()) + "\n!!python/object/apply:os.system ['id']\n")


def test_resolve_processor_only_through_registry():
    from indic_transcribe_data.processors import Ingest
    assert resolve_processor("itdb.processors.Ingest") is Ingest
    for bad in ("os.path.join", "itdb.processors.Nope"):
        with pytest.raises(Exception):
            resolve_processor(bad)


def test_tokenizer_shorthand_resolves_from_model_without_network(monkeypatch, tmp_path):
    from indic_transcribe_contracts import hub
    seen = []
    monkeypatch.setattr(hub, "tokenizer_dir_for", lambda fam, **k: seen.append(fam) or tmp_path)
    d = doc()
    d["models"]["tokenizer"] = "core"                                 # `tokenizer: core` shorthand
    assert parse(d).models.tokenizer.path == str(tmp_path) and seen == ["core"]
    d["models"]["tokenizer"] = {"model": "flex"}                      # path omitted
    assert parse(d).models.tokenizer.path == str(tmp_path) and seen == ["core", "flex"]


def test_tokenizer_fetch_failure_is_a_recipe_error(monkeypatch):
    from indic_transcribe_contracts import hub

    def boom(fam, **k):
        raise hub.ModelFetchError("Not logged in to Hugging Face", "login")
    monkeypatch.setattr(hub, "tokenizer_dir_for", boom)
    d = doc()
    d["models"]["tokenizer"] = "core"
    with pytest.raises(RecipeError, match="Not logged in"):
        parse(d)
