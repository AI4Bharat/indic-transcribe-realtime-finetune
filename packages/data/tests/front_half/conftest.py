from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail
import yaml

from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.config import parse_recipe
from indic_transcribe_data.testing.synth import default_recipe_doc, synth_speechlike, write_wav


@pytest.fixture(scope="session")
def tok_dir():
    d = find_assets_dir("core")
    if d is None:
        skip_or_fail("released tokenizer files not found (set INDIC_TRANSCRIBE_TOKENIZER_DIR)")
    return str(d)


@pytest.fixture(scope="session")
def flex_dir():
    d = find_assets_dir("flex")
    if d is None:
        skip_or_fail("released flex tokenizer files not found")
    return str(d)


class Corpus:
    """Builds a tiny corpus (one jsonl source per language) and a recipe pointing at it."""

    def __init__(self, root: Path, tok: str, model: str = "core"):
        self.root, self.tok, self.model = root, tok, model
        self.rows: dict[str, list[dict]] = {}
        self.rng = np.random.default_rng(3)
        (root / "audio").mkdir(parents=True, exist_ok=True)
        self.n = 0

    def add(self, lang: str, text: str, *, row_lang: str | None = None, rid: str | None = None, dur: float = 3.0, sr: int = 16000, wav=None, **extra):
        i = self.n
        self.n += 1
        rid = rid or f"u{i:04d}"
        fn = f"audio/{rid}.wav"
        if wav is None:
            write_wav(self.root / fn, synth_speechlike(dur, self.rng, sr=sr), sr)
        else:
            wav(self.root / fn)
        row = {"id": rid, "audio_filepath": fn, "text": text, "lang": row_lang or lang, **extra}
        self.rows.setdefault(lang, []).append(row)
        return row

    def write_manifests(self, order_seed: int | None = None):
        srcs = []
        for lang, rows in self.rows.items():
            rows = list(rows)
            if order_seed is not None:
                np.random.default_rng(order_seed).shuffle(rows)
            mp = self.root / f"m_{lang}.jsonl"
            mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            srcs.append({"id": f"s_{lang}", "format": "jsonl", "path": str(mp), "audio_root": str(self.root),
                         "language": lang, "license_id": "CC0-1.0", "redistribution_allowed": True})
        return srcs

    def recipe_doc(self, order_seed=None, **run_over):
        return default_recipe_doc("t", self.write_manifests(order_seed), self.tok, self.model, **run_over)

    def recipe(self, order_seed=None, **run_over):
        return parse_recipe(yaml.safe_dump(self.recipe_doc(order_seed, **run_over), allow_unicode=True))

    def recipe_file(self, name="recipe.yaml", order_seed=None, **run_over) -> Path:
        p = self.root / name
        p.write_text(yaml.safe_dump(self.recipe_doc(order_seed, **run_over), allow_unicode=True))
        return p


@pytest.fixture
def corpus(tmp_path, tok_dir):
    return Corpus(tmp_path / "corpus", tok_dir)


HI = "आज मौसम बहुत अच्छा है."
