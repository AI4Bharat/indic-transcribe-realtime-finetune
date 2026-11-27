"""Schema loading and (re)generation."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path

from .schema_defs import SCHEMA_BUILDERS

SCHEMA_NAMES: tuple[str, ...] = tuple(SCHEMA_BUILDERS)


def schema_dir() -> Path:
    return Path(str(resources.files("indic_transcribe_contracts").joinpath("schemas")))


def schema_path(name: str) -> Path:
    if name not in SCHEMA_BUILDERS:
        raise KeyError(f"unknown schema {name!r}; expected one of {SCHEMA_NAMES}")
    return schema_dir() / f"{name}.json"


def render(name: str) -> str:
    return json.dumps(SCHEMA_BUILDERS[name](), indent=2, ensure_ascii=False, sort_keys=False) + "\n"


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict:
    return json.loads(schema_path(name).read_text(encoding="utf-8"))


def build_schemas(out_dir: str | Path | None = None) -> list[Path]:
    """Write every schema file (used by the release process; a test asserts the
    committed files are identical to a fresh build)."""
    d = Path(out_dir) if out_dir else schema_dir()
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in SCHEMA_NAMES:
        p = d / f"{name}.json"
        p.write_text(render(name), encoding="utf-8")
        paths.append(p)
    return paths
