"""Tests that need the released tokenizer files ("requires model").

The tokenizer files are not committed (they belong to the model release). Without them such tests SKIP, so a plain
checkout stays usable. A release or CI job must not be green by skipping: it sets
``INDIC_TRANSCRIBE_REQUIRE_TOKENIZERS=1``, which turns every such skip into a failure.
"""
from __future__ import annotations

import os

REQUIRE_ENV = "INDIC_TRANSCRIBE_REQUIRE_TOKENIZERS"


def tokenizers_required() -> bool:
    return os.environ.get(REQUIRE_ENV, "").strip().lower() in ("1", "true", "yes")


def skip_or_fail(reason: str):
    import pytest
    if tokenizers_required():
        pytest.fail(f"{reason} [{REQUIRE_ENV} is set: a test that requires the model may not be skipped]", pytrace=False)
    pytest.skip(reason)
