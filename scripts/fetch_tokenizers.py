"""Fetch the released tokenizer files of every model family into one directory, for the tests that need them.

    python scripts/fetch_tokenizers.py <dest>        # then: export INDIC_TRANSCRIBE_TOKENIZER_DIR=<dest>

Downloads each family's pinned ``.nemo`` (sha256 verified), extracts its tokenizer files into a subdirectory of
``<dest>`` named after the family (checked against the lock) and deletes the ``.nemo`` before the next one, so at
most one model is on disk at a time.
Needs Hub access to the model repositories (``HF_TOKEN`` or ``huggingface-cli login``) and ``huggingface_hub``.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from indic_transcribe_contracts.hub import FAMILIES, extract_tokenizer, fetch_model
from indic_transcribe_contracts.tokenizer_lock import find_assets_dir



def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    dest = Path(argv[0])
    dest.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        cache = Path(tempfile.mkdtemp(prefix=f"nemo-{family}-", dir=dest))
        try:
            nemo = fetch_model(family, cache_dir=cache)
            extract_tokenizer(nemo, family, dest / family)
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        print(f"{family}: tokenizer files in {dest / family}")
    os.environ["INDIC_TRANSCRIBE_TOKENIZER_DIR"] = str(dest)
    missing = [f for f in FAMILIES if find_assets_dir(f) != dest / f]
    if missing:
        print(f"not found where the tests look for them: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
