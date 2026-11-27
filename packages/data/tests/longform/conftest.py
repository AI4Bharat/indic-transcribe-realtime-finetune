import pathlib
import sys

SRC = str(pathlib.Path(__file__).resolve().parents[2] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import pytest

from lfhelpers import BASE_HI


@pytest.fixture(scope="session")
def sentences():
    return list(BASE_HI)


@pytest.fixture(scope="session")
def vocab(sentences):
    from indic_transcribe_data.longform import synthetic as syn
    return syn.make_vocab(*sentences)
