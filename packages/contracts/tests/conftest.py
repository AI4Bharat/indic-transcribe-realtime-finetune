import pytest

from indic_transcribe_contracts.testing.requires import skip_or_fail

from indic_transcribe_contracts.tokenizer_lock import find_assets_dir


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_tokenizers: requires the released tokenizer files")


@pytest.fixture(scope="session")
def assets():
    d = {m: find_assets_dir(m) for m in ("core", "flex")}
    if not all(d.values()):
        skip_or_fail("released tokenizer files not found (set INDIC_TRANSCRIBE_TOKENIZER_DIR=<dir with core/ and flex/>)")
    return d


@pytest.fixture(scope="session")
def gates(assets):
    from indic_transcribe_contracts import TokenizerGate
    return {m: TokenizerGate(p, m) for m, p in assets.items()}
