import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", Path(__file__).parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import synth  # noqa: E402


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    run, rows, extra = synth.make_corpus(root)
    return run, rows, extra


@pytest.fixture(scope="session")
def processed(corpus, tmp_path_factory):
    """Dedup + split + pack + read-back once for the whole session."""
    from indic_transcribe_data.dedup import run_dedup
    from indic_transcribe_data.pack import PackConfig, pack_dataset, readback
    from indic_transcribe_data.pack.common import partition_rows
    from indic_transcribe_data.split import SplitConfig, SplitRegistry, assign_splits
    run, rows, extra = corpus
    dd = run_dedup(rows, run)
    # a larger eval share so every split is populated in a small corpus
    cfg = SplitConfig(ratios={"train": 0.6, "dev": 0.2, "test": 0.2})
    sp = assign_splits(dd.rows, SplitRegistry(), cfg, clusters=dd.clusters)
    keep, dropped = partition_rows(sp.rows)
    out = tmp_path_factory.mktemp("pack")
    idx = pack_dataset(keep, run, out, PackConfig())
    rb = readback(out)
    return {"run": run, "rows": rows, "extra": extra, "dd": dd, "sp": sp, "keep": keep, "dropped": dropped,
            "pack": out, "index": idx, "readback": rb}
