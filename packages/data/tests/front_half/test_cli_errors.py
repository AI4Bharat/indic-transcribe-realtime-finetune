"""Audit m11: wrong ``--from`` / ``--to`` values end in one clear line, and a run with hard-fail items says how many failed for which reason."""
import json

import pytest

from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.cli import main
from indic_transcribe_data.testing.synth import write_corpus

STAGES = "ingest, audio_canonicalize, text_normalize, qa_score, finalize"


@pytest.fixture()
def fx(tmp_path):
    if find_assets_dir("core") is None:
        pytest.skip("released tokenizer files not found")
    write_corpus(tmp_path / "fx", n=4, langs=["hi"], backhalf=False)
    return tmp_path / "fx"


@pytest.mark.parametrize("args, said", [
    (["--from", "qa_score", "--to", "text_normalize"], "--from qa_score comes after --to text_normalize"),
    (["--from", "nope"], "unknown stage 'nope'"),
    (["--to", "pack"], "unknown stage 'pack'"),
])
def test_bad_stage_selection_is_one_clear_error_line(fx, tmp_path, capsys, args, said):
    assert main(["run", str(fx / "recipe.yaml"), "--run-dir", str(tmp_path / "run"), *args]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and said in err and STAGES in err and "Traceback" not in err


def test_a_run_with_hard_fails_prints_a_count_per_reason(fx, tmp_path, capsys):
    mp = fx / "manifest_hi.jsonl"
    rows = [json.loads(x) for x in mp.read_text(encoding="utf-8").splitlines()]
    rows[0]["audio_filepath"] = "audio/missing_a.wav"
    rows[1]["audio_filepath"] = "audio/missing_b.wav"
    mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    args = ["run", str(fx / "recipe.yaml"), "--run-dir", str(tmp_path / "run")]
    assert main(args) == 3
    line = next(l for l in capsys.readouterr().err.splitlines() if "hard-fail items by reason" in l)
    assert line.startswith("[ingest] hard-fail items by reason: ") and " x2" in line and "rejects.parquet" in line
    assert main(args) == 3                                    # every stage reused: the summary is printed again
    assert any("hard-fail items by reason" in l and " x2" in l for l in capsys.readouterr().err.splitlines())
