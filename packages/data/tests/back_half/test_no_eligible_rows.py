"""Audit M11: a corpus whose rows are all quarantined ends with a clear refusal and a QA report, not a traceback."""
import json
import os
import sys
import time
import traceback

import pytest

from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
from indic_transcribe_data.attest.pipeline import run_backhalf
from indic_transcribe_data.cli import main as itdb
from indic_transcribe_data.doctor.cli import main as itdb_back
from indic_transcribe_data.testing.synth import write_corpus


@pytest.fixture()
def digits_run(tmp_path):
    """Six clips whose transcript holds a digit: the default text policy quarantines every one of them."""
    if find_assets_dir("core") is None:
        pytest.skip("released tokenizer files not found")
    fx = tmp_path / "fx"
    write_corpus(fx, n=6, langs=["hi"])
    mp = fx / "manifest_hi.jsonl"
    rows = [dict(json.loads(x), text="मैंने 5 फल खरीदे.") for x in mp.read_text(encoding="utf-8").splitlines()]
    mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return fx, tmp_path / "run"


def test_itdb_run_reports_zero_eligible_rows(digits_run, capsys):
    fx, run = digits_run
    assert itdb(["run", str(fx / "recipe.yaml"), "--run-dir", str(run)]) == 3
    err = capsys.readouterr().err
    assert "HARD FAIL: 0 of 6 rows are eligible for training" in err and "Traceback" not in err
    # the reason code that rejected the rows, its count and what it means
    assert "native_residual_digit x6: Native-mode target contains a Unicode decimal digit" in err and "QA report:" in err
    b = run / "backhalf"
    assert (b / "report" / "index.html").stat().st_size > 2000
    assert json.loads((b / "refused.json").read_text())["eligible"] == 0
    assert not (b / "gate_attestation.json").exists() and not (b / "packed").exists()


class Transcript:
    """Everything each step of a test printed, written to ``transcript.txt`` as it happens and put in full into the
    failure message. Review F9: the one recorded failure of the test below kept only the last 3 lines of a run, so its
    cause is unknown; the next failure must carry its whole output, the exit codes and the state of the run directory."""

    def __init__(self, path, *roots):
        self.path, self.roots, self.parts = path, roots, []
        self.t0 = time.monotonic()

    def add(self, label, **fields):
        self.parts.append(f"=== {label} (t+{time.monotonic() - self.t0:.1f} s)\n"
                          + "\n".join(f"--- {k}:\n{v}" for k, v in fields.items()))
        self.path.write_text(self.text(), encoding="utf-8")

    def text(self):
        return "\n".join(self.parts) + "\n"

    def check(self, ok, what):
        if ok:
            return
        files = [str(p) for r in self.roots if r.exists() for p in sorted(r.rglob("*")) if p.is_file()]
        load = os.getloadavg() if hasattr(os, "getloadavg") else "n/a"
        self.add("state at failure", load_average=load, python=sys.version, files="\n".join(files[:400]))
        raise AssertionError(f"{what}\nfull transcript (also in {self.path}):\n{self.text()}")

    def call(self, label, fn, capsys):
        """Run ``fn()``; record its return value or traceback and everything it printed."""
        capsys.readouterr()
        try:
            rc, tb = fn(), ""
        except BaseException:                    # noqa: BLE001 - recorded, then re-raised by the caller's check
            rc, tb = "raised", traceback.format_exc()
        out = capsys.readouterr()
        self.add(label, rc=rc, stdout=out.out, stderr=out.err, traceback=tb)
        return rc, out.out, out.err, tb


def test_transcript_puts_the_whole_output_into_the_failure_message(tmp_path, capsys):
    t = Transcript(tmp_path / "transcript.txt", tmp_path)
    long = "\n".join(f"line {i}" for i in range(200))
    t.call("step", lambda: print(long) or 7, capsys)
    with pytest.raises(AssertionError) as e:
        t.check(False, "expected 3")
    msg = str(e.value)
    assert msg.startswith("expected 3") and "line 0\n" in msg and "line 199" in msg and "--- rc:\n7" in msg
    assert "load_average" in msg and (tmp_path / "transcript.txt").read_text(encoding="utf-8") in msg


def test_standalone_backhalf_refuses_with_exit_code_3(digits_run, capsys, tmp_path):
    fx, run = digits_run
    t = Transcript(tmp_path / "transcript.txt", run, tmp_path / "out", tmp_path / "out2")
    doc = (fx / "recipe.yaml").read_text().replace("- id: backhalf\n  _target_: itdb.processors.BackHalf\n", "")
    (fx / "front.yaml").write_text(doc)
    rc, _, _, _ = t.call("itdb run front.yaml", lambda: itdb(["run", str(fx / "front.yaml"), "--run-dir", str(run)]), capsys)
    t.check(rc == 0, f"front half exit code {rc}, expected 0")
    rc, _, err, _ = t.call("itdb backhalf", lambda: itdb_back(["backhalf", str(run), str(tmp_path / "out")]), capsys)
    t.check(rc == 3, f"itdb backhalf exit code {rc}, expected 3")
    t.check(err.startswith("REFUSED: 0 of 6 rows are eligible for training"), "itdb backhalf stderr does not start with the refusal")
    rc, _, _, tb = t.call("run_backhalf", lambda: run_backhalf(run, tmp_path / "out2"), capsys)
    t.check(rc == "raised" and "BackHalfRefused" in tb and "digit" in tb, "run_backhalf did not raise BackHalfRefused naming the digit code")
