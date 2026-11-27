"""The CI job that must prove the tokenizer tests (second review m-d): it can actually run, it obtains the tokenizer
files, and it runs every suite with tokenizer skips turned into failures. GitHub Actions itself cannot run here; this
checks the workflow's logic as written."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
CI = ROOT / ".github" / "workflows" / "ci.yaml"


@pytest.fixture(scope="module")
def jobs():
    if not CI.is_file():
        pytest.skip("no .github/workflows/ci.yaml in this checkout")
    return yaml.safe_load(CI.read_text())["jobs"]


def _steps_text(job) -> str:
    return "\n".join(str(s.get("run", "")) + " " + str(s.get("if", "")) for s in job["steps"])


def test_tokenizer_job_is_gated_at_job_level_on_a_secret_probe_not_on_its_own_step_env(jobs):
    tj = jobs["tokenizer-tests"]
    assert "secrets." not in tj["if"].replace("needs.secrets-probe", "") and "env." not in tj["if"]   # unavailable in a job-level if
    probe = tj["if"].split(".outputs.")[0].replace("needs.", "").strip()
    assert probe in tj["needs"] and "secrets." in jobs[probe]["steps"][0]["run"]
    for name, job in jobs.items():                       # no step reads a variable that only its own env sets
        for s in job["steps"]:
            for var in (s.get("env") or {}):
                assert f"env.{var}" not in str(s.get("if", "")), (name, s.get("name"))


def test_tokenizer_job_fetches_the_files_and_runs_every_suite_with_skips_forbidden(jobs):
    tj = jobs["tokenizer-tests"]
    assert tj["env"]["INDIC_TRANSCRIBE_REQUIRE_TOKENIZERS"] == "1"
    text = _steps_text(tj)
    assert "scripts/fetch_tokenizers.py" in text and (ROOT / "scripts" / "fetch_tokenizers.py").is_file()
    runs = [line.strip() for s in tj["steps"] for line in str(s.get("run", "")).splitlines() if "pytest" in line]
    for pkg in ("contracts", "data", "finetune"):
        line = next(r for r in runs if f"packages/{pkg}" in r)
        assert line.rstrip(")").endswith("-p no:cacheprovider"), line   # the whole suite, no test paths after the options
