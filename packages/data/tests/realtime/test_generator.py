"""tools/make_model_repo.py, data side of the realtime repository (repository only: generated repositories have no tools/)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / "tools" / "make_model_repo.py"
pytestmark = pytest.mark.skipif(not TOOL.is_file() or not (ROOT / ".git").exists(), reason="repository checkout only")


def _gen(tmp_path, fam):
    out = tmp_path / fam
    r = subprocess.run([sys.executable, str(TOOL), "--family", fam, "--out", str(out), "--author-name", "t", "--author-email", "t@example.org"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def test_realtime_repository_has_the_realtime_data_side(tmp_path):
    out = _gen(tmp_path, "realtime")
    assert (out / "recipes/short_clips_realtime.yaml").is_file() and (out / "docs/data/realtime_text.md").is_file()
    for gone in ("recipes/short_clips_core.yaml", "recipes/short_clips_flex.yaml", "recipes/longform_review.yaml", "tools"):
        assert not (out / gone).exists(), gone
    cli = (out / "packages/data/src/indic_transcribe_data/cli.py").read_text()
    assert 'choices=["core", "flex", "realtime"], default="realtime"' in cli
    assert (out / "packages/contracts/src/indic_transcribe_contracts/realtime.py").is_file()
    assert (out / "packages/data/src/indic_transcribe_data/text/realtime_processor.py").is_file()
    front = (out / "docs/data/front_half.md").read_text()
    assert "recipes/short_clips_realtime.yaml" in front and "short_clips_core" not in front
    assert "realtime_text.md" in (out / "docs/index.md").read_text() and "<!--realtime-->" not in (out / "docs/index.md").read_text()
    log = subprocess.run(["git", "log", "--oneline"], cwd=out, capture_output=True, text=True).stdout
    assert log.strip() and subprocess.run(["git", "status", "--porcelain"], cwd=out, capture_output=True, text=True).stdout == ""


@pytest.mark.parametrize("fam", ["core", "flex"])
def test_core_and_flex_repositories_do_not_carry_realtime_only_files(tmp_path, fam):
    out = _gen(tmp_path, fam)
    assert not (out / "recipes/short_clips_realtime.yaml").exists() and not (out / "docs/data/realtime_text.md").exists()
    assert "realtime_text.md" not in (out / "docs/index.md").read_text()
    assert (out / f"recipes/short_clips_{fam}.yaml").is_file()
    cli = (out / "packages/data/src/indic_transcribe_data/cli.py").read_text()
    assert f'default="{fam}"' in cli
