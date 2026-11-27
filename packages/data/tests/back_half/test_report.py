import copy
import re

from indic_transcribe_data.mix import MixConfig, build_mix
from indic_transcribe_data.pack.common import read_sidecars
from indic_transcribe_data.report import build_report, histogram_svg
from indic_transcribe_data.split import check_leakage


def _build(processed, tmp_path, rows=None):
    rows = rows or (processed["keep"] + processed["dropped"])
    out = tmp_path / "report" / "index.html"
    sidecars = read_sidecars(processed["run"] / "final" / "qa_sidecar.parquet")
    mix = build_mix(processed["keep"], MixConfig())
    info = build_report(out, rows, sidecars=sidecars, mix=mix, leakage=check_leakage(processed["keep"], processed["dd"].edges),
                        readback=processed["readback"], audio_root=processed["run"], dataset_hash=processed["index"]["dataset_hash"])
    return out.read_text(encoding="utf-8"), info


def test_report_is_self_contained(processed, tmp_path):
    html, info = _build(processed, tmp_path)
    assert "<script" not in html.lower()
    assert not re.search(r"(?:src|href)\s*=\s*[\"']\s*(?:https?:)?//", html)
    assert "http://" not in html and "https://" not in html
    assert not re.search(r"@import|url\(", html)
    assert "<!doctype html>" in html.lower() and "<svg" in html


def test_report_contents(processed, tmp_path):
    html, info = _build(processed, tmp_path)
    for needle in ("Hours per language and mode", "Reason codes", "Flagged samples", "Duration (s)", "SNR, WADA", "Speech ratio",
                   "Hard-clipped", "advisory only", "near_duplicate_review"):
        assert needle in html
    for lang in ("hi", "en", "ta"):
        assert f"<td>{lang}</td>" in html
    for mode in ("native", "itn", "romanized"):
        assert f"<td>{mode}</td>" in html
    assert "never gates" in html and "85" in html
    assert info["flagged"] >= 1


def test_audio_players_use_relative_links_with_fragments(processed, tmp_path):
    html, _ = _build(processed, tmp_path)
    srcs = re.findall(r'<audio controls preload="none" src="([^"]+)"', html)
    assert srcs
    for s in srcs:
        assert not s.startswith(("/", "http", "file:")) and re.search(r"#t=\d+\.\d+,\d+\.\d+$", s)
        # the relative link actually resolves from the report directory
        target = (tmp_path / "report" / s.split("#")[0]).resolve()
        assert target.is_file()


def test_report_escapes_markup_in_text(processed, tmp_path):
    rows = copy.deepcopy(processed["keep"] + processed["dropped"])
    r = next(r for r in rows if r["quality"]["decision"] == "review")
    r["text"]["targets"][r["output_mode"]]["text"] = "<script>alert(1)</script> & <img src=x onerror=y>"
    html, _ = _build(processed, tmp_path, rows)
    assert "<script>alert" not in html and "&lt;script&gt;" in html and "<img src=x" not in html


def test_histogram_handles_empty_and_constant():
    assert "no data" in histogram_svg([], label="x")
    assert "<svg" in histogram_svg([1.0, 1.0, 1.0], label="x")
    assert "<svg" in histogram_svg([0.0, 1e-5, 0.01], label="x", log_y=True)
