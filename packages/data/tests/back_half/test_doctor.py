import json
from pathlib import Path

from indic_transcribe_data.doctor import run_doctor, scan_text, scan_tree, seeded_selftest
from indic_transcribe_data.doctor import scan
from indic_transcribe_data.doctor.cli import main

REPO = Path(__file__).resolve().parents[4]  # repository root


def _p(*a):
    return "".join(a)


def test_seeded_selftest_detects_all_canaries():
    assert seeded_selftest() == []


def test_scanner_finds_seeded_secrets_and_paths(tmp_path):
    (tmp_path / "a.py").write_text("\n".join([
        _p("token = '", "hf", "_", "x" * 36, "'"),
        _p("p = '/ho", "me/", "carol", "/corpus'"),
        _p("-----BEGIN OPENSSH PRIV", "ATE KEY-----"),
        _p("q = 'C:\\\\", "Us", "ers\\\\dave'"),
        _p("d = '/proj", "ects/", "team", "/x'"),
    ]) + "\n")
    (tmp_path / "ok.py").write_text("p = '/home/user/data'\n# api_key = os.environ['K']\n")
    f = scan_tree(tmp_path, extra_literals=())
    kinds = {x.kind for x in f}
    assert {"hf_token", "home_path", "private_key_block", "windows_user_path", "cluster_mount"} <= kinds
    assert all(x.file == "a.py" for x in f)
    # findings are redacted
    assert not any("x" * 20 in str(x) for x in f)


def test_scan_ignores_binary_and_skip_dirs(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text(_p("/ho", "me/", "zed", "/x"))
    (tmp_path / "a.flac").write_bytes(_p("/ho", "me/", "zed", "/x").encode())
    assert scan_tree(tmp_path, extra_literals=()) == []


def test_scan_ignores_git_worktree_pointer_file(tmp_path):
    """In a `git worktree` (or submodule) checkout `.git` is a file holding the absolute path of the real git dir."""
    (tmp_path / ".git").write_text("gitdir: " + _p("/ho", "me/", "zed", "/repo/.git/worktrees/x") + "\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".git").write_text("gitdir: " + _p("/ho", "me/", "zed", "/repo/.git/modules/sub") + "\n")
    assert scan_tree(tmp_path, extra_literals=()) == []
    (tmp_path / "notes.txt").write_text(_p("/ho", "me/", "zed", "/x") + "\n")
    assert [f.file for f in scan_tree(tmp_path, extra_literals=())] == ["notes.txt"]


def test_local_identity_is_flagged(tmp_path):
    (tmp_path / "n.txt").write_text("author: zz-secret-name-zz\n")
    assert any(f.kind == "local_identity" for f in scan_tree(tmp_path, extra_literals=("zz-secret-name-zz",)))


def test_repo_has_no_secrets_or_internal_paths():
    findings = scan_tree(REPO)
    assert findings == [], "\n".join(map(str, findings[:10]))


def test_doctor_runs_and_reports(capsys):
    rep = run_doctor(REPO)
    names = {c.name for c in rep.checks}
    assert {"python", "ffmpeg", "licence_closure", "scan:seeded_selftest", "scan:tree", "contracts.lock",
            "soundfile:FLAC"} <= names
    by = {c.name: c for c in rep.checks}
    assert by["scan:seeded_selftest"].status == "ok" and by["scan:tree"].status == "ok"
    assert by["ffmpeg"].status == "ok" and by["package:pyarrow"].status == "ok"
    rc = main(["doctor", "--repo", str(REPO), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == "itdb.doctor/v1" and rc in (0, 1)


def test_doctor_fails_on_dirty_tree(tmp_path):
    (tmp_path / "x.txt").write_text(_p("k = '", "AK", "IA", "ABCDEFGHIJKLMNOP", "'"))
    rep = run_doctor(tmp_path)
    assert not rep.ok and any(c.name == "scan:tree" and c.status == "fail" for c in rep.checks)
