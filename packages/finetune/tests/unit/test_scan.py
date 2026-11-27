from indic_transcribe_finetune.cli import main
from indic_transcribe_finetune.release.scan import scan_text, scan_tree

# seeded fixtures are assembled at runtime so this file itself stays clean
HF = "hf_" + "A1b2C3d4E5" * 4
AWS = "AKIA" + "ABCDEFGHIJKLMNOP"
HOME = "/ho" + "me/alice/data"


def test_detects_seeded_secrets_and_paths():
    kinds = {f["kind"] for f in scan_text(f"token={HF}\nkey {AWS}\nx = '{HOME}'\n-----BEGIN RSA " + "PRIVATE KEY-----\n"
                                           "WANDB_API_KEY=" + "a" * 40 + "\n/pro" + "jects/data/team/x\n")}
    assert {"huggingface_token", "aws_access_key", "home_directory", "private_key_block", "wandb_key_assignment",
            "cluster_mount"} <= kinds


def test_clean_text_and_placeholders_pass():
    assert scan_text("path /home/user/x and /home/runner/work, hf_token from env, api_key = os.environ['K']") == []
    assert scan_text("password = 'x'  # itf-scan: allow") == []


def test_findings_do_not_leak_secret():
    f = scan_text(f"t = {HF}")[0]
    assert HF not in str(f) and f["match_prefix"].endswith("...")


def test_scan_tree_and_cli(tmp_path, capsys):
    (tmp_path / "LICENSE").write_text("x")
    (tmp_path / "a.py").write_text("print('ok')\n")
    (tmp_path / "bin.dat").write_bytes(b"\0\1\2" + HF.encode())
    assert scan_tree(tmp_path)["state"] == "pass"
    assert scan_tree(tmp_path, True)["missing_license_files"] == ["NOTICE"]
    (tmp_path / "b.txt").write_text(f"x {HF}\n")
    rep = scan_tree(tmp_path)
    assert rep["state"] == "fail" and rep["findings"][0]["file"] == "b.txt"
    assert main(["scan", str(tmp_path)]) == 1
    (tmp_path / "b.txt").unlink()
    assert main(["scan", str(tmp_path)]) == 0


def test_git_worktree_pointer_file_is_not_content(tmp_path):
    """In a `git worktree` (or submodule) checkout `.git` is a file holding the absolute path of the real git dir."""
    (tmp_path / ".git").write_text("gitdir: /ho" + "me/alice/repo/.git/worktrees/x\n")
    assert scan_tree(tmp_path)["state"] == "pass"
    (tmp_path / "notes.txt").write_text("see /ho" + "me/alice/repo/x\n")
    assert [f["file"] for f in scan_tree(tmp_path)["findings"]] == ["notes.txt"]


def test_repo_itself_is_clean():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    rep = scan_tree(root)
    assert rep["state"] == "pass", rep["reasons"]


def test_scan_ignores_the_git_pointer_file_of_a_worktree(tmp_path):
    # in a linked worktree (or a submodule) `.git` is a file holding an absolute path, not a directory
    home = "/ho" + "me/"
    (tmp_path / ".git").write_text(f"gitdir: {home}zed/repo/.git/worktrees/x\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".git").write_text(f"gitdir: {home}zed/repo/.git/modules/sub\n")
    assert scan_tree(tmp_path)["state"] == "pass"
    (tmp_path / "notes.git.txt").write_text(f"{home}zed/x/\n")          # only the exact name is skipped
    assert scan_tree(tmp_path)["state"] != "pass"
