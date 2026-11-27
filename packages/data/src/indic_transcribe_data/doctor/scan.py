"""Secret and internal-path scanner with a built-in seeded self-test.

``seeded_selftest`` writes canaries (assembled at run time so this file itself never contains them) into
a temporary directory and fails unless every one is detected: a scanner that finds nothing is not
evidence of a clean tree.
"""
from __future__ import annotations

import getpass
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".mypy_cache", "build", "dist"}
_SKIP_SUFFIX = {".pyc", ".flac", ".wav", ".tar", ".gz", ".parquet", ".png", ".jpg", ".whl", ".model", ".zst", ".npz"}
_PLACEHOLDER_USERS = {"user", "you", "name", "username", "me", "someone", "runner", "ubuntu", "root", "nobody"}


def _p(*parts: str) -> str:
    return "".join(parts)


SECRET_PATTERNS = {
    "hf_token": re.compile(_p(r"\bhf", r"_[A-Za-z0-9]{30,}\b")),
    "openai_style_key": re.compile(_p(r"\bsk", r"-[A-Za-z0-9_\-]{20,}\b")),
    "aws_access_key": re.compile(_p(r"\bAK", r"IA[0-9A-Z]{16}\b")),
    "github_token": re.compile(_p(r"\bgh", r"[pousr]_[A-Za-z0-9]{36,}\b")),
    "slack_token": re.compile(_p(r"\bxo", r"x[baprs]-[A-Za-z0-9\-]{10,}")),
    "private_key_block": re.compile(_p(r"-----BEGIN (?:[A-Z]+ )?PRIV", r"ATE KEY-----")),
    "assigned_secret": re.compile(r"""(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d|wandb[_-]?key)\b\s*[:=]\s*['"][A-Za-z0-9_\-/+=.]{16,}['"]"""),
    "wandb_key": re.compile(r"(?i)wandb[^\n]{0,30}\b[0-9a-f]{40}\b"),
}
PATH_PATTERNS = {
    "home_path": re.compile(_p(r"(?:/ho", r"me|/Us", r"ers)/([A-Za-z_][A-Za-z0-9_.\-]*)/")),
    "windows_user_path": re.compile(_p(r"[A-Za-z]:\\\\?Us", r"ers\\\\?([A-Za-z_][A-Za-z0-9_.\-]*)")),
    "cluster_mount": re.compile(_p(r"(?<![A-Za-z0-9_.])/(?:proj", r"ects|rad", r"iant|sc", r"ratch|mn", r"t/[a-z]+data)/[A-Za-z0-9_.\-]+")),
}


@dataclass(frozen=True)
class Finding:
    kind: str
    file: str
    line: int
    match: str       # redacted

    def __str__(self):
        return f"{self.file}:{self.line}: {self.kind} ({self.match})"


def _redact(s: str) -> str:
    return s[:4] + "..." + f"[{len(s)}]" if len(s) > 8 else "***"


def scan_text(text: str, name: str, extra_literals: tuple[str, ...] = ()) -> list[Finding]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for kind, rx in SECRET_PATTERNS.items():
            for m in rx.finditer(line):
                out.append(Finding(kind, name, i, _redact(m.group(0))))
        for kind, rx in PATH_PATTERNS.items():
            for m in rx.finditer(line):
                user = m.group(1) if m.groups() else ""
                if kind in ("home_path", "windows_user_path") and (user.lower() in _PLACEHOLDER_USERS or user.startswith(("<", "$", "{"))):
                    continue
                out.append(Finding(kind, name, i, _redact(m.group(0))))
        for lit in extra_literals:
            if lit and lit in line:
                out.append(Finding("local_identity", name, i, _redact(lit)))
    return out


def local_identity_literals() -> tuple[str, ...]:
    lits = []
    try:
        u = getpass.getuser()
        if len(u) >= 4 and u.lower() not in _PLACEHOLDER_USERS:
            lits.append(u)
    except Exception:  # noqa: BLE001
        pass
    home = str(Path.home())
    if len(home) > 6:
        lits.append(home)
    return tuple(lits)


def scan_tree(root, *, extra_literals: tuple[str, ...] | None = None, skip_files: tuple[str, ...] = ()) -> list[Finding]:
    root = Path(root)
    lits = local_identity_literals() if extra_literals is None else extra_literals
    findings: list[Finding] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info"))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = str(p.relative_to(root))
            if p.suffix in _SKIP_SUFFIX or rel in skip_files or fn == ".git":   # `.git` FILE: worktree / submodule pointer
                continue
            try:
                if p.stat().st_size > 2_000_000:
                    continue
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            findings += scan_text(text, rel, lits)
    return findings


def seeded_selftest() -> list[str]:
    """Problems ([] = the scanner detects every seeded canary and ignores benign placeholders)."""
    canaries = {
        "hf_token": _p("tok = '", "hf", "_", "A" * 34, "'"),
        "aws_access_key": _p("AK", "IA", "ABCDEFGHIJKLMNOP"),
        "private_key_block": _p("-----BEGIN RSA PRIV", "ATE KEY-----"),
        "assigned_secret": _p("api", "_key = '", "abcd1234abcd1234abcd'"),
        "home_path": _p("/ho", "me/", "alice", "/data/x.wav"),
        "windows_user_path": _p("C:\\", "Us", "ers\\", "bob", "\\x"),
        "cluster_mount": _p("/proj", "ects/", "team"),
        "local_identity": "zz-seeded-identity-zz",
    }
    benign = _p("path = '/ho", "me/user/data'  # placeholder, and api_key = None")
    problems = []
    with tempfile.TemporaryDirectory(prefix="itdb-scan-") as d:
        for i, (k, v) in enumerate(canaries.items()):
            (Path(d) / f"canary_{i}.txt").write_text(v + "\n", encoding="utf-8")
        (Path(d) / "benign.txt").write_text(benign + "\n", encoding="utf-8")
        found = scan_tree(d, extra_literals=("zz-seeded-identity-zz",))
    kinds = {f.kind for f in found}
    for k in canaries:
        if k not in kinds:
            problems.append(f"seeded canary not detected: {k}")
    if any(f.file == "benign.txt" for f in found):
        problems.append("benign placeholder flagged")
    return problems
