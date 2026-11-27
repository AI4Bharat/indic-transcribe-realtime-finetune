"""Secret / internal-path / licence-file scan for the repository tree and for every export (R-12, R-13).

``itf scan PATH`` exits non-zero on any finding. Findings never print the secret itself (a short redacted
prefix only). A line containing ``itf-scan: allow`` is skipped (use sparingly, with a reason).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules", ".mypy_cache", "runs", "egg-info"}
TEXT_MAX = 2 * 1024 * 1024
_OK_HOME = r"(?!(?:user|you|username|runner|example|ubuntu|me|name|<)\b)"

SECRET_PATTERNS = {
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "wandb_key_assignment": re.compile(r"WANDB_API_KEY\s*[=:]\s*['\"]?[0-9a-f]{40}\b"),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{24,}"),
    "generic_secret_assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|passwd|password|token)\b\s*[=:]\s*['\"][A-Za-z0-9_\-/+=]{20,}['\"]"),
}
PATH_PATTERNS = {
    "home_directory": re.compile(r"/home/" + _OK_HOME + r"[A-Za-z0-9_.\-]+/"),
    "macos_home": re.compile(r"/Users/" + _OK_HOME + r"[A-Za-z0-9_.\-]+/"),
    "windows_home": re.compile(r"[A-Za-z]:\\Users\\(?!user\b|you\b)[A-Za-z0-9_.\-]+\\"),
    "cluster_mount": re.compile(r"(?<![A-Za-z0-9_.])/(?:projects|radiant|scratch|lustre)/[A-Za-z0-9_.\-]+/"),
    "internal_hostname": re.compile(r"\b[a-z0-9\-]+\.(?:internal|corp|local)\b(?!\.)|\bnode\d{2,4}\b"),
}
LICENSE_FILES = ("LICENSE", "NOTICE")


def _iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        # a `.git` FILE is the pointer of a git worktree / submodule checkout (an absolute local path), not content
        if p.is_file() and p.name != ".git" and not (set(p.relative_to(root).parts[:-1]) & SKIP_DIRS) and not any(
                part.endswith(".egg-info") for part in p.parts):
            yield p


def scan_text(text: str, name: str = "<text>") -> list[dict]:
    out = []
    for ln, line in enumerate(text.splitlines(), 1):
        if "itf-scan: allow" in line:
            continue
        for kind, pat in {**SECRET_PATTERNS, **PATH_PATTERNS}.items():
            m = pat.search(line)
            if m:
                out.append({"file": name, "line": ln, "kind": kind,
                            "category": "secret" if kind in SECRET_PATTERNS else "internal_path",
                            "match_prefix": m.group(0)[:6] + "..."})
    return out


def scan_tree(root: str | Path, require_license_files: bool = False) -> dict:
    root = Path(root)
    findings, scanned = [], 0
    for p in _iter_files(root):
        try:
            if p.stat().st_size > TEXT_MAX:
                continue
            data = p.read_bytes()
            if b"\0" in data[:4096]:
                continue
            text = data.decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        scanned += 1
        findings += scan_text(text, p.relative_to(root).as_posix() if root.is_dir() else p.name)
    missing = []
    if require_license_files and root.is_dir():
        missing = [n for n in LICENSE_FILES if not (root / n).is_file()]
    state = "fail" if findings or missing else "pass"
    return {"state": state, "files_scanned": scanned, "findings": findings, "missing_license_files": missing,
            "reasons": [f"{f['file']}:{f['line']} {f['kind']}" for f in findings] +
                       [f"missing {n}" for n in missing]}


def licence_gate(path: str | Path) -> dict | None:
    """``licence_closure`` gate of an export directory, from the licence record `itf export` wrote into its
    MODEL_PROVENANCE.json and a re-hash of the shipped texts. None when ``path`` is not an export directory."""
    import hashlib
    d = Path(path)
    prov = d / "MODEL_PROVENANCE.json"
    if not prov.is_file():
        return None
    lic = (json.loads(prov.read_text()).get("licences") or {})
    reasons = []
    if lic.get("closure") != "complete":
        reasons.append(f"export licence closure is {lic.get('closure')!r}: missing {lic.get('missing')}, "
                       f"not approved {lic.get('unapproved')}")
    for name, sha in (lic.get("files") or {}).items():
        f = d / "LICENSES" / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            reasons.append(f"LICENSES/{name} is missing or differs from the text recorded at export")
    if not (d / "NOTICE").is_file():
        reasons.append("NOTICE is missing from the export")
    return {"state": "fail" if reasons else "pass", "reasons": reasons}


def write(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2))
