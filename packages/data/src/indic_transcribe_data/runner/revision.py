"""Code revision and dependency fingerprints that go into every stage key.

The revision is derived from the build itself, never from a constant: a hash of every ``*.py`` file of this package (so a
dirty working tree or an installed wheel both change it exactly when the code changes), plus (informational, in FINAL.json only: the git
commit, which would otherwise make every unrelated commit invalidate caches) plus the sha256 of the installed ``contracts.lock.json`` (reason codes, thresholds and
registries live in the contracts package: a contracts change can alter QA decisions, so it must invalidate caches).
``run.code_revision`` in a recipe is an explicit *label* that is mixed in, it never replaces the computed revision.
"""
from __future__ import annotations

import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path

from .. import __version__


# Sub-packages every stage depends on. A stage additionally hashes the sub-package its own class lives in, so a back-half
# edit does not invalidate front-half stages (and vice versa).
CORE_PACKAGES = ("runner", "ingest", "audio", "text", "qa", "config")
CORE_FILES = ("__init__.py", "util.py", "records.py")


@lru_cache(maxsize=32)
def source_tree_sha256(extra: tuple[str, ...] = ()) -> str:
    root = Path(__file__).resolve().parent.parent
    files = [root / f for f in CORE_FILES if (root / f).is_file()]
    for pkg in sorted(set(CORE_PACKAGES) | set(extra)):
        files += list((root / pkg).rglob("*.py")) if (root / pkg).is_dir() else []
    h = hashlib.sha256()
    for p in sorted(set(files)):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


@lru_cache(maxsize=1)
def git_commit() -> str:
    root = Path(__file__).resolve().parent
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()[:40] if out.returncode == 0 and out.stdout.strip() else ""
    except Exception:  # pragma: no cover - git absent
        return ""


@lru_cache(maxsize=1)
def contracts_lock_sha256() -> str:
    import indic_transcribe_contracts as c
    p = Path(c.__file__).resolve().parent / "contracts.lock.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"


def code_revision(recipe=None, proc_cls=None) -> str:
    label = (recipe.run.code_revision if recipe is not None else None) or ""
    extra: tuple[str, ...] = ()
    if proc_cls is not None:
        parts = proc_cls.__module__.split(".")
        if parts[0] == "indic_transcribe_data" and len(parts) > 2:
            extra = (parts[1],)
    rev = f"indic-transcribe-data/{__version__}+src.{source_tree_sha256(extra)[:16]}"
    return f"{label}|{rev}" if label else rev


def dependency_fingerprints() -> dict:
    """Every package whose behaviour can change output bytes or QA decisions."""
    from importlib import metadata
    out: dict[str, str] = {}
    for name in ("indic-transcribe-contracts", "numpy", "scipy", "pyarrow", "soundfile", "soxr", "pyloudnorm",
                 "webrtcvad-wheels", "webrtcvad", "regex", "pydantic", "pydantic-core", "PyYAML", "sentencepiece", "lhotse"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    out["contracts_lock_sha256"] = contracts_lock_sha256()
    try:
        import soundfile
        out["libsndfile"] = soundfile.__libsndfile_version__
    except Exception:  # pragma: no cover
        pass
    try:
        import soxr
        out["libsoxr"] = getattr(soxr, "__libsoxr_version__", "")
    except Exception:  # pragma: no cover
        pass
    try:  # ffmpeg is the decode fallback for containers libsndfile cannot open
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10)
        out["ffmpeg"] = r.stdout.splitlines()[0][:80] if r.returncode == 0 and r.stdout else ""
    except Exception:
        out["ffmpeg"] = ""
    return out
