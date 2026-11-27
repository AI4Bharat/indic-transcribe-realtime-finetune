"""``itdb doctor``: environment, versions, ffmpeg, licence closure, secret/path scan."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

from . import scan

REQUIRED = ("indic-transcribe-contracts", "numpy", "pyarrow", "soundfile", "jinja2", "jsonschema", "PyYAML")
OPTIONAL = ("lhotse", "sentencepiece", "torch", "nemo_toolkit")
# SPDX-like tokens accepted by the licence closure (permissive; copyleft needs an explicit entry in third_party.md)
ALLOWED = ("MIT", "BSD", "Apache", "ISC", "PSF", "Python Software Foundation", "Unlicense", "CC0", "HPND", "Zlib")
# weak copyleft is accepted only when the package is explicitly recorded as such in LICENSES/third_party.md
REVIEWED_COPYLEFT = ("MPL", "LGPL")
# NVIDIA CUDA runtime wheels pulled in by a GPU torch (proprietary CUDA EULA, installed on the user's machine, never
# redistributed by this repo): accepted by name prefix when their licence is NVIDIA's or unstated.
NVIDIA_RUNTIME_PREFIXES = ("nvidia-", "cuda-")


@dataclass
class Check:
    name: str
    status: str          # ok | warn | fail | skip
    detail: str = ""

    def to_json(self):
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class DoctorReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(c.status == "fail" for c in self.checks)

    def add(self, name, status, detail=""):
        self.checks.append(Check(name, status, detail))

    def to_json(self):
        return {"schema": "itdb.doctor/v1", "ok": self.ok, "checks": [c.to_json() for c in self.checks]}


def _ver(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_python(rep):
    v = sys.version_info
    rep.add("python", "ok" if v >= (3, 10) else "fail", f"{v.major}.{v.minor}.{v.micro} (>= 3.10 required)")


def check_packages(rep):
    for n in REQUIRED:
        v = _ver(n)
        rep.add(f"package:{n}", "ok" if v else "fail", v or "not installed")
    for n in OPTIONAL:
        v = _ver(n)
        rep.add(f"package:{n}", "ok" if v else "skip", v or "optional, not installed")


def check_contract_lock(rep):
    try:
        from indic_transcribe_contracts import verify_lock
        probs = verify_lock()
        rep.add("contracts.lock", "ok" if not probs else "fail", "; ".join(probs) or "committed lock matches the code")
    except Exception as exc:  # noqa: BLE001
        rep.add("contracts.lock", "fail", f"{type(exc).__name__}: {exc}")


def check_ffmpeg(rep):
    exe = shutil.which("ffmpeg")
    if not exe:
        rep.add("ffmpeg", "fail", "ffmpeg not found on PATH")
        return
    try:
        out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, timeout=20).stdout
        first = out.splitlines()[0] if out else "?"
        rep.add("ffmpeg", "ok", first[:100])
        bc = subprocess.run([exe, "-hide_banner", "-buildconf"], capture_output=True, text=True, timeout=20).stdout
        rep.add("ffmpeg:libsoxr", "ok" if "--enable-libsoxr" in bc else "warn",
                "libsoxr enabled" if "--enable-libsoxr" in bc else "libsoxr not in the build (D-13 resampling is done by the soxr module, not ffmpeg)")
        rep.add("ffmpeg:flac", "ok" if "flac" in subprocess.run([exe, "-hide_banner", "-codecs"], capture_output=True, text=True, timeout=20).stdout else "fail", "flac codec")
    except Exception as exc:  # noqa: BLE001
        rep.add("ffmpeg", "fail", f"{type(exc).__name__}")


def check_soundfile(rep):
    try:
        import soundfile as sf
        fm = sf.available_formats()
        rep.add("soundfile:FLAC", "ok" if "FLAC" in fm else "fail", f"libsndfile {sf.__libsndfile_version__}")
    except Exception as exc:  # noqa: BLE001
        rep.add("soundfile:FLAC", "fail", f"{type(exc).__name__}")


def _license_of(dist) -> str:
    md = dist.metadata
    lic = (md.get("License-Expression") or md.get("License") or "").strip()
    cls = [c for c in (md.get_all("Classifier") or []) if c.startswith("License ::")]
    if (not lic or len(lic) > 80 or "\n" in lic) and cls:
        lic = cls[0].split("::")[-1].strip()
    return lic or "UNKNOWN"


def runtime_roots() -> tuple:
    """Roots of the closure: the installed project's own ``Requires-Dist`` (not a hand-written list)."""
    roots = []
    for dist in ("indic-transcribe-data", "indic-transcribe-contracts"):
        try:
            for r in metadata.distribution(dist).requires or []:
                if "extra ==" not in r:
                    roots.append(re.split(r"[ ;<>=!~\[(]", r, maxsplit=1)[0])
        except metadata.PackageNotFoundError:
            pass
    return tuple(dict.fromkeys(list(REQUIRED) + roots))


def dependency_closure(roots=None) -> dict[str, str]:
    roots = roots or runtime_roots()
    seen: dict[str, str] = {}
    stack = list(roots)
    while stack:
        n = stack.pop()
        key = re.sub(r"[-_.]+", "-", n).lower()
        if key in seen:
            continue
        try:
            d = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = _license_of(d)
        for r in d.requires or []:
            if "extra ==" in r:
                continue
            stack.append(re.split(r"[ ;<>=!~\[(]", r, maxsplit=1)[0])
    return seen


def check_license_closure(rep, repo_root: Path | None):
    clo = dependency_closure()
    recorded = ""
    if repo_root and (repo_root / "LICENSES" / "third_party.md").exists():
        recorded = (repo_root / "LICENSES" / "third_party.md").read_text(encoding="utf-8").lower()
    bad, unrecorded = [], []
    for name, lic in sorted(clo.items()):
        is_recorded = bool(recorded) and name.replace("-", "") in re.sub(r"[-_.]+", "", recorded)
        copyleft = any(c in lic for c in REVIEWED_COPYLEFT)
        nv_runtime = name.startswith(NVIDIA_RUNTIME_PREFIXES) and (lic == "UNKNOWN" or "nvidia" in lic.lower())
        if not any(a.lower() in lic.lower() for a in ALLOWED) and not (copyleft and is_recorded) and not nv_runtime:
            bad.append(f"{name}: {lic}")
        if recorded and not is_recorded and not nv_runtime:
            unrecorded.append(name)
    if bad:
        rep.add("licence_closure", "fail", f"{len(bad)} dependencies outside the allowlist: " + "; ".join(bad[:6]))
    elif unrecorded:
        rep.add("licence_closure", "fail", f"{len(unrecorded)} dependencies not listed in LICENSES/third_party.md: " + ", ".join(unrecorded[:8]))
    else:
        rep.add("licence_closure", "ok", f"{len(clo)} distributions, all allowlisted"
                + ("" if recorded else " (LICENSES/third_party.md not found)"))


def check_scan(rep, repo_root: Path | None):
    probs = scan.seeded_selftest()
    rep.add("scan:seeded_selftest", "ok" if not probs else "fail", "; ".join(probs) or "every seeded canary detected, placeholders ignored")
    if repo_root is None:
        rep.add("scan:tree", "skip", "no repository root given")
        return
    f = scan.scan_tree(repo_root)
    rep.add("scan:tree", "ok" if not f else "fail",
            "no secrets or internal paths" if not f else f"{len(f)} finding(s): " + "; ".join(str(x) for x in f[:5]))


def run_doctor(repo_root=None) -> DoctorReport:
    rep = DoctorReport()
    root = Path(repo_root).resolve() if repo_root else None
    check_python(rep)
    check_packages(rep)
    check_contract_lock(rep)
    check_ffmpeg(rep)
    check_soundfile(rep)
    check_license_closure(rep, root)
    check_scan(rep, root)
    return rep
