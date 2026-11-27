"""Licence closure, NOTICE and MODEL_PROVENANCE.json shared by every export (D-decisions "Model export
licences", R-12). Licence texts are REFERENCED, never generated or combined: the caller supplies the
directory holding the two upstream texts (copied verbatim from the base release); this code only
copies and hashes them."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

from ..errors import ItfError

REQUIRED_LICENSES = ("INDIC_OPEN_MODEL_LICENSE.txt", "NVIDIA_CC_BY_4.0.txt")
#: sha256 of each verbatim licence text SHIPPED in this package (``licenses/``): the Indic Open Model License is
#: copied from the released core model licence file; the CC-BY-4.0 text is the official Creative Commons legal
#: code (Debian common-licenses copy). Any other bytes are "unapproved" and leave the export UNVERIFIED.
#: Counsel sign-off for publication is still recorded separately (``counsel_approval``).
APPROVED_LICENSE_SHA256: dict[str, frozenset] = {
    "INDIC_OPEN_MODEL_LICENSE.txt": frozenset({"b39f2a9cb2d5ace3a03f4425cbc6db38ebd9a53ab7a7648d67dc1e0998ad75c2"}),
    "NVIDIA_CC_BY_4.0.txt": frozenset({"9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"}),
}
#: packaged licence directory (the default ``--license-dir``)
PACKAGED_LICENSE_DIR = Path(__file__).resolve().parent.parent / "licenses"
NOTICE_TEXT = """This package contains a model derived from the Indic-Transcribe release, which is itself
derived from NVIDIA canary-1b-v2 (https://huggingface.co/nvidia/canary-1b-v2), licensed by NVIDIA under
CC-BY-4.0. Modifications: fine-tuning for Indic languages.

Model weights in this package are distributed under the Indic Open Model License; the NVIDIA attribution
above is a separate notice and does not replace it. Neither licence text has been merged, edited or
superseded here: see LICENSES/. Whether your intended use is permitted by both is your responsibility.
"""


#: Realtime. The model weights are distributed under the Indic Open Model License, the same licence and the same verbatim
#: text as the Core and Flex models (the text is generic: it covers the models named in each model card). The upstream base
#: model is NVIDIA nemotron-3.5-asr-streaming-0.6b under OpenMDW-1.1, which requires every distribution to retain a copy of
#: the agreement and all copyright and origin notices; that text is shipped in ``licenses/`` byte-identical to
#: ``1.1/LICENSE.OpenMDW-1.1`` of github.com/OpenMDW/openmdw at commit 2a0fbf70, and is used whenever the exporter's licence
#: directory does not carry it. The two texts are separate notices; neither is merged into or supersedes the other.
REALTIME_REQUIRED_LICENSES = ("INDIC_OPEN_MODEL_LICENSE.txt", "OPENMDW_1.1.txt")
REALTIME_APPROVED_LICENSE_SHA256: dict[str, frozenset] = {
    "INDIC_OPEN_MODEL_LICENSE.txt": APPROVED_LICENSE_SHA256["INDIC_OPEN_MODEL_LICENSE.txt"],
    "OPENMDW_1.1.txt": frozenset({"2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"}),
}
#: realtime texts taken from the packaged directory when the exporter's licence directory lacks them
REALTIME_PACKAGED_FALLBACK = ("OPENMDW_1.1.txt",)
REALTIME_NOTICE_TEXT = """This package contains a model derived from the Indic-Transcribe Realtime release, which is itself a
derivative of NVIDIA nemotron-3.5-asr-streaming-0.6b (https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
released by NVIDIA under OpenMDW-1.1 (https://openmdw.ai/license/1-1/). Modifications: training and fine-tuning for
Indic languages with per-language output vocabularies.

Model weights in this package are distributed under the Indic Open Model License. OpenMDW-1.1 requires that a copy of
the agreement and all copyright and origin notices are retained with any distribution of the model materials; the
NVIDIA notice above is a separate notice and does not replace the Indic Open Model License. Neither licence text has
been merged, edited or superseded here: see LICENSES/. Whether your intended use is permitted by both is your
responsibility.
"""


class LicenseClosureError(ItfError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def copy_licenses(license_dir: str | Path | None, out_dir: Path, allow_missing: bool = False,
                  approved: dict | None = None, family: str | None = None) -> dict:
    """Copy the two required texts into ``out_dir/LICENSES`` and write NOTICE. Returns the closure record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    realtime = family == "realtime"
    required = REALTIME_REQUIRED_LICENSES if realtime else REQUIRED_LICENSES
    (out_dir / "NOTICE").write_text(REALTIME_NOTICE_TEXT if realtime else NOTICE_TEXT, encoding="utf-8")
    if approved is None:
        approved = REALTIME_APPROVED_LICENSE_SHA256 if realtime else APPROVED_LICENSE_SHA256
    rec = {"required": list(required), "files": {}, "missing": [], "unapproved": [], "closure": "complete"}
    src = Path(license_dir) if license_dir else None   # None: caller decides (CLI defaults to PACKAGED_LICENSE_DIR)
    for name in required:
        p = src / name if src else None
        if realtime and name in REALTIME_PACKAGED_FALLBACK and (p is None or not p.is_file()):
            p = PACKAGED_LICENSE_DIR / name
        if p is None or not p.is_file() or p.stat().st_size == 0:
            rec["missing"].append(name)
            continue
        (out_dir / "LICENSES").mkdir(exist_ok=True)
        shutil.copyfile(p, out_dir / "LICENSES" / name)
        rec["files"][name] = sha256_bytes(p.read_bytes())
        if rec["files"][name] not in approved.get(name, frozenset()):
            rec["unapproved"].append(name)       # present, but not byte-identical to a counsel-approved text
    if rec["missing"] or rec["unapproved"]:
        rec["closure"] = "incomplete"
        if not allow_missing:
            raise LicenseClosureError(
                f"licence closure incomplete: missing {rec['missing']}, not counsel-approved {rec['unapproved']} in "
                f"{license_dir!r} (texts must be byte-identical to the approved hashes). Pass --license-dir with "
                "the verbatim upstream texts (export.license_closure: required), or --allow-missing-licenses to "
                "stamp the export UNVERIFIED (never publishable).")
    return rec


def write_provenance(out_dir: Path, *, kind: str, base: dict, run: dict | None, closure: dict, hashes: dict,
                     extra: dict | None = None) -> dict:
    doc = {"schema": "itf.model-provenance/v1", "kind": kind, "created_at":
           dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "base_model": base,
           "run": run or {}, "licences": closure, "file_sha256": hashes,
           "counsel_approval": "required_before_publication",
           "status": "UNVERIFIED" if (closure["closure"] != "complete" or any(
               str(f).endswith("unverified") for f in ((run or {}).get("flags") or []))) else "needs_publish_state_pass",
           **(extra or {})}
    (out_dir / "MODEL_PROVENANCE.json").write_text(json.dumps(doc, indent=2, sort_keys=True))
    return doc


def hash_tree(root: Path, skip: tuple = ("MODEL_PROVENANCE.json", "hashes.json")) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in skip:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 20):
                    h.update(b)
            out[p.relative_to(root).as_posix()] = h.hexdigest()
    return out


PROVENANCE_FILE = "MODEL_PROVENANCE.json"


def export_root(path: str | Path) -> Path | None:
    """The export directory holding ``path`` (the directory itself or a file in it), or None if it is not an export."""
    p = Path(path)
    d = p if p.is_dir() else p.parent
    return d if (d / PROVENANCE_FILE).is_file() else None


def export_subject(path: str | Path) -> dict | None:
    """What a gate file written about an export names: the sha256 of the export's MODEL_PROVENANCE.json (which lists
    every exported file's sha256) and the run it was exported from. None when ``path`` is not inside an export."""
    d = export_root(path)
    if d is None:
        return None
    raw = (d / PROVENANCE_FILE).read_bytes()
    return {"export_provenance_sha256": sha256_bytes(raw),
            "run_id": ((json.loads(raw).get("run") or {}).get("run_id"))}


def verify_export(path: str | Path) -> tuple[dict, str, list[str]]:
    """(provenance, its sha256, problems): every file the provenance lists must still have its recorded sha256, and the
    directory must hold no other file (a gate file or an edited copy left inside would be scanned as part of it)."""
    d = export_root(path)
    if d is None:
        raise ItfError(f"{path} is not an itf export directory (no {PROVENANCE_FILE})")
    raw = (d / PROVENANCE_FILE).read_bytes()
    doc = json.loads(raw)
    recorded = doc.get("file_sha256") or {}
    now = hash_tree(d)
    problems = [f"export file {n} changed or missing since `itf export`" for n, h in recorded.items() if now.get(n) != h]
    problems += [f"export directory holds {n}, which `itf export` did not write" for n in now if n not in recorded]
    return doc, sha256_bytes(raw), problems
