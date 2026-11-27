#!/usr/bin/env python3
"""Licence/secret/internal-path scan of the whole repository (or PATH), without installing it:
    python scripts/scan_release.py [PATH]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "finetune" / "src"))
from indic_transcribe_finetune.release.scan import scan_tree  # noqa: E402

root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
rep = scan_tree(root, require_license_files=root.is_dir())
for r in rep["reasons"]:
    print(r, file=sys.stderr)
print(f"scan {rep['state']}: {rep['files_scanned']} files")
sys.exit(0 if rep["state"] == "pass" else 1)
