"""Export profiles. ``internal`` (default): no licence gate (the pack must not leave the organisation).
``public``: fail closed unless every row has ``redistribution_allowed = true`` AND a licence registered either in the built-in
SPDX allowlist or in a user licence registry (``itcontracts.license-registry/v1.0``, entries with ``redistribution: allowed``)."""
from __future__ import annotations

import json
from pathlib import Path

from indic_transcribe_contracts import validate

PUBLIC_SPDX_ALLOWLIST = frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "ODC-By-1.0", "Apache-2.0", "MIT",
                                   "BSD-3-Clause", "BSD-2-Clause", "Unlicense"})


def check_public_export(rows, registry_path=None) -> dict:
    """-> {"ok": bool, "problems": [...], "n_rows": int}"""
    allowed = set(PUBLIC_SPDX_ALLOWLIST)
    problems = []
    if registry_path:
        doc = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        errs = validate("license_registry", doc)
        if errs:
            problems.append(f"licence registry invalid: {errs[0]}")
        allowed |= {e["license_id"] for e in doc.get("entries", []) if e.get("redistribution") == "allowed"}
    bad_flag, bad_lic = set(), {}
    for r in rows:
        s = r["source"]
        if not s.get("redistribution_allowed"):
            bad_flag.add(s["source_id"])
        if s.get("license_id") not in allowed:
            bad_lic.setdefault(s.get("license_id"), set()).add(s["source_id"])
    if bad_flag:
        problems.append(f"redistribution_allowed is not true for sources {sorted(bad_flag)[:5]}")
    for lic, srcs in sorted(bad_lic.items(), key=lambda kv: str(kv[0])):
        problems.append(f"licence {lic!r} is not registered for public export (sources {sorted(srcs)[:3]})")
    return {"ok": not problems, "problems": problems, "n_rows": len(rows)}
