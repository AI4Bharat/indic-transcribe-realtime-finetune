"""Publish-state machine. Publishable only if EVERY gate passes; a gate that was not evaluated is
``insufficient_evidence``, never ``pass``. An explicit override yields ``unverified`` metadata (model-card
warning), never ``pass``."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

REQUIRED_GATES = ("run_manifest_valid", "licence_closure", "secret_path_scan", "benchmark_usage_declared",
                  "exact_overlap_zero", "forgetting", "flex_modes", "safety", "tokenizer_parity",
                  "export_roundtrip")
SCHEMA = "itf.publish-state/v1"
#: computed by `itf certify` itself from the evaluation results and the run dir; a --gate-file may not supply them
COMPUTED_GATES = ("run_manifest_valid", "forgetting", "flex_modes", "safety")
SUPPLIED_GATES = tuple(g for g in REQUIRED_GATES if g not in COMPUTED_GATES)
#: supplied gates that are about one export: their gate file must name it (``itf scan|parity --gate-out`` do)
EXPORT_GATES = ("licence_closure", "secret_path_scan", "tokenizer_parity", "export_roundtrip")
#: supplied gates that are your declarations about one run: their gate file must name the run (or the export)
DECLARED_GATES = ("benchmark_usage_declared", "exact_overlap_zero")
SUBJECT_KEY = "subject"
GATE_STATES = ("pass", "fail", "insufficient_evidence", "not_applicable")
#: states a --gate-file may give; only `itf certify` decides that a gate does not apply (flex_modes for Core)
SUPPLIED_STATES = ("pass", "fail", "insufficient_evidence")
_SEVERITY = {"fail": 3, "insufficient_evidence": 2, "pass": 1, "not_applicable": 0}
# how a gate that `itf certify` cannot compute itself gets evaluated (shown instead of a bare "gate not evaluated")
GATE_HINTS = {
    "licence_closure": "run `itf scan <export dir> --gate-out gates_scan.json` and pass that file with --gate-file",
    "secret_path_scan": "run `itf scan <export dir> --gate-out gates_scan.json` and pass that file with --gate-file",
    "benchmark_usage_declared": 'declare it in a --gate-file JSON: {"benchmark_usage_declared": {"state": "pass", "reasons": ["..."]}}',
    "exact_overlap_zero": 'supply your train/eval overlap check in a --gate-file JSON: {"exact_overlap_zero": {"state": "pass", "reasons": ["..."]}}',
    "tokenizer_parity": "run `itf parity ... --gate-out gates_parity.json` on the export and pass that file with --gate-file",
    "export_roundtrip": "run `itf parity ... --fixtures ... --gate-out gates_parity.json` on the export and pass that file with --gate-file",
    "flex_modes": "Flex only: per-mode evaluation",
}


class GateFileError(ValueError):
    pass


def load_gate_file(path: str | Path) -> dict[str, dict]:
    """Read and validate one ``--gate-file``: a JSON object ``{gate: {"state": ..., "reasons": [...]}}`` whose keys are
    the gates `itf certify` does not compute (:data:`SUPPLIED_GATES`). Each returned gate records the file it came from.

    Refused: a gate that certify computes itself (a file must never be able to replace a computed ``fail``), an
    unknown gate name (a typo would otherwise be ignored and the gate silently stay unevaluated), a bad shape."""
    import hashlib
    p = Path(path)
    raw = p.read_bytes()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        raise GateFileError(f"{p}: not valid JSON ({e})") from e
    if not isinstance(doc, dict) or not doc:
        raise GateFileError(f"{p}: a gate file is a non-empty JSON object {{gate: {{state, reasons}}}}; "
                            "write one with `itf scan --gate-out` / `itf parity --gate-out`")
    subject = doc.pop(SUBJECT_KEY, None) if isinstance(doc, dict) else None
    if subject is not None and (not isinstance(subject, dict) or not all(
            isinstance(k, str) and isinstance(x, (str, type(None))) for k, x in subject.items())):
        raise GateFileError(f"{p}: \"{SUBJECT_KEY}\" must be an object such as "
                            '{"export_provenance_sha256": "...", "run_id": "..."}')
    if not doc:
        raise GateFileError(f"{p}: the gate file names no gate")
    out = {}
    for g, v in doc.items():
        if g in COMPUTED_GATES:
            raise GateFileError(f"{p}: gate {g!r} is computed by `itf certify` from the evaluation results and cannot be "
                                "supplied or overridden by a gate file (use --override to publish as UNVERIFIED)")
        if g not in SUPPLIED_GATES:
            raise GateFileError(f"{p}: unknown gate {g!r}; a gate file may supply: {', '.join(SUPPLIED_GATES)}")
        if not isinstance(v, dict) or v.get("state") not in SUPPLIED_STATES:
            raise GateFileError(f"{p}: gate {g!r} must be an object with \"state\" in {list(SUPPLIED_STATES)} "
                                "and an optional \"reasons\" list (every supplied gate applies to every model: "
                                "\"not_applicable\" would skip it)")
        reasons = v.get("reasons", [])
        if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
            raise GateFileError(f"{p}: gate {g!r}: \"reasons\" must be a list of strings")
        out[g] = {"state": v["state"], "reasons": list(reasons),
                  "source": {"file": p.name, "sha256": hashlib.sha256(raw).hexdigest(), SUBJECT_KEY: subject}}
    return out


def _worse(gate: dict, state: str, reason: str) -> dict:
    if _SEVERITY[state] <= _SEVERITY[gate["state"]]:
        return gate
    return {**gate, "state": state, "reasons": list(gate.get("reasons", [])) + [reason]}


def bind_supplied(supplied: dict[str, dict], export_sha256: str | None, run_id: str | None) -> dict[str, dict]:
    """Keep a supplied gate only for the export / run being certified. A gate file about an export must name that
    export's MODEL_PROVENANCE.json sha256; a declaration must name the run (its run_id) or the export. Unnamed: at best
    insufficient_evidence; naming another export or run: fail. A file can only make its gate worse here, never better."""
    out = {}
    for g, v in supplied.items():
        subj = (v.get("source") or {}).get(SUBJECT_KEY) or {}
        name = (v.get("source") or {}).get("file", "gate file")
        on_export = bool(export_sha256) and subj.get("export_provenance_sha256") == export_sha256
        if g in EXPORT_GATES:
            if not export_sha256:
                v = _worse(v, "insufficient_evidence", f"{name}: pass --export <export dir> so certify can check that this "
                           "gate file is about the export being certified")
            elif not subj.get("export_provenance_sha256"):
                v = _worse(v, "insufficient_evidence", f"{name} names no export (hand-written or from an older itf); "
                           "re-run `itf scan|parity --gate-out` on the export")
            elif not on_export:
                v = _worse(v, "fail", f"{name} is about another export (provenance sha256 "
                           f"{subj['export_provenance_sha256'][:12]}, certified export {export_sha256[:12]})")
        elif not on_export and not (run_id and subj.get("run_id") == run_id):
            if not subj.get("run_id") and not subj.get("export_provenance_sha256"):
                v = _worse(v, "insufficient_evidence", f"{name} names no run: add "
                           f'"{SUBJECT_KEY}": {{"run_id": "<run_id from run_state.json>"}} to the declaration')
            else:
                v = _worse(v, "fail", f"{name} is a declaration about another run or export ({subj})")
        out[g] = v
    return out


def merge_supplied(gates: dict[str, dict], supplied: dict[str, dict]) -> None:
    """Add supplied gates to ``gates``; when two files give the same gate, the worse state stands."""
    for g, v in supplied.items():
        if g not in gates or _SEVERITY[v["state"]] > _SEVERITY[gates[g]["state"]]:
            gates[g] = v


def write_gate_file(path: str | Path, gates: dict[str, dict], subject: dict | None = None) -> None:
    """Write gates in the ``--gate-file`` format (used by `itf scan --gate-out` and `itf parity --gate-out`).
    ``subject``: the export (and run) the gates are about, which `itf certify --export` checks."""
    doc = {g: {"state": v["state"], "reasons": list(v.get("reasons", []))} for g, v in gates.items()}
    if subject:
        doc[SUBJECT_KEY] = subject
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def publish_state(gates: dict[str, dict], override: str | None = None, family: str = "core") -> dict:
    """``gates``: name -> {"state": pass|fail|insufficient_evidence|not_applicable, "reasons": [...]}."""
    reasons, states = [], []
    for g in REQUIRED_GATES:
        v = gates.get(g)
        if v is None:
            v = {"state": "insufficient_evidence", "reasons": [f"gate not evaluated by this command: {GATE_HINTS.get(g, 'supply it with --gate-file')}"]}
        s = v["state"]
        if s == "not_applicable":
            continue
        states.append(s)
        reasons += [f"{g}: {s}: {r}" for r in v.get("reasons", [])] if s != "pass" else []
        if s != "pass" and not v.get("reasons"):
            reasons.append(f"{g}: {s}")
    state = "fail" if "fail" in states else "insufficient_evidence" if "insufficient_evidence" in states else "pass"
    doc = {"schema": SCHEMA, "state": state, "publishable": state == "pass", "reasons": reasons,
           "gates": {g: gates.get(g, {"state": "insufficient_evidence", "reasons": ["gate not evaluated"]})
                     for g in REQUIRED_GATES}, "unverified_override": None,
           "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if override:
        doc.update(state="unverified", publishable=False, unverified_override=override)
        doc["model_card_warning"] = ("UNVERIFIED: published with an explicit override of failed or missing "
                                     f"gates ({override}). Do not present as certified.")
    return doc


def write(doc: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True))
