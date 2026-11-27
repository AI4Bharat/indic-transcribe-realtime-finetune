"""CLI for the back half: ``itdb-back`` (stand-alone) and ``register(subparsers)`` for the main ``itdb`` CLI.

Commands: backhalf (whole back half), readback, verify-attestation, input-cfg, doctor.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def register(sub: argparse._SubParsersAction) -> None:
    r = sub.add_parser("backhalf", help="dedup, split, mix, pack, read-back, report, attest a front-half run directory")
    r.add_argument("run_dir")
    r.add_argument("out_dir")
    r.add_argument("--model", choices=["core", "flex", "realtime"], default=None, help="default: from FINAL.json; a contradicting value is an error")
    r.add_argument("--registry", help="split registry JSON (reuse it across appends to keep splits stable)")
    r.add_argument("--tokenizer-dir", help="locked tokenizer directory (without it the attestation is UNVERIFIED)")
    r.add_argument("--no-near-dedup", action="store_true")
    r.add_argument("--lhotse-readback", action="store_true")
    r.add_argument("--export-profile", choices=["internal", "public"], default="internal")
    r.add_argument("--license-registry")
    r.add_argument("--nemo-python", help="NeMo 3.x interpreter for the NeMo-tar read-back (default $ITDB_NEMO_PYTHON)")
    r.add_argument("--split-ratios", metavar="TRAIN,DEV,TEST", help="for example 0.7,0.15,0.15 (default 0.96,0.02,0.02)")
    r.add_argument("--resplit", action="store_true",
                   help="discard the frozen split registry when the split ratios differ from the ones it was written with")
    r.set_defaults(fn=_run)
    b = sub.add_parser("readback", help="full read-back of a packed directory")
    b.add_argument("pack_dir")
    b.set_defaults(fn=_readback)
    v = sub.add_parser("verify-attestation", help="check an attestation against a packed directory")
    v.add_argument("attestation")
    v.add_argument("pack_dir")
    v.set_defaults(fn=_verify)
    c = sub.add_parser("input-cfg", help="write input_cfg.<fmt>.abs.yaml (absolute paths, for NeMo) again after moving a back-half directory")
    c.add_argument("out_dir", help="the back-half output directory (holds input_cfg.<fmt>.yaml and packed/)")
    c.set_defaults(fn=_input_cfg)
    d = sub.add_parser("doctor", help="environment, ffmpeg, licence closure, secret/path scan")
    d.add_argument("--repo", default=None, help="repository root to scan")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=_doctor)


def _run(a) -> int:
    from ..attest.final import FinalError
    from ..attest.pipeline import run_backhalf
    from ..split import SplitConfig
    split_cfg = None
    if a.split_ratios:
        try:
            tr, dv, te = (float(x) for x in a.split_ratios.split(","))
            split_cfg = SplitConfig(ratios={"train": tr, "dev": dv, "test": te})
            split_cfg.ratios_for("")
        except ValueError as e:
            print(f"error: --split-ratios wants three numbers TRAIN,DEV,TEST that sum to 1 ({e})", file=sys.stderr)
            return 1
    try:
        s = run_backhalf(a.run_dir, a.out_dir, model=a.model, registry_path=a.registry, tokenizer_dir=a.tokenizer_dir,
                         near_dedup=not a.no_near_dedup, lhotse_readback=a.lhotse_readback, export_profile=a.export_profile,
                         license_registry=a.license_registry, nemo_python=a.nemo_python, split_cfg=split_cfg,
                         resplit=a.resplit)
    except FinalError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    print(json.dumps(s, indent=1))
    return 0 if s["status"] == "PASS" else (2 if s["status"] == "UNVERIFIED" else 1)


def _readback(a) -> int:
    from ..pack.readback import readback
    rep = readback(a.pack_dir)
    print(json.dumps(rep.to_json(), indent=1))
    return 0 if rep.ok else 1


def _verify(a) -> int:
    """Exit 0 only for a PASS attestation that matches the pack; 2 for a matching UNVERIFIED one; 1 otherwise."""
    from ..attest.gate import attested_input_cfgs, verify_attestation
    att = json.loads(Path(a.attestation).read_text(encoding="utf-8"))
    errs = verify_attestation(att, a.pack_dir)
    if errs:
        print("\n".join(errs))
        return 1
    cfgs = attested_input_cfgs(a.pack_dir)
    print(f"attestation matches the pack: every file under {a.pack_dir}"
          + (f" and {', '.join(cfgs)} beside it" if cfgs else "") + " has the attested hash")
    status = att.get("status")
    if status == "PASS":
        print("gate status: PASS")
        return 0
    print(f"gate status: {status}. The data gate does not pass on this attestation (reasons: attestation_evidence.json)")
    return 2 if status == "UNVERIFIED" else 1


def _input_cfg(a) -> int:
    from ..mix.input_cfg import write_absolute_input_cfgs
    written = write_absolute_input_cfgs(a.out_dir)
    if not written:
        print(f"error: no input_cfg.<fmt>.yaml in {a.out_dir} (it is written for the nemo_tar and shar formats)", file=sys.stderr)
        return 1
    for p in written:
        print(p)
    return 0


def _doctor(a) -> int:
    from .checks import run_doctor
    rep = run_doctor(a.repo)
    if a.json:
        print(json.dumps(rep.to_json(), indent=1))
    else:
        for c in rep.checks:
            print(f"[{c.status:>4}] {c.name}: {c.detail}")
    return 0 if rep.ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="itdb-back")
    sub = p.add_subparsers(dest="cmd", required=True)
    register(sub)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
