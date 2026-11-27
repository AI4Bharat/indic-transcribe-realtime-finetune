"""``itcontracts`` command line: build-schemas | build-examples | build-lock | verify-lock | validate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import lockgen, schemas, validators
from .tokenizer_lock import find_assets_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="itcontracts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-schemas")
    p = sub.add_parser("build-lock")
    p.add_argument("--tokenizer-dir", help="directory containing core/ and flex/ released tokenizer files")
    sub.add_parser("build-examples")
    sub.add_parser("verify-lock")
    v = sub.add_parser("validate")
    v.add_argument("schema", choices=sorted(validators.VALIDATORS))
    v.add_argument("jsonl")
    v.add_argument("--model", choices=["core", "flex", "realtime"])
    a = ap.parse_args(argv)
    if a.cmd == "build-schemas":
        for p_ in schemas.build_schemas():
            print(p_)
        return 0
    if a.cmd == "build-lock":
        ids = None
        if a.tokenizer_dir:
            ids = lockgen.lang_token_ids_from_dirs({m: Path(a.tokenizer_dir) / m for m in ("core", "flex")})
        elif (c := find_assets_dir("core")) and (f := find_assets_dir("flex")):
            ids = lockgen.lang_token_ids_from_dirs({"core": c, "flex": f})
        lockgen.lock_path().write_text(lockgen.render_lock(lockgen.build_lock(ids)), encoding="utf-8")
        print(lockgen.lock_path())
        return 0
    if a.cmd == "build-examples":
        from importlib import resources

        from .testing.fixtures import write_examples
        for p_ in write_examples(Path(str(resources.files("indic_transcribe_contracts").joinpath("examples")))):
            print(p_)
        return 0
    if a.cmd == "verify-lock":
        probs = lockgen.verify_lock()
        print("\n".join(probs) or "lock ok")
        return 1 if probs else 0
    bad = 0
    with open(a.jsonl, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            kw = {"model": a.model} if a.model and a.schema.endswith("row") else {}
            errs = validators.validate(a.schema, json.loads(line), **kw)
            if errs:
                bad += 1
                print(f"line {n}: {'; '.join(errs[:3])}")
    print(f"{bad} invalid row(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
