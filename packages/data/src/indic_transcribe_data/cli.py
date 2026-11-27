"""`itdb` command line. Subcommands from sibling packages (e.g. WP3's `doctor`) register through the `itdb.commands`
entry-point group: each entry point is a callable `register(subparsers)`."""
from __future__ import annotations

import argparse
import sys
from importlib.metadata import entry_points
from pathlib import Path

from . import __version__

EXIT_OK, EXIT_ERROR, EXIT_HARD_FAIL = 0, 1, 3


def _cmd_run(a) -> int:
    from .config import RecipeError, load_recipe
    from .runner import HardFailError, run_pipeline
    from .runner.runner import StageSelectionError, StageStale
    try:
        recipe = load_recipe(a.recipe)
        run_dir = Path(a.run_dir) if a.run_dir else Path(recipe.run.work_dir or f"work/{recipe.run.name}")
        res = run_pipeline(recipe, run_dir, from_stage=a.from_stage, to_stage=a.to_stage, workers=a.workers,
                           keep_work=a.keep_work, verify_sources=a.verify_sources)
    except RecipeError as e:
        print(f"recipe error: {e}", file=sys.stderr)
        return EXIT_ERROR
    except HardFailError as e:
        print(f"HARD FAIL: {e}", file=sys.stderr)
        return EXIT_HARD_FAIL
    except (StageStale, StageSelectionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR
    print(f"run {run_dir} status={res.status} stages={[s.id for s in res.stages]}")
    for stage, per in res.hard_fails.items():
        print(f"[{stage}] hard-fail items by reason: " + ", ".join(f"{k} x{v}" for k, v in sorted(per.items(), key=lambda kv: (-kv[1], kv[0])))
              + f" (details: rejects.parquet of stage {stage})", file=sys.stderr)
    for stage, m in res.extra.items():      # what the back half decided and why (also in <stage dir>/metrics.json)
        if not isinstance(m, dict) or "attestation" not in m:
            continue
        print(f"[{stage}] attestation={m['attestation']} rows per split: {m.get('rows_per_split')}", file=sys.stderr)
        for key, label in (("false", "invariant false"), ("unverified", "not evidenced")):
            if m.get(key):
                print(f"[{stage}] {label}: {', '.join(m[key])} (details: attestation_evidence.json)", file=sys.stderr)
        for note in list(m.get("split_notes") or []) + list(m.get("dedup_warnings") or []):
            print(f"[{stage}] note: {note}", file=sys.stderr)
    return {"OK": EXIT_OK, "FAIL": EXIT_ERROR, "UNVERIFIED": 2}.get(res.status, EXIT_HARD_FAIL)


def _cmd_validate(a) -> int:
    from .config import RecipeError, load_recipe
    try:
        r = load_recipe(a.recipe)
    except RecipeError as e:
        print(f"invalid: {e}", file=sys.stderr)
        return EXIT_ERROR
    from indic_transcribe_contracts.tokenizer_lock import verify_tokenizer_dir
    tk = r.models.tokenizer
    problems = verify_tokenizer_dir(tk.path, tk.model) if Path(tk.path).is_dir() else [f"tokenizer path {tk.path!r} is not a directory"]
    if problems:   # the same lock check every run performs, surfaced before any work is spent
        print("invalid: tokenizer lock check failed: " + "; ".join(problems), file=sys.stderr)
        return EXIT_ERROR
    print(f"ok recipe_hash={r.recipe_hash()} tokenizer_lock=verified({tk.model})")
    return EXIT_OK


def _cmd_fixture(a) -> int:
    from .testing.synth import write_corpus
    info = write_corpus(Path(a.out), n=a.n, seed=a.seed, model=a.model)
    print(f"wrote {info['n']} clips to {a.out}; recipe: {info['recipe']}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="itdb", description="Indic Transcribe data builder (front half).")
    p.add_argument("--version", action="version", version=f"itdb {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a recipe end to end: ingest, audio, [long-form], text, QA, [flex], finalize, [back half: dedup/split/mix/pack/attest]")
    r.add_argument("recipe")
    r.add_argument("--run-dir")
    r.add_argument("--from", dest="from_stage", help="first stage id to (re)compute; earlier stages must be up to date")
    r.add_argument("--to", dest="to_stage", help="last stage id to run")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--keep-work", action="store_true", help="keep chunk checkpoints after a stage commits")
    r.add_argument("--verify-sources", action="store_true", help="always re-hash source audio (ignore the ingest cache)")
    r.set_defaults(fn=_cmd_run)
    v = sub.add_parser("validate-recipe", help="strictly validate a recipe without running it")
    v.add_argument("recipe")
    v.set_defaults(fn=_cmd_validate)
    f = sub.add_parser("make-fixture", help="write a tiny synthetic corpus (+ recipe) for smoke tests")
    f.add_argument("out")
    f.add_argument("--n", type=int, default=12)
    f.add_argument("--seed", type=int, default=7)
    f.add_argument("--model", choices=["core", "flex", "realtime"], default="realtime")
    f.set_defaults(fn=_cmd_fixture)
    for ep in entry_points(group="itdb.commands"):
        ep.load()(sub)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
