"""``itf`` command line. Subcommands needing NeMo import it lazily."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

from . import __version__
from indic_transcribe_contracts.hub import ModelFetchError

from .errors import ItfError

#: Single-model repositories set this to their model family (written by the generator); it becomes the default of every
#: `--base` / `--family` / `--model` option. In the repository it is None and those options are required.
DEFAULT_FAMILY = "realtime"
FAMILIES = ["core", "flex", "realtime"]


_MODEL_HELP = ("path to a .nemo, `core` / `flex`, or `hf:bodhan-ai/indic-transcribe-core|flex` (downloaded + sha256-verified); "
               "for the realtime model pass a local .nemo path (its Hub repository is not public yet)")


_EVAL_FAMILY_HELP = ("default: read from the .nemo. Refuses manifest languages / modes this model family does not have "
                     "(e.g. itn rows for core)")


def _model_opt(p, what, flag="--model", dest="model"):
    p.add_argument(flag, dest=dest, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None,
                   help=f"{what}: " + _MODEL_HELP + (f" (default: {DEFAULT_FAMILY})" if DEFAULT_FAMILY else ""))


def _resolve(spec):
    """A --model value to a local .nemo path: `core` / `flex` / `hf:...` are fetched from the Hub, a path passes through."""
    from indic_transcribe_contracts.hub import parse_model_spec, resolve_model
    try:
        return resolve_model(spec)
    except ModelFetchError as e:
        if spec is not None and parse_model_spec(str(spec)) == "realtime":
            raise ModelFetchError(
                f"{e}\nThe Realtime model repository on the Hub is not public at the time of this release, so the download "
                "only works for accounts that were given access. Pass a local file instead: "
                "--model /path/to/indic_transcribe_rt.nemo", getattr(e, "kind", "other")) from e
        raise


def _family_of(model_path, given=None):
    """Family for commands that take a model: the explicit one, the repository default, else read from the .nemo."""
    if given or DEFAULT_FAMILY:
        return given or DEFAULT_FAMILY
    from .realtime.identity import nemo_is_realtime
    return "realtime" if nemo_is_realtime(model_path) else None
    return None


def cmd_fetch_model(a):
    from indic_transcribe_contracts.hub import MODEL_PINS, fetch_model
    p = fetch_model(a.family, revision=a.revision, cache_dir=a.cache_dir)
    pin = MODEL_PINS[a.family]
    note = "sha256 verified against the pin" if (a.revision in (None, pin["revision"])) else "custom revision: not checked against the pin"
    print(p)
    print(f"# {a.family}: {pin['repo']} @ {a.revision or pin['revision']}; {note}", file=sys.stderr)


def _add_cfg_args(p):
    p.add_argument("--base", default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None, choices=FAMILIES)
    p.add_argument("--regime", required=True)
    p.add_argument("--preset", required=True)
    p.add_argument("--recipe", default="mid")
    p.add_argument("--cluster", default=None)
    p.add_argument("--config", action="append", default=[], help="user YAML (repeatable)")
    p.add_argument("--set", action="append", default=[], dest="sets", metavar="KEY=VAL")


def _load(a):
    from .config.resolve import load_config
    return load_config(a.base, a.regime, a.preset, a.recipe, a.cluster, a.config, a.sets)


def cmd_resolve(a):
    from .config.resolve import config_hash, redact, to_plain
    cfg = _load(a)
    print(OmegaConf.to_yaml(OmegaConf.create(redact(to_plain(cfg)))))
    print(f"# resolved_config_sha256: {config_hash(cfg)}")


def cmd_validate(a):
    from .config.validate import validate
    from .train.prepare import check_flex_mode_share, check_manifest_audio
    cfg = _load(a)
    res = validate(cfg)
    check_manifest_audio(cfg)         # manifests that exist: their relative audio paths must resolve
    check_flex_mode_share(cfg, res["flags"])
    print(json.dumps(res, indent=2))


def cmd_train(a):
    from .config.resolve import redact, to_plain
    from . import run_manifest as rm
    from .launch.render import render
    from .train.prepare import prepare_run
    if a.launch and not a.cluster:          # before anything is written: a run dir pins its resolved config
        from .errors import ConfigError
        raise ConfigError("--launch needs --cluster {local,torchrun,slurm}")
    cfg = _load(a)
    from .compat import env
    model = _resolve(a.model or cfg.base_model.get("local_path") or cfg.base_model.family)
    if not a.dry_run and not a.launch:      # fail early, before anything is written
        env.require_nemo(cfg.runtime.get("allow_untested", False))
        env.require_gpu("training")
    # the launcher starts cluster.nnodes x nproc_per_node ranks (Slurm: nodes x gpus_per_node): record that world size,
    # not this process's own 1, or every rank would be refused as a "world size changed 1 -> N" resume
    ws = rm.intended_world_size(cfg.cluster) if a.launch and cfg.get("cluster") else None
    ctx = prepare_run(cfg, model, world_size=ws, write=True)
    for w in ctx.warnings:
        print("warning:", w, file=sys.stderr)
    print(f"run dir: {ctx.run_dir}  flags: {ctx.flags or 'none'}  gate: {ctx.gate_state}")
    if a.dry_run:
        return
    cfg_path = ctx.run_dir / "resolved_config.yaml"
    if a.launch:                         # only --launch writes a launcher; --cluster alone just sets cluster options
        kind = cfg.cluster.kind
        script = render(cfg.cluster, cfg.run.name, str(cfg_path), ctx.model_info.path)
        out = ctx.run_dir / rm.LAUNCHERS[kind == "slurm"]
        out.write_text(script)
        print(f"launcher written: {out}  ({'sbatch' if kind == 'slurm' else 'bash'} {out})")
        return
    from .train.run import run_training
    run_training(ctx)


def cmd_gate(a):
    """Verify an attestation as far as the arguments allow, and say what was and was not checked: `itf train` always
    does the full check (model hashes and every consumed manifest)."""
    from .data.gate import check_gate
    from .errors import ConfigError
    from .models.loader import inspect_nemo
    files = {}
    for m in a.manifest:
        split, sep, path = m.partition("=")
        if not sep or split not in ("train", "dev", "test"):
            raise ConfigError(f"--manifest takes train=PATH, dev=PATH or test=PATH, got {m!r}")
        files[split] = path
    tok = prompt = None
    if a.model:
        fam = a.family
        if fam is None:                 # no --family: the attestation says which model it was issued for
            try:
                fam = json.loads(Path(a.attestation).read_text()).get("model_family")
            except (OSError, ValueError):
                fam = None
        info = inspect_nemo(_resolve(a.model), family=fam if fam in FAMILIES else "flex")
        tok, prompt = info.tokenizer_hash, info.prompt_schema_hash
    g = check_gate(OmegaConf.create({"attestation_path": a.attestation, "max_age_hours": a.max_age_hours,
                                     "required": False, "override_unverified": True, "manifest_files": files}),
                   family=a.family, tokenizer_hash=tok, prompt_schema_hash=prompt, bind_source=False)
    checked = ["schema", "status", "age", "contract version"] + (["model family"] if a.family else []) + \
        (["tokenizer hash", "prompt-schema hash"] if a.model else []) + [f"{s} manifest hash" for s in files]
    skipped = ([] if a.family else ["model family (--family)"]) + \
        ([] if a.model else ["tokenizer and prompt-schema hash (--model)"]) + \
        [f"{s} manifest hash (--manifest {s}=PATH)" for s in ("train", "dev") if s not in files]
    print(json.dumps({"state": g.state, "reasons": g.reasons, "checked": checked, "not_checked": skipped}, indent=2))
    return 0 if g.verified else 2


def cmd_doctor(a):
    from .adapters import contracts
    from .compat import capabilities as cap
    from .models.loader import inspect_nemo
    print(f"itf {__version__}; contracts source: {contracts.SOURCE}")
    v = cap.installed_nemo_version()
    print(f"nemo: {v}")
    if a.model:
        a.model = _resolve(a.model)
        fams = [a.family] if a.family else ([_family_of(a.model)] if _family_of(a.model) else ["core", "flex"])
        info = None
        for fam in fams:                      # no --family: report the family whose tokenizer lock the model matches
            info = inspect_nemo(a.model, family=fam)
            if not info.tokenizer_problems:
                break
        summary = info.summary()
        summary["family_checked"] = fam
        print(json.dumps(summary, indent=2))
    if v is None:
        print("NeMo not installed: runtime probes skipped")
        return 0
    from .compat import env
    broken = env.environment_problems()
    for b in broken:
        print(f"error: broken environment: {b}", file=sys.stderr)
    if broken:
        print("The virtual environment is inconsistent (usually an interrupted or back-tracked pip install). Delete it and "
              "re-run scripts/setup.sh; `python -m pip check` lists the conflicts.", file=sys.stderr)
        return 1
    from .compat import plugin
    fam = a.family or (_family_of(a.model) if a.model else DEFAULT_FAMILY)
    if fam == "realtime":
        from .compat import realtime as rt_compat
        r = rt_compat.apply(allow_untested=a.allow_untested)
        chk = rt_compat.rnnt_loss_check()
        print(json.dumps({"status": r.status, "capabilities": r.flags(), "rnnt_loss": chk}, indent=2))
        if not chk["ok"]:
            print(f"error: the RNNT training loss did not run: {chk['error']}\n{chk['fix']}", file=sys.stderr)
            return 0 if chk.get("skipped") else 1
        return 0
    r = plugin.apply(allow_untested=a.allow_untested)
    print(json.dumps({"status": r.status, "capabilities": r.flags()}, indent=2))
    return 0


def cmd_extend_tokenizer(a):
    print("tokenizer extension is not available in v1; planned for v1.1. "
          "See the manual procedure in the docs once published.", file=sys.stderr)
    return 3


def cmd_eval(a):
    from .compat import env
    from .eval.run import evaluate
    a.model = _resolve(a.model)
    env.require_nemo(a.allow_untested)
    if a.device == "cuda":
        env.require_gpu("`itf eval --device cuda`")
    elif a.device != "cpu" and not env.cuda_available():
        print("warning: no CUDA GPU visible; decoding on CPU will be very slow", file=sys.stderr)
    if _family_of(a.model, a.family) == "realtime":
        from .realtime.evaluate import evaluate as evaluate_realtime
        rep = evaluate_realtime(a.model, a.manifest, a.out, lookaheads=a.lookahead or None, decoders=a.decoder or None,
                                all_lookaheads=a.all_lookaheads, batch_size=a.batch_size, limit=a.limit,
                                ruler_status=a.ruler_status, allow_untested=a.allow_untested,
                                languages=a.language or None, long_stream_sec=a.long_stream_sec)
        for m, c in rep["conditions"].items():
            mm = c["macro"] or {}
            print(f"{m} (chunk {c['chunk_ms']} ms): languages={mm.get('n_cells', 0)} macro normalised WER={mm.get('norm_wer')} "
                  f"CER={mm.get('norm_cer')}")
        print(f"report: {a.out}/eval_report.md")
        for w in rep["warnings"]:
            print("warning:", w, file=sys.stderr)
        return
    if a.lookahead or a.decoder or a.all_lookaheads or a.language:
        from .errors import ConfigError
        raise ConfigError("--lookahead / --all-lookaheads / --decoder / --language apply to the realtime model only")
    rep = evaluate(a.model, a.manifest, a.out, batch_size=a.batch_size, limit=a.limit,
                   ruler_status=a.ruler_status, allow_untested=a.allow_untested, family=a.family,
                   device=None if a.device == "auto" else a.device)
    m = rep["aggregate"]["macro"]
    print(f"cells={m['n_cells']} macro normalised WER={m['norm_wer']} raw WER={m['raw_wer']}; report: {a.out}/eval_report.md")
    for w in rep["warnings"]:
        print("warning:", w, file=sys.stderr)


def _read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _run_manifest_gate(run_dir, st: dict) -> dict:
    """Validate the run manifest as it is on disk now (not the verdict cached in run_state.json when it was written)."""
    from . import run_manifest as rm
    from .adapters import contracts
    p = Path(run_dir) / rm.FILES["manifest"]
    if not p.exists() and st.get("contract_valid") is None:
        return {"state": "insufficient_evidence", "reasons": ["the run directory has no validated run_manifest.json "
                                                              "(the run was prepared but never started by `itf train`)"]}
    try:
        doc = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return {"state": "fail", "reasons": [f"run manifest unreadable: {p} ({e})"]}
    problems = list(contracts.validate_run_manifest(doc))
    if doc.get("resolved_config_sha256") != st.get("resolved_config_sha256"):
        problems.append("run manifest belongs to another resolved config than run_state.json")
    status = (doc.get("data") or {}).get("attestation_status")
    if status != "PASS":        # data.gate.override_unverified: a schema-valid manifest, but the data never passed the gate
        problems.append(f"the run trained on data the data gate did not verify (attestation_status {status!r}): "
                        "such a run can never certify as pass")
    unverified = sorted({str(f) for f in (st.get("flags") or []) + ((doc.get("data") or {}).get("flags") or [])
                         if str(f).endswith("_unverified") and not str(f).startswith("flex_modes")})
    if unverified:              # flex_modes_* are the flex_modes gate's; every other *_unverified stamp blocks a pass here
        problems.append(f"the run is stamped {unverified}: an unverified input can never certify as pass")
    return {"state": "fail" if problems else "pass", "reasons": problems}


def _eval_model_sha(results_path) -> str | None:
    """sha256 of the model an `itf eval` run decoded, from the eval_report.json next to its utterances.jsonl."""
    p = Path(results_path).parent / "eval_report.json"
    try:
        return (json.loads(p.read_text()).get("model") or {}).get("sha256") or None
    except (OSError, ValueError):
        return None


def _bind_export(a, st: dict, gates: dict) -> str:
    """Tie the certification to one export of one run (``--export``): the export's files are unchanged and not stamped
    UNVERIFIED, it was exported from ``--run-dir``, and the evaluation results are of its model and of its base.
    Returns the sha256 of the export's MODEL_PROVENANCE.json, which gate files about the export must name."""
    from .errors import ConfigError, ItfError
    from .export.provenance import verify_export
    from .guards.publish import _worse
    try:
        doc, sha, problems = verify_export(a.export)
    except ItfError as e:
        raise ConfigError(str(e)) from e
    run = doc.get("run") or {}
    if doc.get("status") == "UNVERIFIED":
        problems.append(f"the export is stamped UNVERIFIED (flags {run.get('flags')}, licence closure "
                        f"{(doc.get('licences') or {}).get('closure')!r})")
    for r in problems:
        gates["export_roundtrip"] = _worse(gates.get("export_roundtrip") or {"state": "pass", "reasons": []}, "fail",
                                           f"itf certify --export: {r}")
    if a.run_dir:
        rid = st.get("run_id")
        if not rid:
            why = "run_state.json has no run_id (prepared by an older itf), so no evidence can be tied to this run"
        elif run.get("run_id") != rid:
            why = f"the export was made from another run (run_id {run.get('run_id')!r}, --run-dir has {rid!r})"
        else:
            why = None
        if why:
            gates["run_manifest_valid"] = _worse(gates["run_manifest_valid"], "fail", why)
    models = set((doc.get("file_sha256") or {}).values())
    base_sha = (doc.get("base_model") or {}).get("nemo_sha256")
    for gate in ("forgetting", "safety", "flex_modes"):
        if gate not in gates or gates[gate]["state"] == "not_applicable":
            continue
        ft, base = _eval_model_sha(a.ft_results), _eval_model_sha(a.base_results)
        if ft is None or base is None:
            gates[gate] = _worse(gates[gate], "insufficient_evidence", "the evaluation results cannot be tied to a model "
                                 "(no eval_report.json with the model sha256 next to --base-results / --ft-results)")
        elif ft not in models:
            gates[gate] = _worse(gates[gate], "fail", f"--ft-results are of another model (sha256 {ft[:12]}), not a "
                                 "file of --export (evaluate the exported model.nemo)")
        elif base_sha and base != base_sha:
            gates[gate] = _worse(gates[gate], "fail", f"--base-results are of another model (sha256 {base[:12]}), "
                                 f"not the base model of --export ({base_sha[:12]})")
    return sha


def cmd_certify(a):
    from .guards.forgetting import ForgettingConfig, certify
    from .guards.publish import publish_state, write
    from .eval.metrics import score_row
    from .eval.safety import safety_metrics
    base, ft = _read_rows(a.base_results), _read_rows(a.ft_results)
    for r in base + ft:
        score_row(r)
    cfg = ForgettingConfig(target_langs=tuple(a.target_lang), new_language=a.new_language, seed=a.seed,
                           min_utterances_per_cell=a.min_utterances, min_minutes_per_cell=a.min_minutes)
    flex_unverified = False
    gates = {}
    st = {}
    if a.run_dir:
        from . import run_manifest as rm
        st = rm.read(a.run_dir)
        if st.get("base_model_family") and st["base_model_family"] != a.family:
            from .errors import ConfigError
            raise ConfigError(f"--family {a.family} but the run in {a.run_dir} fine-tuned the {st['base_model_family']} model")
        # flex_modes_unverified (native-only override) and flex_modes_declared_unverified (mode shares could not be measured)
        flex_unverified = any(str(f).startswith("flex_modes") and str(f).endswith("unverified") for f in (st.get("flags") or []))
        gates["run_manifest_valid"] = _run_manifest_gate(a.run_dir, st)
    from .adapters import contracts
    from .errors import ConfigError
    from .guards.publish import GateFileError, load_gate_file, merge_supplied
    bad = [l for l in a.retained_lang + a.target_lang if l not in contracts.languages(a.family)]
    if bad:
        raise ConfigError(f"not a language of the {a.family} model: {bad}; known: {' '.join(contracts.languages(a.family))}")
    gate_files = list(a.gate_file)
    res = None
    if a.family == "realtime":
        from .realtime.certify import certify as certify_realtime
        from .realtime.equality import bind_proof, is_equality_proof
        specialised = bool(a.run_dir) and "lookahead_specialised" in (st.get("flags") or [])
        proofs = [g for g in gate_files if is_equality_proof(g)]
        gate_files = [g for g in gate_files if g not in proofs]   # the rest go through the gate-file rules below
        proof = bind_proof(proofs, a.export)
        from .realtime.evaluate import LONG_STREAM_ROWS
        longs = [Path(x).parent / LONG_STREAM_ROWS for x in (a.base_results, a.ft_results)]
        base_long, ft_long = (_read_rows(str(p)) if p.is_file() else None for p in longs)
        res = certify_realtime(base, ft, cfg, lookahead_specialised=specialised, all_languages=a.all_languages,
                               retained_langs=tuple(a.retained_lang), equality_proof=proof,
                               regime=st.get("regime") if a.run_dir else None,
                               isolation=(st.get("realtime") or {}).get("isolation") if a.run_dir else None,
                               base_long=base_long, ft_long=ft_long)
    if res is None:
        expected = [(l, m) for l in a.retained_lang for m in contracts.model_modes(a.family)] or None
        res = certify(base, ft, safety_metrics(base), safety_metrics(ft), cfg, family=a.family,
                      flex_modes_unverified=flex_unverified, expected_cells=expected)
    gates.update(res["gates"])            # computed here; a gate file can only add the gates certify cannot compute
    export_sha = _bind_export(a, st, gates) if a.export else None
    from .guards.publish import bind_supplied
    try:
        for g in gate_files:
            merge_supplied(gates, bind_supplied(load_gate_file(g), export_sha, st.get("run_id")))
    except (GateFileError, OSError) as e:
        raise ConfigError(str(e)) from e
    doc = publish_state(gates, override=a.override, family=a.family)
    doc["warnings"] = res["warnings"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "forgetting.json").write_text(json.dumps(res, indent=2, sort_keys=True))
    write(doc, out / "publish_state.json")
    print(f"publish state: {doc['state']}  ({len(doc['reasons'])} reason(s)); written to {out}/publish_state.json")
    for r in doc["reasons"][:20]:
        print("  -", r)
    return 0 if doc["state"] == "pass" else 2


def cmd_average(a):
    from .checkpoints.average import average_run
    from .models.loader import inspect_nemo
    info = inspect_nemo(_resolve(a.model), family=a.family)
    scores = json.loads(Path(a.scores).read_text())
    meta = average_run(a.run_dir, scores, a.out, k=a.k, min_step_separation=a.min_step_separation,
                       tokenizer_hash=info.tokenizer_hash, prompt_schema_hash=info.prompt_schema_hash)
    print(json.dumps({"k": meta["k"], "sources": [s["name"] for s in meta["sources"]], "out": a.out}, indent=2))


def _foreign_weights(run_dir, weights) -> str | None:
    """Why ``weights`` are not this run's (None when they are): a checkpoint in <run>/checkpoints, or an `itf average`
    output whose .average.json names this run and the averaged file's sha256."""
    from . import run_manifest as rm
    from .models.loader import sha256_file
    w, ck = Path(weights).resolve(), (Path(run_dir) / rm.FILES["checkpoints"]).resolve()
    if ck in w.parents:
        return None
    meta = Path(str(weights) + ".average.json")
    if meta.is_file():
        m = json.loads(meta.read_text())
        rid = rm.read(run_dir).get("run_id")
        if rid and m.get("run_id") == rid and m.get("sha256") == sha256_file(w):
            return None
        return f"{weights} is an itf average output of another run, or was changed after averaging"
    return f"{weights} is neither a checkpoint in {ck} nor an `itf average` output of this run"


def _average_for_export(a, ctx) -> str:
    """``itf export --average-top-k K``: average the K checkpoints of the run with the lowest monitored score (the release
    practice, NeMo ``checkpoint_averaging`` semantics: plain mean of the weights) and export that instead of the last one."""
    import yaml

    from . import run_manifest as rm
    from .checkpoints.average import average_top_k
    from .errors import ConfigError
    from .models.loader import inspect_nemo
    if not a.run_dir or a.weights or a.no_provenance:
        raise ConfigError("--average-top-k averages the checkpoints of a run: pass --run-dir, and neither --weights nor --no-provenance")
    cf = Path(a.run_dir) / rm.FILES["config"]
    cfg = (yaml.safe_load(cf.read_text()) if cf.is_file() else None) or {}
    train = cfg.get("train") or {}
    monitor = train.get("monitor") or "val_wer_avg"
    if (train.get("monitor_mode") or "min") != "min":
        raise ConfigError(f"--average-top-k picks the LOWEST monitored score; this run monitored {monitor} in mode {train.get('monitor_mode')!r}")
    info = inspect_nemo(a.model, family=a.family)
    out, meta = average_top_k(a.run_dir, k=a.average_top_k, monitor=monitor, min_step_separation=getattr(a, "average_min_step_separation", 0),
                              tokenizer_hash=info.tokenizer_hash, prompt_schema_hash=info.prompt_schema_hash)
    ctx["run"] = {**(ctx.get("run") or {}),
                  "averaged_checkpoints": {"rule": f"plain mean of the {meta['k']} checkpoints with the lowest {monitor}",
                                           "k": meta["k"], "monitor": monitor, "average_sha256": meta["sha256"],
                                           "sources": meta["sources"]}}
    print(f"averaged {meta['k']} checkpoints by lowest {monitor}: {[s['name'] for s in meta['sources']]}", file=sys.stderr)
    return str(out)


def cmd_export(a):
    from .errors import ConfigError
    from .export.api import export_model, run_context
    from .export.provenance import PACKAGED_LICENSE_DIR
    a.model = _resolve(a.model)
    if a.no_provenance:
        if a.run_dir or not a.weights:
            raise ConfigError("--no-provenance is only for a bare --weights export (no --run-dir); the export is stamped UNVERIFIED")
        ctx = {"run": {"flags": ["no_provenance_unverified"]}}
    elif not a.run_dir:
        raise ConfigError("--run-dir is required (it pins revision, adapter spec, flags and publish state). "
                          "For a bare checkpoint use --weights together with --no-provenance (stamps the export UNVERIFIED).")
    else:
        ctx = run_context(a.run_dir, a.model, a.family)
    regime = (ctx.get("run") or {}).get("regime")
    if a.format == "adapter" and a.run_dir and regime != "adapter_linear":
        raise ConfigError(f"this run trained regime {regime!r}: an adapter-only package keeps the adapter tensors and would "
                          "silently drop every other trained weight. Export --format nemo or safetensors instead.")
    if a.format == "adapter" and not a.run_dir:
        print("warning: no run dir, so the regime is unknown: an adapter-only package reproduces the model only if nothing "
              "but the adapters was trained (`itf parity --kind adapter --source-weights ...` checks this)", file=sys.stderr)
    avg_k = getattr(a, "average_top_k", None)
    if avg_k is not None:
        weights = _average_for_export(a, ctx)
    else:
        weights = a.weights or ctx.get("weights")
    if not weights:
        raise ConfigError("pass --weights, or --run-dir with a finished checkpoint in <run>/checkpoints/")
    if a.run_dir and (a.weights or avg_k is not None):
        why = _foreign_weights(a.run_dir, a.weights or weights)
        if why:             # the run's provenance would otherwise be stamped on weights it never produced
            ctx["run"] = {**ctx["run"], "flags": sorted(set(ctx["run"].get("flags") or []) | {"weights_external_unverified"})}
            print(f"warning: {why}: the export is stamped weights_external_unverified (UNVERIFIED)", file=sys.stderr)
    prov = export_model(a.format, a.model, weights, a.out, family=a.family, revision=a.revision or ctx.get("revision"),
                        license_dir=a.license_dir or PACKAGED_LICENSE_DIR,
                        allow_missing_licenses=a.allow_missing_licenses,
                        run=ctx.get("run"), adapter_cfg=ctx.get("adapter_cfg"))
    print(f"exported {a.format} to {a.out}; provenance status: {prov['status']}")
    print(f"next: itf parity --kind {a.format} --source <base .nemo> --source-weights <the exported checkpoint> "
          f"--exported {a.out if a.format != 'nemo' else Path(a.out) / 'model.nemo'} --fixtures <fixtures.jsonl>  "
          "(tensor and decode check of this export)", file=sys.stderr)


def cmd_parity(a):
    from .export.parity import parity_report
    a.source = _resolve(a.source)
    spec = json.loads(Path(a.adapter_spec).read_text()) if a.adapter_spec else None
    rep = None
    if a.family == "realtime":
        from .realtime.parity import parity_report as parity_realtime
        rep = parity_realtime(a.source, a.exported, a.kind, a.fixtures, a.precision, source_weights=a.source_weights,
                              adapter_spec=spec, lookaheads=a.lookahead or None, base_null=not a.no_base_null)
    if rep is None:
        rep = parity_report(a.source, a.exported, a.kind, a.family, a.fixtures, a.precision,
                            source_weights=a.source_weights, adapter_spec=spec, base_null=not a.no_base_null)
    print(json.dumps(rep, indent=2))
    if a.gate_out:
        from .guards.publish import write_gate_file
        g = {"state": rep["state"], "reasons": [f"itf parity --kind {a.kind}: {r}" for r in rep["reasons"]]}
        from .export.provenance import export_subject
        write_gate_file(a.gate_out, {"export_roundtrip": g, "tokenizer_parity": g}, subject=export_subject(a.exported))
    return {"pass": 0, "insufficient_evidence": 2}.get(rep["state"], 1)


def cmd_rt_equality(a):
    from .compat import env
    from .realtime import decode as D
    from .realtime.equality import GATE, equality_report
    env.require_nemo(a.allow_untested)
    clips = _read_rows(a.manifest)[: a.clips]
    spec = json.loads(Path(a.adapter_spec).read_text()) if a.adapter_spec else None
    base = D.load_model(_resolve(a.model), allow_untested=a.allow_untested)
    ft = D.load_model(a.ft_model or _resolve(a.model), weights=a.ft_weights, adapter_spec=spec, adapter_dir=a.ft_adapter_dir,
                      allow_untested=a.allow_untested)
    rep = equality_report(base, ft, clips, a.target_lang, lookaheads=a.lookahead or (47, 0))
    from .export.provenance import export_subject
    # the export the proof is about, which `itf certify --export` checks (None for a run checkpoint: not certifiable)
    rep["subject"] = export_subject(a.ft_model or a.ft_adapter_dir) if (a.ft_model or a.ft_adapter_dir) else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2, sort_keys=True))
    print(f"{GATE}: {rep[GATE]['state']}; written to {a.out}")
    for x in rep[GATE]["reasons"] + rep["warnings"]:
        print("  -", x)
    return 0 if rep[GATE]["state"] == "pass" else 2


def cmd_rt_transcribe(a):
    from .compat import env
    from .realtime import decode as D
    env.require_nemo(a.allow_untested)
    model = D.load_model(_resolve(a.model), adapter_dir=a.adapter_dir, allow_untested=a.allow_untested)
    texts = D.transcribe_files(model, a.audio, a.lang, decoder=a.decoder, lookahead=a.lookahead, streaming=not a.offline,
                               batch_size=a.batch_size)
    for path, text in zip(a.audio, texts):
        print(f"{path}\t{text}")
    return 0


def cmd_scan(a):
    from .release.scan import scan_tree
    rep = scan_tree(a.path, a.require_license_files)
    for r in rep["reasons"]:
        print(r, file=sys.stderr)
    print(f"scan {rep['state']}: {rep['files_scanned']} files, {len(rep['findings'])} finding(s)")
    if a.gate_out:
        from .guards.publish import write_gate_file
        from .release.scan import licence_gate
        gates = {"secret_path_scan": {"state": "fail" if rep["findings"] else "pass", "reasons": rep["reasons"][:50]}}
        lic = licence_gate(a.path)
        if lic is not None:                 # an export directory: its MODEL_PROVENANCE.json records the licence closure
            gates["licence_closure"] = lic
        from .export.provenance import export_subject
        write_gate_file(a.gate_out, gates, subject=export_subject(a.path) if Path(a.path).is_dir() else None)
    return 0 if rep["state"] == "pass" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="itf")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("resolve", cmd_resolve), ("validate", cmd_validate)):
        p = sub.add_parser(name)
        _add_cfg_args(p)
        p.set_defaults(fn=fn)
    p = sub.add_parser("train", help="preflight, then train (or write a launcher with --launch)")
    _add_cfg_args(p)
    p.add_argument("--model", default=None, help=_MODEL_HELP + " (default: the --base model, fetched)")
    p.add_argument("--dry-run", action="store_true", help="preflight and write run files only")
    p.add_argument("--launch", action="store_true", help="write torchrun/sbatch launcher instead of training")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("fetch-model", help="download the released .nemo from the Hugging Face Hub (gated; sha256-verified) and print its path")
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--revision", default=None, help="Hub revision (default: the pinned commit)")
    p.add_argument("--cache-dir", default=None, help="Hugging Face cache directory (default: the standard HF cache)")
    p.set_defaults(fn=cmd_fetch_model)
    p = sub.add_parser("data-gate", help="verify a data-gate attestation")
    p.add_argument("attestation")
    p.add_argument("--max-age-hours", type=float, default=168)
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, help="the attestation must be for this model family")
    p.add_argument("--model", default=None, help="also compare the attested tokenizer / prompt-schema hashes with this model: " + _MODEL_HELP)
    p.add_argument("--manifest", action="append", default=[], metavar="SPLIT=PATH",
                   help="also re-hash this manifest against the attested split hash (train=..., dev=...); repeatable")
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("doctor")
    p.add_argument("--model", default=None, help=_MODEL_HELP)
    p.add_argument("--family", choices=FAMILIES, default=None,
                   help="inspect against this contract family (default: whichever tokenizer lock the model matches)")
    p.add_argument("--allow-untested", action="store_true")
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("extend-tokenizer")
    p.set_defaults(fn=cmd_extend_tokenizer)
    p = sub.add_parser("eval", help="transcribe a manifest with a .nemo; WER/CER/safety/RTFx report")
    _model_opt(p, "model to evaluate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="auto: the GPU when one is visible, else the CPU (slow)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ruler-status", default="unspecified", help="e.g. 'TEST split, nothing selected on it'")
    p.add_argument("--allow-untested", action="store_true")
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, help=_EVAL_FAMILY_HELP)
    p.add_argument("--lookahead", type=int, action="append", default=[], metavar="K",
                   help="realtime: right context in 80 ms frames, one of 47 23 15 7 3 1 0 (repeatable; default 47, 7 and 0)")
    p.add_argument("--all-lookaheads", action="store_true", help="realtime: evaluate all 7 lookaheads")
    p.add_argument("--decoder", action="append", default=[], choices=["rnnt", "ctc"],
                   help="realtime: default both (they come from the same streaming pass)")
    p.add_argument("--language", action="append", default=[], help="realtime: keep only this language's rows (repeatable)")
    p.add_argument("--long-stream-sec", type=float, default=60.0,
                   help="realtime: also decode the utterances concatenated into streams of at least this many seconds, at "
                        "the largest and smallest evaluated lookahead (0 = skip)")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("certify", help="forgetting certification + publish-state JSON (exit 0 only on pass)")
    p.add_argument("--base-results", required=True, help="utterances.jsonl from `itf eval` of the base model")
    p.add_argument("--ft-results", required=True, help="utterances.jsonl from `itf eval` of the fine-tuned model")
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--target-lang", action="append", default=[])
    p.add_argument("--new-language", action="store_true")
    p.add_argument("--retained-lang", action="append", default=[],
                   help="language that must be covered (every mode of the model); a missing cell is insufficient_evidence. "
                        "Repeatable. Without it, at least one language other than --target-lang must be in the results")
    p.add_argument("--all-languages", action="store_true",
                   help="realtime: require evaluation rows for all 27 languages (default: the target languages, with the "
                        "others covered by an `itf rt-equality` proof passed with --gate-file)")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--export", default=None,
                   help="the export directory being certified (from `itf export --format nemo`): gate files and "
                        "--ft-results must be about it, and it must come from --run-dir")
    p.add_argument("--gate-file", action="append", default=[],
                   help="JSON {gate: {state, reasons}} for the gates certify does not compute (licence_closure, "
                        "secret_path_scan, benchmark_usage_declared, exact_overlap_zero, tokenizer_parity, export_roundtrip); "
                        "written by `itf scan --gate-out` / `itf parity --gate-out`. Repeatable")
    p.add_argument("--override", default=None, help="stamp UNVERIFIED with this reason instead of failing")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--min-utterances", type=int, default=500)
    p.add_argument("--min-minutes", type=float, default=60.0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_certify)
    p = sub.add_parser("average", help="guarded FP32 top-k checkpoint averaging")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--scores", required=True, help="JSON {checkpoint filename: selection score (lower better)}")
    _model_opt(p, "base .nemo (tokenizer/prompt identity)")
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--min-step-separation", type=int, default=200)
    p.set_defaults(fn=cmd_average)
    p = sub.add_parser("export", help="export .nemo | safetensors package | adapter-only package")
    p.add_argument("--format", choices=["nemo", "safetensors", "adapter"], required=True)
    _model_opt(p, "base .nemo")
    p.add_argument("--weights", default=None, help="Lightning .ckpt or averaged state file (default with --run-dir: the run's last checkpoint)")
    p.add_argument("--run-dir", default=None, help="REQUIRED (unless --weights --no-provenance): training run dir; pins revision, adapter spec, flags, publish state; refuses a mismatched base")
    p.add_argument("--no-provenance", action="store_true", help="export a bare --weights file without a run dir; stamps the export UNVERIFIED")
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--revision", default=None)
    p.add_argument("--license-dir", default=None, help="default: the licence texts packaged with itf (licenses/)")
    p.add_argument("--allow-missing-licenses", action="store_true")
    p.add_argument("--average-top-k", type=int, nargs="?", const=5, default=None, metavar="K",
                   help="opt-in: export the plain mean of the K (default 5) checkpoints of --run-dir with the lowest monitored "
                        "val_wer, instead of the last checkpoint (the release practice; its benefit is not measured here). Off by default")
    p.add_argument("--average-min-step-separation", type=int, default=0,
                   help="with --average-top-k: minimum steps between averaged checkpoints (default 0: none, as in NeMo's script)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("parity", help="clean-process reload parity of an export")
    _model_opt(p, "BASE .nemo (architecture/tokenizer authority)", "--source", "source")
    p.add_argument("--source-weights", default=None,
                   help="trained PRE-EXPORT state (Lightning .ckpt / averaged state) that was exported; required for pass")
    p.add_argument("--adapter-spec", default=None,
                   help="JSON {dim,norm,dropout,locations} when --source-weights has adapters (default: read from the "
                        "resolved_config.yaml of the run dir the checkpoint is in)")
    p.add_argument("--exported", required=True)
    p.add_argument("--kind", choices=["nemo", "safetensors", "adapter"], required=True)
    p.add_argument("--family", choices=FAMILIES, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--fixtures", default=None, help="JSONL of >=20 parity fixtures: decode parity for every --kind (needs NeMo; uses a GPU when present)")
    p.add_argument("--no-base-null", action="store_true",
                   help="skip the extra decode of the untouched base (it reports how many fixtures the fine-tune changes at all)")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--lookahead", type=int, action="append", default=[], metavar="K",
                   help="realtime: lookaheads to decode at (repeatable; default the largest and the smallest, 47 and 0)")
    p.add_argument("--gate-out", default=None, help="write the result as a gate file for `itf certify --gate-file` "
                   "(export_roundtrip and tokenizer_parity)")
    p.set_defaults(fn=cmd_parity)
    p = sub.add_parser("rt-equality", help="realtime: prove the fine-tuned model is bit-identical to the base on every "
                                           "non-target language (gate JSON for `itf certify --gate-file`)")
    _model_opt(p, "BASE .nemo")
    p.add_argument("--ft-model", default=None, help="fine-tuned .nemo (an `itf export --format nemo` result)")
    p.add_argument("--ft-weights", default=None, help="or: a run checkpoint loaded on the base (with --adapter-spec if it has adapters)")
    p.add_argument("--ft-adapter-dir", default=None, help="or: an adapter-only export applied to the base")
    p.add_argument("--adapter-spec", default=None)
    p.add_argument("--manifest", required=True, help="JSONL with audio_filepath: any 16 kHz clips, they supply audio only")
    p.add_argument("--clips", type=int, default=4)
    p.add_argument("--target-lang", action="append", required=True)
    p.add_argument("--lookahead", type=int, action="append", default=[])
    p.add_argument("--allow-untested", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_rt_equality)
    p = sub.add_parser("rt-transcribe", help="realtime: transcribe 16 kHz audio files in one language (streaming decode)")
    _model_opt(p, ".nemo")
    p.add_argument("--lang", required=True, help="language code of ALL files (the model has no language identification)")
    p.add_argument("--lookahead", type=int, default=47, help="right context in 80 ms frames: 47 23 15 7 3 1 0")
    p.add_argument("--decoder", choices=["rnnt", "ctc"], default="rnnt")
    p.add_argument("--offline", action="store_true", help="full-utterance decode instead of cache-aware streaming")
    p.add_argument("--adapter-dir", default=None, help="an adapter-only export to apply on the model")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--allow-untested", action="store_true")
    p.add_argument("audio", nargs="+")
    p.set_defaults(fn=cmd_rt_transcribe)
    p = sub.add_parser("scan", help="secret / internal-path / licence-file scan (repo or export)")
    p.add_argument("path")
    p.add_argument("--require-license-files", action="store_true")
    p.add_argument("--gate-out", default=None, help="write the result as a gate file for `itf certify --gate-file` "
                   "(secret_path_scan; plus licence_closure when PATH is an export directory)")
    p.set_defaults(fn=cmd_scan)
    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except ItfError as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except ModelFetchError as e:
        print(f"error: model download ({e.kind}): {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
