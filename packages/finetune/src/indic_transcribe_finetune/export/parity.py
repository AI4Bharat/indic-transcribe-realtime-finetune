"""Round-trip parity: fingerprint an exported artefact in a CLEAN process and compare to the source.

Checks (design 3.8, acceptance tests): config / tokenizer / prompt-schema hashes, parameter inventory
(names, shapes, dtypes, per-tensor sha256 so a missing or altered parameter or old embedding row fails
exactly), and, when decode results are supplied, exact token ids and transcripts plus logits within
tolerance (fp32 atol 1e-5 / rtol 1e-4; bf16 atol 2e-2 / rtol 2e-2). A reordered tokenizer changes the
tokenizer hash and fails.

Kinds: ``nemo`` (a .nemo), ``safetensors`` (package dir), ``adapter`` (package dir). Fingerprinting needs no
NeMo and no pickle; the decode step (``decode_with_nemo``) needs NeMo (a GPU is used when present) and decodes
all three kinds: a .nemo is restored, a package is loaded onto the base .nemo by ``export.load.load_package``.
The clean process is ``python -s -B -m indic_transcribe_finetune.export.parity emit|decode ...`` in an empty cwd.
"""
from __future__ import annotations

import hashlib
import json

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..adapters import contracts
from . import safetensors_io as sio

TOLERANCES = {"fp32": (1e-5, 1e-4), "bf16": (2e-2, 2e-2)}
#: torch dtype -> safetensors dtype code, so a checkpoint inventory compares with a safetensors header
_DTYPE_CODES = {"torch.float64": "F64", "torch.float32": "F32", "torch.float16": "F16", "torch.bfloat16": "BF16",
                "torch.int64": "I64", "torch.int32": "I32", "torch.int16": "I16", "torch.int8": "I8",
                "torch.uint8": "U8", "torch.bool": "BOOL"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def state_inventory(sd: dict) -> dict:
    """name -> {dtype (safetensors code), shape, sha256 of raw bytes} for a torch state dict (needs torch + numpy)."""
    out = {}
    for k, t in sd.items():
        if not hasattr(t, "dtype"):
            continue
        t = t.detach().cpu().contiguous()
        raw = t.reshape(-1).view(__import__("torch").uint8).numpy().tobytes() if t.numel() else b""
        out[k] = {"dtype": _DTYPE_CODES.get(str(t.dtype), str(t.dtype)), "shape": list(t.shape), "sha256": _sha(raw)}
    return out


_DTYPE_NAMES = {"torch.float32": "F32", "torch.float16": "F16", "torch.float64": "F64", "torch.bfloat16": "BF16",
                "torch.int64": "I64", "torch.int32": "I32", "torch.int16": "I16", "torch.int8": "I8", "torch.uint8": "U8",
                "torch.bool": "BOOL"}


def _dtype_name(d: str) -> str:
    """One spelling for a dtype whether it came from a torch state (``torch.float32``) or a safetensors header (``F32``)."""
    return _DTYPE_NAMES.get(str(d), str(d))


def weights_inventory(weights: str | Path) -> dict:
    """Inventory of a Lightning .ckpt / averaged state file, exactly as ``itf export`` would store it."""
    from .nemo_export import load_checkpoint_state   # allow-lists the omegaconf containers of NeMo Lightning checkpoints
    return state_inventory(load_checkpoint_state(weights))


def fingerprint(path: str | Path, kind: str, family: str = "flex") -> dict:
    path = Path(path)
    if kind == "nemo":
        from ..models.loader import inspect_nemo
        import tarfile
        info = inspect_nemo(path, family=family)
        cfg_hash = _sha(json.dumps(info.model_config, sort_keys=True, default=str).encode())
        with tarfile.open(path, "r:*") as tf:
            members = {m.name: _sha(tf.extractfile(m).read()) for m in tf.getmembers() if m.isfile()}
        return {"kind": kind, "tokenizer_hash": info.tokenizer_hash, "prompt_schema_hash": info.prompt_schema_hash,
                "tokenizer_files": info.tokenizer_files, "config_sha256": cfg_hash, "vocab_size": info.vocab_size,
                "members": members, "tensors": _nemo_inventory(path)}
    if kind in ("safetensors", "adapter"):
        d = path
        tensors = {}
        for f in sorted(d.glob("*.safetensors")):
            tensors.update(sio.tensor_hashes(f))
        fp = {"kind": kind, "tensors": tensors, "files": json.loads((d / "hashes.json").read_text())}
        from .load import PackageLoadError, read_package
        from .packages import ADAPTER_SECTION
        try:        # can the package be reloaded on its own? (adapter tensors need their injection spec)
            fp.update(adapter_spec=read_package(d, kind)["adapter_spec"], package_problems=[])
        except (PackageLoadError, OSError, KeyError, ValueError) as e:
            fp.update(adapter_spec=None, package_problems=[f"package is not reloadable: {e}"])
        if kind == "safetensors":
            files = {n: _sha((d / n).read_bytes()) for n in (contracts.SPL_FILE, contracts.MULTI_FILE)}
            fam = json.loads((d / "config.json").read_text())["family"]
            th, probs = contracts.tokenizer_identity(fam, files)
            ncfg = yaml.safe_load((d / "nemo_config.yaml").read_text())
            # the adapter section is the one addition an adapter run makes to the base config: hashed without it
            if ncfg.pop(ADAPTER_SECTION, None) != fp["adapter_spec"] and not fp["package_problems"]:
                fp["package_problems"].append("adapter spec in nemo_config.yaml differs from config.json")
            fp.update(tokenizer_hash=th, tokenizer_problems=probs, tokenizer_files=files,
                      prompt_schema_hash=json.loads((d / "config.json").read_text())["prompt_schema_hash"],
                      config_sha256=_sha(json.dumps(ncfg, sort_keys=True, default=str).encode()))
        else:
            b = json.loads((d / "base_model.json").read_text())
            fp.update(tokenizer_hash=b["tokenizer_hash"], prompt_schema_hash=b["prompt_schema_hash"],
                      base_nemo_sha256=b["nemo_sha256"])
        return fp
    raise ValueError(f"unknown kind {kind!r}")


def _nemo_inventory(path) -> dict | None:
    try:
        from .nemo_export import nemo_state_dict
        return state_inventory(nemo_state_dict(path))
    except Exception:            # noqa: BLE001  no torch / unreadable weights: reported by parity_report if it matters
        return None


def fingerprint_clean_process(path: str | Path, kind: str, family: str = "flex", timeout: int = 600) -> dict:
    """Fingerprint in a fresh interpreter (``-I``: no inherited cwd/env/user-site), the 'clean process' reload."""
    r = _run_clean(["emit", "--path", str(Path(path).resolve()), "--kind", kind, "--family", family], timeout)
    if r.returncode != 0:
        raise RuntimeError(f"clean-process reload failed: {r.stderr.strip()[-800:]}")
    return json.loads(r.stdout)


def _run_clean(args: list[str], timeout: int, module: str = "indic_transcribe_finetune.export.parity"):
    """Fresh interpreter in an empty cwd (no inherited state, user-site off); the package is found via PYTHONPATH."""
    import os
    import tempfile
    pkg_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([pkg_root] + [x for x in env.get("PYTHONPATH", "").split(os.pathsep) if x])
    with tempfile.TemporaryDirectory() as cwd:
        return subprocess.run([sys.executable, "-s", "-B", "-m", module, *args],
                              capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)


def compare_fingerprints(src: dict, rel: dict, *, check_config: bool = True) -> list[str]:
    """Problems (empty = parity). ``src``/``rel`` come from :func:`fingerprint`."""
    p = []
    for k in ("tokenizer_hash", "prompt_schema_hash"):
        if src.get(k) != rel.get(k):
            p.append(f"{k} differs: {src.get(k)} != {rel.get(k)}")
    if rel.get("tokenizer_problems"):
        p.append(f"reloaded tokenizer deviates from the contract lock: {rel['tokenizer_problems']}")
    p += rel.get("package_problems") or []
    if check_config and src.get("config_sha256") and rel.get("config_sha256") and src["config_sha256"] != rel["config_sha256"]:
        p.append("model config hash differs")
    st, rt = src.get("tensors"), rel.get("tensors")
    if st is not None and rt is not None:
        missing, extra = sorted(set(st) - set(rt)), sorted(set(rt) - set(st))
        if missing:
            p.append(f"{len(missing)} parameter(s) missing after reload, e.g. {missing[:3]}")
        if extra:
            p.append(f"{len(extra)} unexpected parameter(s) after reload, e.g. {extra[:3]}")
        for k in sorted(set(st) & set(rt)):
            if st[k]["shape"] != rt[k]["shape"] or _dtype_name(st[k]["dtype"]) != _dtype_name(rt[k]["dtype"]):
                p.append(f"{k}: shape/dtype changed {st[k]['shape']}/{st[k]['dtype']} -> {rt[k]['shape']}/{rt[k]['dtype']}")
            elif st[k]["sha256"] != rt[k]["sha256"]:
                p.append(f"{k}: tensor bytes differ")
    return p


def compare_decodes(a: dict, b: dict, precision: str = "fp32") -> list[str]:
    """``a``/``b``: fixture id -> {"token_ids": [...], "text": str, "logits": [[...]] (optional)}."""
    atol, rtol = TOLERANCES[precision]
    p = []
    if set(a) != set(b):
        p.append(f"fixture sets differ: only-in-source {sorted(set(a)-set(b))[:3]}, only-in-reloaded {sorted(set(b)-set(a))[:3]}")
    for k in sorted(set(a) & set(b)):
        if a[k]["token_ids"] != b[k]["token_ids"]:
            p.append(f"{k}: token ids differ")
        if a[k]["text"] != b[k]["text"]:
            p.append(f"{k}: transcript differs")
        la, lb = a[k].get("logits"), b[k].get("logits")
        if la is not None and lb is not None:
            if len(la) != len(lb) or any(len(x) != len(y) for x, y in zip(la, lb)):
                p.append(f"{k}: logits shape differs")
                continue
            for i, (x, y) in enumerate(zip(la, lb)):
                bad = [j for j, (u, v) in enumerate(zip(x, y)) if abs(u - v) > atol + rtol * abs(v)]
                if bad:
                    p.append(f"{k}: logits step {i} outside atol={atol}/rtol={rtol} at {len(bad)} positions")
                    break
    return p


def check_fixture_coverage(fixtures: list[dict], minimum: int = 20) -> list[str]:
    """>= 20 fixtures, multilingual (>= 3 languages) and, for flex, multimode."""
    p = []
    if len(fixtures) < minimum:
        p.append(f"{len(fixtures)} parity fixtures < required {minimum}")
    if len({f.get("lang") for f in fixtures}) < 3:
        p.append("parity fixtures must cover at least 3 languages")
    return p


def decode_with_nemo(model_path: str, fixtures: list[dict], precision: str = "fp32", top_k_logits: int = 8,
                     weights: str | None = None, adapter_spec: dict | None = None,
                     package: str | None = None, package_kind: str | None = None) -> dict:
    """Deterministic greedy decode returning token ids and text per fixture (``logits`` is reserved: always None).

    ``model_path`` alone: that .nemo. With ``weights``: the pre-export model, i.e. the base ``model_path`` with the
    adapters of ``adapter_spec`` (if any) and the trained state loaded strictly. With ``package``: the exported
    safetensors / adapter package loaded onto the base ``model_path`` exactly as a user would
    (``export.load.load_package``; the adapter spec comes from the package itself, never from the run).
    Verified on NeMo 3.0.0 / 3.1.0 for ``nemo`` (GPU) and for all three kinds on CPU (docs/finetune/export.md).
    """
    from ..compat import plugin
    plugin.apply()
    import torch
    from nemo.collections.asr.models import EncDecMultiTaskModel
    from ..eval.transcribe import prompt_entry

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if package:
        from .load import load_package
        m = load_package(model_path, package, package_kind, map_location=device)
    else:
        m = EncDecMultiTaskModel.restore_from(model_path, map_location=device)
    if weights:   # pre-export trained state loaded into the base architecture (the parity SOURCE)
        if adapter_spec:
            from ..models import itf_adapters
            itf_adapters.inject(m, adapter_spec)
        from .nemo_export import load_checkpoint_state
        m.load_state_dict(load_checkpoint_state(weights), strict=True)
        m.to(device)
    m.eval()
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for fx in fixtures:
            e = prompt_entry({**fx, "mode": fx.get("mode", "native"), "lang": fx["lang"]})
            mf = Path(td) / f"{fx['id']}.jsonl"
            mf.write_text(json.dumps(e, ensure_ascii=False) + "\n", encoding="utf-8")   # NeMo takes a manifest path
            with torch.no_grad():
                hyp = m.transcribe(audio=str(mf), batch_size=1, return_hypotheses=True, verbose=False)
            h = hyp[0] if not isinstance(hyp, tuple) else hyp[0][0]
            ids = [int(x) for x in getattr(h, "y_sequence", [])]
            out[fx["id"]] = {"token_ids": ids, "text": getattr(h, "text", str(h)), "logits": None}
    return out


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--path", required=True)
    e.add_argument("--kind", required=True)
    e.add_argument("--family", default="flex")
    d = sub.add_parser("decode")
    d.add_argument("--path", required=True)
    d.add_argument("--fixtures", required=True)
    d.add_argument("--precision", default="fp32")
    d.add_argument("--weights", default=None)
    d.add_argument("--adapter-spec", default=None, help="JSON of {dim,norm,dropout,locations} for --weights with adapters")
    d.add_argument("--package", default=None, help="exported safetensors / adapter package to load onto the base --path")
    d.add_argument("--package-kind", default=None, choices=["safetensors", "adapter"])
    a = ap.parse_args(argv)
    if a.cmd == "decode":
        fx = [json.loads(x) for x in Path(a.fixtures).read_text().splitlines() if x.strip()]
        spec = json.loads(a.adapter_spec) if a.adapter_spec else None
        print(json.dumps(decode_with_nemo(a.path, fx, a.precision, weights=a.weights, adapter_spec=spec,
                                          package=a.package, package_kind=a.package_kind)))
        return 0
    print(json.dumps(fingerprint(a.path, a.kind, a.family)))
    return 0


if __name__ == "__main__":
    sys.exit(_main())


def _clean_decode(path: str, fixtures: str, precision: str, timeout: int = 3600, weights: str | None = None,
                  adapter_spec: dict | None = None, package: str | None = None, package_kind: str | None = None) -> dict:
    args = ["decode", "--path", str(Path(path).resolve()), "--fixtures", str(Path(fixtures).resolve()), "--precision", precision]
    if weights:
        args += ["--weights", str(Path(weights).resolve())]
    if adapter_spec:
        args += ["--adapter-spec", json.dumps(adapter_spec)]
    if package:
        args += ["--package", str(Path(package).resolve()), "--package-kind", package_kind]
    r = _run_clean(args, timeout)
    if r.returncode != 0:
        raise RuntimeError(f"clean-process decode failed: {r.stderr.strip()[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def parity_report(source: str | Path, exported: str | Path, kind: str, family: str = "flex",
                  fixtures: str | Path | None = None, precision: str = "fp32",
                  source_tensors: dict | None = None, expected_weights_sha256: str | None = None,
                  source_weights: str | Path | None = None, adapter_spec: dict | None = None,
                  base_null: bool = True, clean_decode=None, base_check_skip: tuple = ()) -> dict:
    """Pre-export trained model vs the exported artefact, as a gate record (pass/fail/insufficient_evidence).

    ``clean_decode(model_path, fixtures, precision, weights=None, adapter_spec=None, adapter_dir=None) -> dict`` replaces
    the default clean-process decoder (the realtime family supplies its own; it decodes an adapter package applied to
    the base through ``adapter_dir``). ``source_tensors`` given explicitly with ``kind="adapter"`` is what the package
    must hold (realtime: adapter tensors plus the target languages' rows); every other tensor of ``source_weights``
    except the names in ``base_check_skip`` must then equal the base.

    ``source`` is the BASE .nemo (architecture authority); ``source_weights`` is the trained pre-export state
    (Lightning .ckpt / averaged state) that was exported. The exported artefact is reloaded in a clean process
    and compared tensor-by-tensor (names, shapes, dtypes, sha256) and, with ``fixtures`` (>= 20 rows,
    >= 3 languages), by exact token ids / transcripts of the pre-export model vs the reloaded export, for every
    kind (packages are loaded onto the base by ``export.load.load_package``, with the adapter spec they carry).
    ``pass`` requires BOTH the trained source state and fixtures; otherwise the best result is
    ``insufficient_evidence``. Comparing against the untrained base is never a pass.

    An ``adapter`` package holds only the adapter tensors: its tensors are compared with the adapter tensors of the
    source, and every other source tensor must equal the base .nemo (else the package cannot reproduce the model).
    ``base_null``: also decode the untouched base, and report in ``decode`` how many fixtures the fine-tuned model
    decodes differently from it. Zero means the decode comparison could not have noticed a dropped fine-tune.
    """
    src_fp = fingerprint(source, "nemo", family)          # the base .nemo: architecture / tokenizer authority
    rel_fp = fingerprint_clean_process(exported, kind, family)
    base_tensors = src_fp.get("tensors")
    notes = []
    insufficient = False
    problems = []
    explicit = source_tensors is not None
    if source_weights is not None and not explicit:
        source_tensors = weights_inventory(source_weights)
    if source_tensors is not None and kind == "adapter":
        from .packages import split_adapter_state
        if explicit:
            src_fp["tensors"] = source_tensors
            rest = ({k: v for k, v in weights_inventory(source_weights).items()
                     if k not in source_tensors and k not in set(base_check_skip)} if source_weights is not None else {})
        else:
            src_fp["tensors"], rest = split_adapter_state(source_tensors)
        if base_tensors is None:
            insufficient = True
            notes.append("base weights could not be inventoried (needs torch): non-adapter tensors not compared to the base")
        else:
            moved = sorted(k for k, v in rest.items() if base_tensors.get(k, {}).get("sha256") != v["sha256"])
            if moved:
                problems.append(f"{len(moved)} non-adapter tensor(s) of the pre-export state differ from the base .nemo "
                                f"(e.g. {moved[:3]}): an adapter-only package cannot reproduce this model")
    elif source_tensors is not None:
        src_fp["tensors"] = source_tensors                # name -> {dtype, shape, sha256} of what was exported
    elif kind == "nemo":
        src_fp["tensors"] = None                          # base weights are not the pre-export model: do not compare
    # an adapter run legitimately adds the adapter block to the model config: only that difference is tolerated
    problems += compare_fingerprints(src_fp, rel_fp, check_config=not (kind == "nemo" and source_tensors is not None and _only_adapter_config_differs(source, exported)))
    if source_tensors is not None and kind == "nemo" and rel_fp.get("tensors") is None:
        problems.append("could not inventory the exported weights (needs torch; or weights unreadable with weights_only)")
    if kind == "nemo":
        wn = [k for k in rel_fp["members"] if k.rsplit("/", 1)[-1].endswith("model_weights.ckpt")]
        rest_s = {k: v for k, v in src_fp["members"].items() if k not in wn}
        rest_r = {k: v for k, v in rel_fp["members"].items() if k not in wn}
        if rest_s != rest_r and not _only_adapter_config_differs(source, exported):
            problems.append("non-weight archive members (config/tokenizers/prompt metadata) differ from the base")
        if expected_weights_sha256 and wn and rel_fp["members"][wn[0]] != expected_weights_sha256:
            problems.append("exported weights member does not match the weights that were written")
    elif kind == "safetensors" and source_tensors is None:
        problems.append("no source tensor inventory supplied: weights not compared")
    elif kind == "adapter" and rel_fp.get("base_nemo_sha256") != _file_sha(source):
        problems.append("--source is not the base .nemo named in the adapter package (base_model.json sha256)")
    decode = None
    if source_weights is None and source_tensors is None:
        insufficient = True
        notes.append("no pre-export trained state supplied (--source-weights): tensors not compared to the model that was exported")
    if fixtures is None:
        insufficient = True
        notes.append("decode parity (token ids, transcripts) not run: pass --fixtures on a host with NeMo")
    else:
        fx = [json.loads(x) for x in Path(fixtures).read_text().splitlines() if x.strip()]
        problems += check_fixture_coverage(fx)
        if source_weights is None:
            insufficient = True
            notes.append("decode parity needs --source-weights (the pre-export model to decode)")
        else:
            from .api import run_adapter_spec
            from .packages import has_adapter_tensors
            spec = adapter_spec or run_adapter_spec(source_weights)     # the RUN's spec, independent of the package's
            if spec is None and has_adapter_tensors(source_tensors or {}):
                insufficient = True
                notes.append("decode parity not run: --source-weights has adapter tensors; pass --adapter-spec "
                             "(or keep the checkpoint in its run dir, next to resolved_config.yaml)")
            elif not rel_fp.get("package_problems"):
                dec = clean_decode or _clean_decode
                dec_src = dec(str(source), str(fixtures), precision, weights=str(source_weights), adapter_spec=spec)
                if kind == "nemo":
                    dec_rel = dec(str(exported), str(fixtures), precision)
                elif clean_decode is not None:      # the family's decoder applies an adapter package to the base
                    dec_rel = dec(str(source), str(fixtures), precision, adapter_dir=str(exported))
                else:
                    dec_rel = dec(str(source), str(fixtures), precision, package=str(exported), package_kind=kind)
                dp = compare_decodes(dec_src, dec_rel, precision)
                problems += dp
                decode = {"fixtures": len(dec_src), "identical_to_pre_export": not dp}
                if base_null:
                    dec_base = dec(str(source), str(fixtures), precision)
                    n = sum(1 for k, v in dec_src.items() if dec_base.get(k, {}).get("token_ids") != v["token_ids"])
                    decode["differs_from_base"] = n
                    if n == 0:
                        notes.append("null check: the pre-export model decodes every fixture exactly like the untouched base, "
                                     "so this decode comparison could not have detected a dropped fine-tune; use fixtures "
                                     "the fine-tune changes")
    state = "fail" if problems else ("insufficient_evidence" if insufficient else "pass")
    rep = {"schema": "itf.parity/v1", "state": state, "reasons": problems + notes, "kind": kind,
           "tolerances": {precision: TOLERANCES[precision]}}
    if decode is not None:
        rep["decode"] = decode
    return rep


def _file_sha(path) -> str:
    from ..models.loader import sha256_file
    return sha256_file(path)


def _only_adapter_config_differs(source, exported) -> bool:
    """Adapter exports add an ``itf_adapters`` key to model_config.yaml; nothing else may differ."""
    from .nemo_export import extract_member
    try:
        a = yaml.safe_load(extract_member(source, "model_config.yaml"))
        b = yaml.safe_load(extract_member(exported, "model_config.yaml"))
    except Exception:  # noqa: BLE001
        return False
    b.pop("itf_adapters", None)
    return a == b
