"""Export parity for the Realtime model: clean-process reload, then decode parity for RNNT and CTC, offline and
cache-aware streaming, at the requested lookaheads.

The fingerprint comparison (config, tokenizer and prompt hashes, per-tensor sha256) is the shared one in
``export/parity.py``; this module supplies the decoder. Fixture ids in the decode result are
``<fixture id>|<decoder>|<offline|streaming>|k<lookahead>``. Token ids are language-local (0..255).
The clean process is ``python -m indic_transcribe_finetune.realtime.parity decode ...`` in an empty directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..export import parity as P
from . import registry as R
from .config import eval_decoders, eval_lookaheads

MODES = ("offline", "streaming")
DEFAULT_LOOKAHEADS = (R.LOOKAHEADS[0], R.LOOKAHEADS[-1])       # largest and smallest
MODULE = "indic_transcribe_finetune.realtime.parity"


def decode_fixtures(model, fixtures: list[dict], lookaheads, decoders=R.DECODERS, modes=MODES, batch_size: int = 8) -> dict:
    from . import decode as D
    rows = [{"id": str(f["id"]), "audio_filepath": f["audio_filepath"], "lang": f.get("target_lang") or f.get("lang")}
            for f in fixtures]
    out = {}
    for mode in modes:
        fn = D.streaming_decode if mode == "streaming" else D.offline_decode
        for d in decoders:
            for k in lookaheads:
                for r, h in zip(rows, fn(model, rows, d, int(k), batch_size=batch_size)):
                    out[f"{r['id']}|{d}|{mode}|k{int(k)}"] = {"token_ids": h["token_ids"], "text": h["text"], "logits": None}
    return out


def clean_decode(path: str, fixtures: str, precision: str = "fp32", weights: str | None = None,
                 adapter_spec: dict | None = None, adapter_dir: str | None = None, lookaheads=DEFAULT_LOOKAHEADS,
                 timeout: int = 7200) -> dict:
    args = ["decode", "--path", str(Path(path).resolve()), "--fixtures", str(Path(fixtures).resolve()),
            "--lookaheads", ",".join(str(int(k)) for k in lookaheads)]
    if weights:
        args += ["--weights", str(Path(weights).resolve())]
    if adapter_spec:
        args += ["--adapter-spec", json.dumps(adapter_spec)]
    if adapter_dir:
        args += ["--adapter-dir", str(Path(adapter_dir).resolve())]
    r = P._run_clean(args, timeout, module=MODULE)
    if r.returncode != 0:
        raise RuntimeError(f"clean-process decode failed: {r.stderr.strip()[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def adapter_package_inventory(weights, adapter_spec: dict | None) -> dict:
    """What an adapter package of this checkpoint must contain: the adapter tensors and, for a language-gated run, the
    target languages' rows of the three full-vocabulary layers (never the whole checkpoint)."""
    from ..export.nemo_export import load_checkpoint_state
    from .rows import extract_target_rows
    state = load_checkpoint_state(weights)
    want = {k: v for k, v in state.items() if ".adapter_layer." in k}
    if (adapter_spec or {}).get("gate_languages"):
        want.update(extract_target_rows(state, adapter_spec["gate_languages"]))
    return P.state_inventory(want)


def parity_report(source, exported, kind: str, fixtures=None, precision: str = "fp32", source_weights=None,
                  adapter_spec: dict | None = None, lookaheads=None, decoder=None, base_null: bool = True) -> dict:
    """Gate record for a Realtime export. ``decoder`` replaces :func:`clean_decode` in tests."""
    if precision != "fp32":
        raise ValueError("realtime parity runs in fp32 only (cache-aware streaming supports float32 only)")
    ks = eval_lookaheads(lookaheads or DEFAULT_LOOKAHEADS)
    dec = decoder or (lambda *a, **kw: clean_decode(*a, lookaheads=ks, **kw))
    expected = None
    if kind == "adapter" and source_weights is not None:
        expected = adapter_package_inventory(source_weights, adapter_spec)
    from .regimes import FULL_VOCAB_LAYERS
    # the second state-dict name of each full-vocabulary tensor: its target rows are in the package under the first name
    aliases = tuple(f"{attr}.{n}" for attr, names in FULL_VOCAB_LAYERS for n in names) \
        if (adapter_spec or {}).get("gate_languages") else ()
    rep = P.parity_report(source, exported, kind, "realtime", fixtures, precision, source_weights=source_weights,
                          source_tensors=expected, adapter_spec=adapter_spec, clean_decode=dec, base_null=base_null,
                          base_check_skip=aliases)
    rep["decode"] = {**(rep.get("decode") or {}), "decoders": list(R.DECODERS), "modes": list(MODES), "lookaheads": ks,
                     "token_ids": "language-local"}
    return rep


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--path", required=True)
    d.add_argument("--fixtures", required=True)
    d.add_argument("--lookaheads", default=",".join(str(k) for k in DEFAULT_LOOKAHEADS))
    d.add_argument("--weights", default=None)
    d.add_argument("--adapter-spec", default=None)
    d.add_argument("--adapter-dir", default=None)
    d.add_argument("--decoders", default=",".join(R.DECODERS))
    d.add_argument("--modes", default=",".join(MODES))
    d.add_argument("--out", default=None, help="also write the JSON here")
    a = ap.parse_args(argv)
    from . import decode as D
    fx = [json.loads(x) for x in Path(a.fixtures).read_text(encoding="utf-8").splitlines() if x.strip()]
    model = D.load_model(a.path, weights=a.weights, adapter_spec=json.loads(a.adapter_spec) if a.adapter_spec else None,
                         adapter_dir=a.adapter_dir)
    res = decode_fixtures(model, fx, eval_lookaheads([int(x) for x in a.lookaheads.split(",")]),
                          eval_decoders(a.decoders.split(",")), tuple(a.modes.split(",")))
    blob = json.dumps(res, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(blob, encoding="utf-8")
    print(blob)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
