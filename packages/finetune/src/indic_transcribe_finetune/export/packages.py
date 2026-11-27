"""Export packages: safetensors (non-Transformers-native) and adapter-only. See docs/finetune/export.md.

safetensors package layout::

    config.json                  model_type=indic_transcribe_canary_aed, transformers_native=false, family, vocab;
                                 ``itf_adapters`` = {dim, norm, dropout, locations} when the weights carry adapters
    nemo_config.yaml             the architecture authority copied from the base .nemo (+ the same ``itf_adapters``
                                 section an exported .nemo carries, when the weights carry adapters)
    model[-0000k-of-0000n].safetensors + model.safetensors.index.json   (shards <= 5 GB)
    tokenizer_spl_tokens.model, tokenizer_multilingual.model            (verbatim from the .nemo)
    generation_config.json  training_args.yaml  metrics.json  README.md  hashes.json
    NOTICE  LICENSES/  MODEL_PROVENANCE.json

adapter package: ``adapter_model.safetensors``, ``adapter_config.json``, ``base_model.json`` (immutable base
revision + SHA-256 + tokenizer/prompt hashes), same notices. ``tokenizer_delta/`` and
``new_embedding_rows.safetensors`` are reserved for v1.1 (tokenizer extension is not shipped).
No ``trust_remote_code``; loading code lives in this repo (``itf`` / docs/finetune/export.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..adapters import contracts
from ..errors import ItfError, ModelValidationError
from ..models.loader import ModelInfo, inspect_nemo
from . import provenance as prov
from . import safetensors_io as sio
from .nemo_export import extract_member

MODEL_TYPE = "indic_transcribe_canary_aed"
ADAPTER_KEYS = ("adapter",)
ADAPTER_SPEC_KEYS = ("dim", "norm", "dropout", "locations")     # models/itf_adapters.py: what inject() needs
ADAPTER_SECTION = "itf_adapters"                                # same key as in an exported .nemo's model_config.yaml


def has_adapter_tensors(keys) -> bool:
    return any(".adapter_layer." in k for k in keys)


class ExportError(ItfError):
    pass


def _model_card(kind: str, info: ModelInfo, family: str, unverified: bool) -> str:
    warn = ("\n> **UNVERIFIED**: licence closure or publish gates incomplete. Do not present as certified.\n"
            if unverified else "")
    if family == "realtime":
        return f"""# Indic-Transcribe Realtime ({kind})
{warn}
Fine-tuned from the released Indic-Transcribe Realtime model (cache-aware FastConformer, hybrid RNNT + CTC,
27 per-language vocabularies of 256). Load with `itf` / NeMo plus the `indic_transcribe_rt_shim` overlay.

- base `.nemo` sha256: `{info.sha256}`
- tokenizer hash: `{info.tokenizer_hash}`; prompt schema hash: `{info.prompt_schema_hash}`
- licences: see `NOTICE` and `LICENSES/` (Indic Open Model License for weights; NVIDIA nemotron-3.5-asr-streaming-0.6b
  OpenMDW-1.1 notice and agreement). `MODEL_PROVENANCE.json` records the lineage and hashes.
"""
    return f"""# Indic-Transcribe {family} ({kind})
{warn}
Fine-tuned from the released Indic-Transcribe {family} model (NeMo Canary AED, vocabulary {info.vocab_size}).
Not Transformers-native: load with `itf` / NeMo (see docs/finetune/export.md in the fine-tuning repository).

- base `.nemo` sha256: `{info.sha256}`
- tokenizer hash: `{info.tokenizer_hash}`; prompt schema hash: `{info.prompt_schema_hash}`
- licences: see `LICENSES/` and `NOTICE` (Indic Open Model License for weights; NVIDIA CC-BY-4.0 attribution
  as a separate notice). `MODEL_PROVENANCE.json` records the lineage and hashes.
- metrics: `metrics.json` (raw and normalised WER/CER; see the evaluation docs for the ruler used).
"""


def _base_record(info: ModelInfo, family: str, revision: str | None) -> dict:
    return {"family": family, "revision": revision or "", "nemo_sha256": info.sha256,
            "tokenizer_hash": info.tokenizer_hash, "prompt_schema_hash": info.prompt_schema_hash,
            "vocab_size": info.vocab_size}


def export_safetensors(base_nemo: str | Path, out_dir: str | Path, state: dict, *, family: str,
                       revision: str | None = None, license_dir=None, allow_missing_licenses=False,
                       training_args: dict | None = None, metrics: dict | None = None, run: dict | None = None,
                       max_shard_bytes: int = 5 * 1024**3, info: ModelInfo | None = None,
                       adapter_cfg: dict | None = None) -> dict:
    """``state``: name -> RawTensor | torch tensor (the fine-tuned weights, e.g. nemo_state_dict(...)).
    ``adapter_cfg``: the adapter spec of an adapter-trained state; written to config.json and nemo_config.yaml so the
    package can be reloaded without the training run dir (``export.load.load_package``)."""
    out = Path(out_dir)
    info = info or inspect_nemo(base_nemo, family=family)
    if info.tokenizer_problems:
        raise ModelValidationError("base tokenizer does not match the contract lock: " + "; ".join(info.tokenizer_problems))
    out.mkdir(parents=True, exist_ok=True)
    closure = prov.copy_licenses(license_dir, out, allow_missing_licenses)
    index = sio.save_sharded(out, state, max_shard_bytes, metadata={"format": "pt", "family": family})
    spec = {k: adapter_cfg[k] for k in ADAPTER_SPEC_KEYS} if adapter_cfg else None
    nemo_cfg = {**info.model_config, **({ADAPTER_SECTION: spec} if spec else {})}
    (out / "nemo_config.yaml").write_text(yaml.safe_dump(nemo_cfg, sort_keys=True, allow_unicode=True))
    for role, fname in contracts.ROLE_FILES.items():
        # tokenizer files are stored under the archive's own names; copy by contract name
        data = _tokenizer_bytes(base_nemo, info, role)
        (out / fname).write_bytes(data)
    cfg = {"model_type": MODEL_TYPE, "transformers_native": False, "family": family, "vocab_size": info.vocab_size,
           "prompt_format": info.prompt_format, "tokenizer_hash": info.tokenizer_hash,
           "prompt_schema_hash": info.prompt_schema_hash, "base_nemo_sha256": info.sha256,
           "num_shards": len(set(index["weight_map"].values())), "total_size": index["metadata"]["total_size"]}
    if spec:
        cfg[ADAPTER_SECTION] = spec
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    (out / "generation_config.json").write_text(json.dumps(
        {"decoding": "greedy", "beam_size": 1, "max_new_tokens": 384, "source_lang_equals_target_lang": True}, indent=2))
    (out / "training_args.yaml").write_text(yaml.safe_dump(training_args or {}, sort_keys=True))
    (out / "metrics.json").write_text(json.dumps(metrics or {}, indent=2, sort_keys=True))
    (out / "README.md").write_text(_model_card("safetensors", info, family, closure["closure"] != "complete"),
                                   encoding="utf-8")
    hashes = prov.hash_tree(out)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True))
    return prov.write_provenance(out, kind="safetensors", base=_base_record(info, family, revision), run=run,
                                 closure=closure, hashes=hashes)


def _tokenizer_bytes(base_nemo, info: ModelInfo, role: str) -> bytes:
    import tarfile
    from ..models.loader import _norm, _safe_members
    cfg = info.model_config.get("tokenizer", {}).get("langs", {}).get(role, {})
    ref = next((str(cfg[k]) for k in ("model_path", "dir") if cfg.get(k)), None)
    if not ref:
        raise ExportError(f"tokenizer role {role} has no file reference in the .nemo config")
    bare = Path(ref.replace("nemo:", "")).name
    with tarfile.open(base_nemo, "r:*") as tf:
        members = [m for m in _safe_members(tf) if m.isfile()]
        # exact (hash-prefixed) name first: hash-stripped names collide between the two sub-tokenizers
        for m in members:
            if Path(m.name).name == bare:
                return tf.extractfile(m).read()
        for m in members:
            if _norm(m.name) == _norm(bare):
                return tf.extractfile(m).read()
    raise ExportError(f"tokenizer file {ref} not found in the .nemo")


def split_adapter_state(state: dict) -> tuple[dict, dict]:
    ad = {k: v for k, v in state.items() if any(a in k for a in ADAPTER_KEYS)}
    return ad, {k: v for k, v in state.items() if k not in ad}


def export_adapter(base_nemo: str | Path, out_dir: str | Path, state: dict, *, family: str,
                   revision: str | None = None, adapter_cfg: dict | None = None, license_dir=None,
                   allow_missing_licenses=False, run: dict | None = None, info: ModelInfo | None = None,
                   target_rows: dict | None = None) -> dict:
    """Adapter tensors only (names containing ``adapter``). Refuses an empty adapter set.

    ``target_rows`` (realtime, language-gated regime): the trained output rows of the gate languages, written to
    ``target_rows.safetensors`` so the package does not silently fall back to the base rows."""
    out = Path(out_dir)
    info = info or inspect_nemo(base_nemo, family=family)
    ad, _ = split_adapter_state(state)
    if family == "realtime":      # only the injected adapter tensors: the name test above is too loose to rely on
        ad = {k: v for k, v in ad.items() if ".adapter_layer." in k}
    if not ad:
        raise ExportError("no adapter parameters in the state dict (names containing 'adapter'): nothing to export; "
                          "was the run trained with regime adapter_linear?")
    out.mkdir(parents=True, exist_ok=True)
    closure = prov.copy_licenses(license_dir, out, allow_missing_licenses, family=family)
    sio.save_state(out / "adapter_model.safetensors", ad, metadata={"format": "pt", "family": family})
    acfg = {"adapter_type": "linear", **(adapter_cfg or {}), "n_tensors": len(ad), "tensor_names": sorted(ad)}
    if target_rows:
        sio.save_state(out / "target_rows.safetensors", target_rows, metadata={"format": "pt", "family": family})
        acfg["target_rows"] = {"languages": list((adapter_cfg or {}).get("gate_languages") or []),
                               "tensor_names": sorted(target_rows)}
    (out / "adapter_config.json").write_text(json.dumps(acfg, indent=2, sort_keys=True))
    (out / "base_model.json").write_text(json.dumps(_base_record(info, family, revision), indent=2, sort_keys=True))
    (out / "README.md").write_text(_model_card("adapter-only", info, family, closure["closure"] != "complete") +
                                   "\nApply on top of the base `.nemo` identified in `base_model.json`.\n", encoding="utf-8")
    hashes = prov.hash_tree(out)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True))
    return prov.write_provenance(out, kind="adapter", base=_base_record(info, family, revision), run=run,
                                 closure=closure, hashes=hashes)
