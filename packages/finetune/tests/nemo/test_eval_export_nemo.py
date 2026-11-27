"""WP6 NeMo-dependent checks. Run on a host with NeMo 3.1.0:  pytest -m nemo tests/nemo
Env: ITF_CORE_NEMO / ITF_FLEX_NEMO (released .nemo), ITF_PARITY_FIXTURES (>= 20-row JSONL), ITF_EVAL_MANIFEST,
ITF_LICENSE_DIR. Everything here is UNVERIFIED until it has been run (see docs/finetune/evaluation.md, docs/finetune/export.md)."""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.nemo


def _need(*names):
    vals = [os.environ.get(n) for n in names]
    if not all(vals):
        pytest.skip(f"set {', '.join(names)}")
    return vals


def test_nemo_transcriber_runs_on_manifest(tmp_path):
    model, manifest = _need("ITF_CORE_NEMO", "ITF_EVAL_MANIFEST")
    from indic_transcribe_finetune.eval.run import evaluate
    rep = evaluate(model, manifest, str(tmp_path), batch_size=4, limit=8)
    assert rep["aggregate"]["macro"]["n_cells"] >= 1 and rep["rtfx"]["rtfx"]


def test_nemo_export_reload_decode_parity(tmp_path):
    model, fixtures, lic = _need("ITF_CORE_NEMO", "ITF_PARITY_FIXTURES", "ITF_LICENSE_DIR")
    from indic_transcribe_finetune.export import nemo_export
    from indic_transcribe_finetune.export.parity import parity_report
    # re-pack the base weights unchanged: reload must be byte/decode-identical
    wts = tmp_path / "pre_export.ckpt"
    wts.write_bytes(nemo_export.extract_member(model, "model_weights.ckpt"))      # the "trained" pre-export state
    out = nemo_export.repack_nemo(model, tmp_path / "e.nemo", wts.read_bytes())
    rep = parity_report(model, out, "nemo", "core", fixtures, "fp32", source_weights=wts)
    assert rep["state"] == "pass", rep["reasons"]


def _synthetic_adapter_run(model, tmp_path, family):
    """A stand-in for an adapter fine-tune, without a GPU: the base with freshly injected adapters whose (zero-initialised)
    output layers are set to seeded noise, saved the way Lightning saves a run (checkpoint + resolved_config.yaml).
    The noise is large enough to change decoding, so parity below is not comparing two copies of the base."""
    import torch
    import yaml
    from indic_transcribe_finetune.compat import plugin
    plugin.apply()
    from nemo.collections.asr.models import EncDecMultiTaskModel
    from omegaconf import OmegaConf
    from indic_transcribe_finetune.models import itf_adapters
    spec = {"dim": 128, "norm": "pre", "dropout": 0.05, "locations": ["encoder", "decoder"]}
    m = EncDecMultiTaskModel.restore_from(model, map_location="cpu")
    itf_adapters.add_adapters(m, OmegaConf.create(spec))
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if ".itf_adapters.adapter_layer.up.weight" in name:
                p.copy_(torch.randn(p.shape, generator=g) * float(os.environ.get("ITF_SYNTH_ADAPTER_STD", "0.05")))
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text(yaml.safe_dump({"adapter": {**spec, "enabled": True}, "base_model": {"family": family}}))
    ck = run / "checkpoints" / "synthetic-last.ckpt"
    torch.save({"state_dict": m.state_dict()}, ck)
    del m
    return ck, spec


@pytest.mark.parametrize("kind", ["safetensors", "adapter"])
def test_package_export_reload_decode_parity(tmp_path, kind):
    """Export a safetensors / adapter package of an adapter state, reload it onto the base in a clean process and
    require the same token ids and transcripts as the pre-export model. ITF_PARITY_CKPT (a `*-last.ckpt` inside its
    run dir, family ITF_PARITY_FAMILY, default core) uses a real fine-tune instead of the synthetic one."""
    model, fixtures = _need("ITF_CORE_NEMO", "ITF_PARITY_FIXTURES")
    family = os.environ.get("ITF_PARITY_FAMILY", "core")
    from indic_transcribe_finetune.export.api import export_model
    from indic_transcribe_finetune.export.parity import parity_report
    from indic_transcribe_finetune.export.provenance import PACKAGED_LICENSE_DIR
    ck = os.environ.get("ITF_PARITY_CKPT") or _synthetic_adapter_run(model, tmp_path, family)[0]
    out = tmp_path / kind
    export_model(kind, model, ck, out, family=family, license_dir=os.environ.get("ITF_LICENSE_DIR") or PACKAGED_LICENSE_DIR)
    rep = parity_report(model, out, kind, family, fixtures, "fp32", source_weights=ck)
    print(json.dumps(rep, indent=2))
    assert rep["state"] == "pass", rep["reasons"]
    assert rep["decode"]["identical_to_pre_export"] and rep["decode"]["differs_from_base"] > 0, rep["decode"]
