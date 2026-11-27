"""Mandatory GPU smokes (DECISIONS: "Mandatory GPU smoke fine-tunes"). Run on a NeMo 3.1.0 + CUDA host:

    ITF_SMOKE_FAMILY=core|flex ITF_SMOKE_MODEL=/path/indic_transcribe_<family>.nemo \
    ITF_SMOKE_TRAIN=train.jsonl ITF_SMOKE_VAL=dev.jsonl ITF_SMOKE_OUT=<out_dir> pytest -m gpu tests/gpu

Flex train/val manifests must contain native, itn and romanized rows. The gate attestation is overridden
(``override_unverified``): this is a smoke test of the training/export path, not a data-gate test. Skipped
(not silently passed) when the env vars are absent.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.nemo, pytest.mark.gpu]
H = Path(__file__).parent / "helpers"
ENV = {k: os.environ.get(k) for k in ("ITF_SMOKE_FAMILY", "ITF_SMOKE_MODEL", "ITF_SMOKE_TRAIN", "ITF_SMOKE_VAL", "ITF_SMOKE_OUT")}
need = pytest.mark.skipif(not all(ENV.values()), reason="set ITF_SMOKE_FAMILY/MODEL/TRAIN/VAL/OUT to run the GPU smoke")


def _run(args, **kw):
    e = {**os.environ, "ITF_SMOKE_DATA": ENV["ITF_SMOKE_OUT"]}
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=e, **kw)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
    return r.stdout


def _train(name, steps, extra=()):
    fam = ENV["ITF_SMOKE_FAMILY"]
    sets = [f"run.name={name}", f"run.output_dir={ENV['ITF_SMOKE_OUT']}/runs", f"data.manifest_filepath={ENV['ITF_SMOKE_TRAIN']}",
            f"data.validation_manifest={ENV['ITF_SMOKE_VAL']}", "data.gate.override_unverified=true", "data.gate.required=false",
            "base_model.allow_unpinned=true", "base_model.verify_tokenizer_lock=false", f"train.max_steps={steps}",
            "train.val_check_interval=8", "trainer.devices=1", "trainer.strategy=auto"]
    if fam == "flex":
        sets += ["data.mode_share.native=0.34", "data.mode_share.itn=0.33", "data.mode_share.romanized=0.33"]
    a = ["-m", "indic_transcribe_finetune.cli", "train", "--base", fam, "--regime", "adapter_linear", "--preset", "quickstart_24gb",
         "--model", ENV["ITF_SMOKE_MODEL"], *[x for s in sets + list(extra) for x in ("--set", s)]]
    return _run(a)


@need
def test_adapter_smoke_resume_export_reload_parity():
    out, fam, base = Path(ENV["ITF_SMOKE_OUT"]), ENV["ITF_SMOKE_FAMILY"], ENV["ITF_SMOKE_MODEL"]
    _train("smoke", 2)
    ck = sorted((out / "runs/smoke/checkpoints").glob("*-last.ckpt"))[-1]
    # only adapter parameters changed; weights finite
    st = _run([str(H / "checkstate.py"), fam, str(ck), str(out / "state.json")])
    assert json.loads((out / "state.json").read_text())["PASS_only_adapters_changed"], st
    # resume from the checkpoint and continue to step 4
    _train("smoke_resume", 4, [f"run.resume={ck}"])
    assert sorted((out / "runs/smoke_resume/checkpoints").glob("*-last.ckpt"))
    # export (.nemo) from the run, then decode pre-export (base + adapters + checkpoint) vs the exported .nemo in a clean process
    _run(["-m", "indic_transcribe_finetune.cli", "export", "--format", "nemo", "--model", base, "--run-dir", str(out / "runs/smoke"),
          "--family", fam, "--allow-missing-licenses", "--out", str(out / "export")])
    _run([str(H / "decode.py"), "ckpt", fam, str(ck), str(out / "pre.json"), str(out / "runs/smoke")])
    _run([str(H / "decode.py"), "nemo", fam, str(out / "export/model.nemo"), str(out / "post.json")])
    pre, post = json.loads((out / "pre.json").read_text()), json.loads((out / "post.json").read_text())
    assert pre == post, "pre/post-export decode differs"
    if fam == "flex":
        assert set(pre) == {"native", "itn", "romanized"}
        assert len({json.dumps([x["ids"] for x in pre[m]]) for m in pre}) == 3, "modes no longer differ"
