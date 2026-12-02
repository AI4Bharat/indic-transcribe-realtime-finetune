"""Opt-in checkpoint averaging at export (`itf export --average-top-k`): the release practice, a plain mean of the weights of
the K checkpoints with the lowest monitored val_wer. The default export (no flag) must not change."""
import argparse
import json

import pytest
import yaml

torch = pytest.importorskip("torch")

from indic_transcribe_finetune import cli
from indic_transcribe_finetune.checkpoints.average import AveragingError, average_top_k, checkpoint_scores
from indic_transcribe_finetune.export import api, nemo_export, parity, provenance as prov
from indic_transcribe_finetune.models.loader import sha256_file

SCORES = {10: 0.30, 20: 0.22, 30: 0.25, 40: 0.21, 50: 0.28, 60: 0.2349, 70: 0.40}      # step -> val_wer_avg


def _run(tmp_path, scores=SCORES, monitor="val_wer_avg", mode="min"):
    run = tmp_path / "run"
    ck = run / "checkpoints"
    ck.mkdir(parents=True)
    (run / "run_state.json").write_text(json.dumps({"base_model_family": "core", "run_name": "r", "run_id": "a" * 32, "flags": []}))
    (run / "resolved_config.yaml").write_text(yaml.safe_dump({"train": {"monitor": monitor, "monitor_mode": mode}}))
    g = torch.Generator().manual_seed(0)
    states = {}
    for step, sc in scores.items():
        st = {"enc.w": torch.randn(3, 4, generator=g), "dec.b": torch.randn(5, generator=g) * 1e3,
              "bn.num_batches_tracked": torch.tensor(step)}
        name = f"r--{monitor}={sc:.4f}-epoch={step // 10}-step={step}.ckpt"
        torch.save({"state_dict": st, "global_step": step}, ck / name)
        states[name] = st
    torch.save({"state_dict": {"enc.w": torch.zeros(3, 4)}, "global_step": 80}, ck / f"r--{monitor}=0.5000-epoch=8-step=80-last.ckpt")
    return run, states


def test_scores_come_from_the_names_and_last_is_skipped(tmp_path):
    run, states = _run(tmp_path, {**SCORES, 80: float("nan"), 90: float("inf")})
    sc = checkpoint_scores(run)
    assert len(sc) == 9 and not any(n.endswith("-last.ckpt") for n in sc)
    assert sorted(v for v in sc.values() if v != float("inf")) == sorted(SCORES.values())
    assert sum(v == float("inf") for v in sc.values()) == 2                 # nan and inf are never selected
    with pytest.raises(AveragingError, match="no checkpoint"):
        checkpoint_scores(run, monitor="val_macro_wer")


def test_average_is_the_plain_mean_of_the_five_lowest_and_exact(tmp_path):
    run, states = _run(tmp_path)
    out, meta = average_top_k(run, k=5, tokenizer_hash="T", prompt_schema_hash="P")
    best = sorted(states, key=lambda n: float(n.split("=")[1].split("-")[0]))[:5]
    assert [s["name"] for s in meta["sources"]] == best and meta["k"] == 5 and meta["monitor"] == "val_wer_avg"
    assert not any(f"step={s}" in n for s in (10, 70) for n in best)         # the two worst are out
    got = torch.load(out, weights_only=True)["state_dict"]
    for key in ("enc.w", "dec.b"):
        ref = states[best[0]][key].float()                                    # same order, same fp32 accumulation as NeMo's script
        for n in best[1:]:
            ref = ref + states[n][key].float()
        ref = ref / 5
        assert torch.equal(got[key], ref)                                     # bit-exact
        exact64 = sum(states[n][key].double() for n in best) / 5
        assert torch.allclose(got[key].double(), exact64, rtol=1e-6, atol=0)
    assert "bn.num_batches_tracked" not in got
    assert meta["sha256"] == sha256_file(out) and json.loads((out.parent / "top5.ckpt.average.json").read_text())["monitor"] == "val_wer_avg"


def test_fewer_than_two_usable_checkpoints_is_refused(tmp_path):
    run, _ = _run(tmp_path, {10: 0.3})
    with pytest.raises(AveragingError, match="at least 2"):
        average_top_k(run, k=5, tokenizer_hash="T", prompt_schema_hash="P")
    with pytest.raises(AveragingError, match="k >= 2"):
        average_top_k(run, k=1, tokenizer_hash="T", prompt_schema_hash="P")


@pytest.fixture
def licenses(tmp_path, monkeypatch):
    d = tmp_path / "lic"
    d.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (d / n).write_text(f"verbatim text of {n}")
    monkeypatch.setattr(prov, "APPROVED_LICENSE_SHA256",
                        {n: frozenset({prov.sha256_bytes((d / n).read_bytes())}) for n in prov.REQUIRED_LICENSES})
    return d


def _ns(nemo_file, run, out, licenses, **kw):
    base = dict(format="nemo", model=str(nemo_file), weights=None, run_dir=str(run), no_provenance=False, family="core", revision=None,
                license_dir=str(licenses), allow_missing_licenses=False, out=str(out), average_top_k=None, average_min_step_separation=0)
    return argparse.Namespace(**{**base, **kw})


def _weights_of(nemo_path):
    import io
    import tarfile
    with tarfile.open(nemo_path) as t:
        m = next(x for x in t.getmembers() if x.name.endswith("model_weights.ckpt"))
        return torch.load(io.BytesIO(t.extractfile(m).read()), weights_only=True)


def test_default_export_is_unchanged_it_exports_the_last_checkpoint(nemo_file, tmp_path, licenses, monkeypatch):
    run, _ = _run(tmp_path)
    seen = {}
    monkeypatch.setattr(api, "export_model", lambda *a, **k: seen.update(w=a[2], run=k["run"]) or {"status": "x"})
    monkeypatch.setattr(cli, "_resolve", lambda s: s)
    cli.cmd_export(_ns(nemo_file, run, tmp_path / "x", licenses))
    assert seen["w"].endswith("-last.ckpt") and "averaged_checkpoints" not in seen["run"]
    assert not (run / "averaged").exists()


def test_average_export_exports_the_mean_and_parity_holds_for_it(nemo_file, tmp_path, licenses, monkeypatch):
    """The exported .nemo carries exactly the averaged tensors, the run's provenance stays (no external-weights stamp), the
    averaged checkpoints are recorded, and the tensor parity check against the averaged state finds nothing to report."""
    run, states = _run(tmp_path)
    monkeypatch.setattr(cli, "_resolve", lambda s: s)
    out = tmp_path / "exp"
    cli.cmd_export(_ns(nemo_file, run, out, licenses, average_top_k=5))
    avg = run / "averaged" / "top5.ckpt"
    p = json.loads((out / "MODEL_PROVENANCE.json").read_text())
    assert p["run"]["flags"] == [] and p["run"]["averaged_checkpoints"]["k"] == 5
    assert p["run"]["averaged_checkpoints"]["average_sha256"] == sha256_file(avg) and len(p["run"]["averaged_checkpoints"]["sources"]) == 5
    want = torch.load(avg, weights_only=True)["state_dict"]
    got = _weights_of(out / "model.nemo")
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    rep = parity.parity_report(nemo_file, out / "model.nemo", "nemo", "core", source_weights=avg)
    assert not any("differ" in r or "missing" in r for r in rep["reasons"])         # tensors identical; only fixtures are missing
    assert rep["state"] == "insufficient_evidence"
    other = run / "checkpoints" / next(n for n in sorted(p.name for p in (run / "checkpoints").glob("*.ckpt")) if "last" not in n)
    bad = parity.parity_report(nemo_file, out / "model.nemo", "nemo", "core", source_weights=other)
    assert bad["state"] == "fail"                                                    # a single checkpoint is not the averaged export


def test_average_export_refusals(nemo_file, tmp_path, licenses, monkeypatch):
    from indic_transcribe_finetune.errors import ConfigError
    run, _ = _run(tmp_path)
    monkeypatch.setattr(cli, "_resolve", lambda s: s)
    with pytest.raises(ConfigError, match="--average-top-k"):
        cli.cmd_export(_ns(nemo_file, run, tmp_path / "a", licenses, average_top_k=5, weights=str(run / "checkpoints" / "x.ckpt")))
    run2, _ = _run(tmp_path / "m", mode="max")
    with pytest.raises(ConfigError, match="LOWEST"):
        cli.cmd_export(_ns(nemo_file, run2, tmp_path / "b", licenses, average_top_k=5))


def test_cli_flag_defaults(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_export", lambda a: seen.append(a) or 0)
    base = ["export", "--format", "nemo", "--model", "m", "--family", "core", "--out", "o", "--run-dir", "r"]
    cli.main(base)
    cli.main(base + ["--average-top-k"])
    cli.main(base + ["--average-top-k", "3", "--average-min-step-separation", "200"])
    assert [(a.average_top_k, a.average_min_step_separation) for a in seen] == [(None, 0), (5, 0), (3, 200)]
