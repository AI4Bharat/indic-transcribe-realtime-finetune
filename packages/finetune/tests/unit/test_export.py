import dataclasses
import io
import json
import tarfile

import pytest
import yaml

from indic_transcribe_finetune.errors import ModelValidationError
from indic_transcribe_finetune.export import nemo_export, packages, parity, provenance as prov, safetensors_io as sio
from indic_transcribe_finetune.export.api import export_model
from indic_transcribe_finetune.models.loader import inspect_nemo, sha256_file

T = sio.RawTensor
SPEC = {"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]}


def state(scale=1.0, adapters=True):
    st = {"encoder.w": T.f32([1 * scale, 2, 3, 4], (2, 2)), "transf_decoder.emb": T.f32([5, 6 * scale], (2,)),
          "log_softmax.b": T.f32([0.5], (1,))}
    if adapters:
        st["encoder.adapter_layer.itf_adapter.module.0.weight"] = T.f32([9, 8], (2,))
    return st


@pytest.fixture
def licenses(tmp_path, monkeypatch):
    d = tmp_path / "lic"
    d.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (d / n).write_text(f"verbatim text of {n}")
    # test-only approval of these placeholder texts (the real registry is empty until counsel pins hashes)
    monkeypatch.setattr(prov, "APPROVED_LICENSE_SHA256",
                        {n: frozenset({prov.sha256_bytes((d / n).read_bytes())}) for n in prov.REQUIRED_LICENSES})
    return d


@pytest.fixture
def info(nemo_file):
    i = inspect_nemo(nemo_file, family="core")
    return dataclasses.replace(i, tokenizer_problems=[])      # fake tokenizer bytes: bypass the real lock only here


def test_safetensors_roundtrip_and_header_validation(tmp_path):
    p = tmp_path / "a.safetensors"
    sio.save_state(p, state(), metadata={"k": "v"})
    out = sio.read_state(p)
    assert out["encoder.w"].floats() == [1, 2, 3, 4] and out["encoder.w"].shape == (2, 2)
    assert sio.read_header(p)["__metadata__"] == {"k": "v"}
    assert set(sio.tensor_hashes(p)) == set(state())
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(sio.SafetensorsError):
        sio.read_header(bad)
    with pytest.raises(sio.SafetensorsError):
        (tmp_path / "t.safetensors").write_bytes(b"\x01")
        sio.read_header(tmp_path / "t.safetensors")


def test_sharding_respects_limit_and_writes_index(tmp_path):
    st = {f"t{i}": T.f32([float(i)] * 4, (4,)) for i in range(6)}          # 16 B each
    idx = sio.save_sharded(tmp_path / "o", st, 40)
    files = sorted({v for v in idx["weight_map"].values()})
    assert len(files) == 3 and files[0].startswith("model-00001-of-00003")
    assert idx["metadata"]["total_size"] == 96
    assert (tmp_path / "o" / "model.safetensors.index.json").is_file()
    for f in files:
        assert (tmp_path / "o" / f).stat().st_size <= 40 + 8 + 2000          # header overhead only


def test_repack_nemo_is_deterministic_and_changes_only_weights(nemo_file, tmp_path):
    a = nemo_export.repack_nemo(nemo_file, tmp_path / "a.nemo", b"NEWWEIGHTS")
    b = nemo_export.repack_nemo(nemo_file, tmp_path / "b.nemo", b"NEWWEIGHTS")
    assert sha256_file(a) == sha256_file(b)
    assert nemo_export.extract_member(a, "model_weights.ckpt") == b"NEWWEIGHTS"
    for n in ("model_config.yaml", "spl.model", "ml.model"):
        assert nemo_export.extract_member(a, n) == nemo_export.extract_member(nemo_file, n)
    i0, i1 = inspect_nemo(nemo_file), inspect_nemo(a)
    assert (i0.tokenizer_hash, i0.prompt_schema_hash) == (i1.tokenizer_hash, i1.prompt_schema_hash)


def test_repack_requires_single_weights_member(tmp_path, nemo_file):
    from conftest import make_nemo
    bad = tmp_path / "bad.nemo"
    with tarfile.open(bad, "w") as tf:
        ti = tarfile.TarInfo("model_config.yaml")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"{}"))
    with pytest.raises(ModelValidationError, match="exactly one"):
        nemo_export.repack_nemo(bad, tmp_path / "o.nemo", b"x")


def test_export_nemo_with_licences(nemo_file, tmp_path, licenses):
    out = tmp_path / "ex"
    p = export_model("nemo", nemo_file, "unused", out, family="core", license_dir=licenses, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    assert (out / "model.nemo").is_file() and (out / "NOTICE").is_file()
    assert (out / "LICENSES" / "INDIC_OPEN_MODEL_LICENSE.txt").read_text().startswith("verbatim")
    assert p["licences"]["closure"] == "complete" and p["counsel_approval"] == "required_before_publication"
    assert "model.nemo" in p["file_sha256"]
    from indic_transcribe_finetune.export.nemo_export import extract_member
    import yaml
    assert yaml.safe_load(extract_member(out / "model.nemo", "model_config.yaml"))["itf_adapters"]["dim"] == 8
    notice = (out / "NOTICE").read_text()
    assert "CC-BY-4.0" in notice and "Indic Open Model License" in notice


def test_export_refuses_missing_licences_unless_allowed(nemo_file, tmp_path):
    with pytest.raises(prov.LicenseClosureError, match="closure incomplete"):
        export_model("nemo", nemo_file, "x", tmp_path / "a", family="core", license_dir=None, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    p = export_model("nemo", nemo_file, "x", tmp_path / "b", family="core", allow_missing_licenses=True, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    assert p["status"] == "UNVERIFIED" and p["licences"]["closure"] == "incomplete"


def test_safetensors_package_contents_and_hashes(nemo_file, tmp_path, licenses, info):
    out = tmp_path / "pkg"
    p = packages.export_safetensors(nemo_file, out, state(), family="core", revision="a" * 40, license_dir=licenses,
                                    training_args={"lr": 1e-5}, metrics={"macro": 0.1}, info=info)
    for n in ("config.json", "nemo_config.yaml", "model.safetensors", "model.safetensors.index.json",
              "tokenizer_spl_tokens.model", "tokenizer_multilingual.model", "generation_config.json",
              "training_args.yaml", "metrics.json", "README.md", "hashes.json", "NOTICE", "MODEL_PROVENANCE.json"):
        assert (out / n).is_file(), n
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["model_type"] == "indic_transcribe_canary_aed" and cfg["transformers_native"] is False
    assert "trust_remote_code" not in json.dumps(cfg) and "auto_map" not in cfg
    h = json.loads((out / "hashes.json").read_text())
    assert h["config.json"] == prov.sha256_bytes((out / "config.json").read_bytes())
    assert p["base_model"]["revision"] == "a" * 40
    assert (out / "tokenizer_spl_tokens.model").read_bytes() == b"spl-bytes"


def test_adapter_package_only_adapter_tensors(nemo_file, tmp_path, licenses, info):
    out = tmp_path / "ad"
    packages.export_adapter(nemo_file, out, state(), family="core", revision="b" * 40, license_dir=licenses,
                            adapter_cfg={"dim": 128}, info=info)
    names = set(sio.read_state(out / "adapter_model.safetensors"))
    assert names == {"encoder.adapter_layer.itf_adapter.module.0.weight"}
    base = json.loads((out / "base_model.json").read_text())
    assert base["nemo_sha256"] == info.sha256 and base["revision"] == "b" * 40
    assert json.loads((out / "adapter_config.json").read_text())["dim"] == 128
    with pytest.raises(packages.ExportError, match="no adapter parameters"):
        packages.export_adapter(nemo_file, tmp_path / "x", state(adapters=False), family="core", license_dir=licenses, info=info)


def test_export_refuses_tokenizer_not_matching_lock(nemo_file, tmp_path, licenses):
    from indic_transcribe_finetune.adapters import contracts
    if contracts.SOURCE != "contracts":
        pytest.skip("needs the contracts lock")
    with pytest.raises(ModelValidationError, match="contract lock"):
        packages.export_safetensors(nemo_file, tmp_path / "p", state(), family="core", license_dir=licenses)


# ---------------------------------------------------------------- parity
def _pkg(nemo_file, tmp_path, licenses, info, st, name="pkg"):
    out = tmp_path / name
    packages.export_safetensors(nemo_file, out, st, family="core", license_dir=licenses, info=info,
                                adapter_cfg=SPEC if packages.has_adapter_tensors(st) else None)
    return out


def test_parity_identical_passes_and_detects_changes(nemo_file, tmp_path, licenses, info, monkeypatch):
    monkeypatch.setattr(parity.contracts, "tokenizer_identity",
                        lambda fam, files: (info.tokenizer_hash, []))             # fake tokenizer bytes only
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    fa = parity.fingerprint(a, "safetensors", "core")
    assert parity.compare_fingerprints(fa, parity.fingerprint(a, "safetensors", "core")) == []
    changed = _pkg(nemo_file, tmp_path, licenses, info, state(scale=2.0), "c")
    probs = parity.compare_fingerprints(fa, parity.fingerprint(changed, "safetensors", "core"))
    assert any("tensor bytes differ" in p for p in probs)
    miss = state()
    del miss["log_softmax.b"]
    probs = parity.compare_fingerprints(fa, parity.fingerprint(_pkg(nemo_file, tmp_path, licenses, info, miss, "m"),
                                                               "safetensors", "core"))
    assert any("missing after reload" in p for p in probs)


def test_parity_detects_reordered_tokenizer(nemo_file, tmp_path, licenses, info, monkeypatch):
    monkeypatch.setattr(parity.contracts, "tokenizer_identity",
                        lambda fam, files: (parity._sha(json.dumps(files, sort_keys=True).encode()), []))
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    fa = parity.fingerprint(a, "safetensors", "core")
    (a / "tokenizer_multilingual.model").write_bytes(b"reordered")
    probs = parity.compare_fingerprints(fa, parity.fingerprint(a, "safetensors", "core"))
    assert any("tokenizer_hash differs" in p for p in probs)


def test_parity_clean_process_nemo_kind(nemo_file, tmp_path):
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", b"W")
    rep = parity.parity_report(nemo_file, out, "nemo", "core",
                               expected_weights_sha256=parity._sha(b"W"))
    assert rep["state"] == "insufficient_evidence"                    # structural parity ok, decode parity not run
    assert any("decode parity" in r for r in rep["reasons"]) and not any("differ" in r for r in rep["reasons"])
    rep = parity.parity_report(nemo_file, out, "nemo", "core", expected_weights_sha256=parity._sha(b"other"))
    assert rep["state"] == "fail"


def test_parity_clean_process_detects_lock_deviation_for_safetensors(nemo_file, tmp_path, licenses, info, monkeypatch):
    from indic_transcribe_finetune.adapters import contracts
    if contracts.SOURCE != "contracts":
        pytest.skip("needs the contracts lock")
    monkeypatch.setattr(parity.contracts, "tokenizer_identity", lambda fam, files: (info.tokenizer_hash, []))
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    rep = parity.parity_report(nemo_file, a, "safetensors", "core")
    assert rep["state"] == "fail" and any("contract lock" in r for r in rep["reasons"])   # fake tokenizer files


def test_compare_decodes_exact_and_tolerance():
    a = {"f1": {"token_ids": [1, 2], "text": "x", "logits": [[1.0, 2.0]]}}
    assert parity.compare_decodes(a, json.loads(json.dumps(a))) == []
    b = {"f1": {"token_ids": [1, 2], "text": "x", "logits": [[1.0 + 1e-6, 2.0]]}}
    assert parity.compare_decodes(a, b) == []
    b["f1"]["logits"] = [[1.01, 2.0]]
    assert parity.compare_decodes(a, b, "fp32") and parity.compare_decodes(a, b, "bf16") == []
    b["f1"]["token_ids"] = [1, 3]
    b["f1"]["text"] = "y"
    probs = parity.compare_decodes(a, b, "bf16")
    assert any("token ids" in p for p in probs) and any("transcript" in p for p in probs)
    assert parity.compare_decodes(a, {}) 


def test_fixture_coverage_rule():
    assert parity.check_fixture_coverage([{"lang": "hi"}] * 5)
    fx = [{"lang": l} for l in ("hi", "ta", "bn") * 7]
    assert parity.check_fixture_coverage(fx) == []


def test_parity_compares_trained_source_not_base_and_needs_fixtures(nemo_file, tmp_path):
    torch = pytest.importorskip("torch")
    trained = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(3)}
    ck = tmp_path / "t.ckpt"
    torch.save({"state_dict": trained}, ck)
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", nemo_export.checkpoint_to_weights_bytes(ck))
    rep = parity.parity_report(nemo_file, out, "nemo", "core", source_weights=ck)
    assert rep["state"] == "insufficient_evidence"                    # tensors match the TRAINED state; no fixtures -> never pass
    assert not any("differ" in r or "missing" in r for r in rep["reasons"])
    # exported artefact that is NOT the trained state fails (previously only base-vs-export was compared)
    other = tmp_path / "o.ckpt"
    torch.save({"state_dict": {"w": trained["w"] + 1, "b": trained["b"]}}, other)
    out2 = nemo_export.repack_nemo(nemo_file, tmp_path / "e2.nemo", nemo_export.checkpoint_to_weights_bytes(other))
    rep = parity.parity_report(nemo_file, out2, "nemo", "core", source_weights=ck)
    assert rep["state"] == "fail" and any("tensor bytes differ" in r for r in rep["reasons"])


def test_parity_without_trained_source_is_never_pass(nemo_file, tmp_path):
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", b"W")
    rep = parity.parity_report(nemo_file, out, "nemo", "core")
    assert rep["state"] == "insufficient_evidence" and any("pre-export" in r for r in rep["reasons"])


def test_safetensors_save_handles_tied_weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    w = torch.randn(4, 3)
    sio.save_state(tmp_path / "t.safetensors", {"emb": w, "head": w, "x": torch.ones(2)})
    assert set(sio.read_header(tmp_path / "t.safetensors")) - {"__metadata__"} == {"emb", "head", "x"}


def test_placeholder_licence_text_is_not_closure(tmp_path):
    d = tmp_path / "lic"
    d.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (d / n).write_text("anything")
    with pytest.raises(prov.LicenseClosureError, match="not counsel-approved"):
        prov.copy_licenses(d, tmp_path / "o")
    rec = prov.copy_licenses(d, tmp_path / "o2", allow_missing=True)
    assert rec["closure"] == "incomplete" and set(rec["unapproved"]) == set(prov.REQUIRED_LICENSES)


def test_run_context_refuses_family_mismatch(tmp_path, nemo_file):
    import json
    from indic_transcribe_finetune.export.api import run_context
    from indic_transcribe_finetune.errors import ItfError
    (tmp_path / "run_state.json").write_text(json.dumps({"base_model_family": "flex", "run_name": "r", "flags": ["data_gate_unverified"]}))
    with pytest.raises(ItfError, match="family"):
        run_context(tmp_path, nemo_file, "core")
    ctx = run_context(tmp_path, nemo_file, "flex")
    assert ctx["run"]["flags"] == ["data_gate_unverified"] and ctx["weights"] is None


def test_packaged_licences_are_approved_and_default_for_cli(tmp_path):
    from indic_transcribe_finetune import cli
    d = prov.PACKAGED_LICENSE_DIR
    for n in prov.REQUIRED_LICENSES:
        assert (d / n).is_file() and prov.sha256_bytes((d / n).read_bytes()) in prov.APPROVED_LICENSE_SHA256[n]
    rec = prov.copy_licenses(d, tmp_path / "o")          # real registry, no monkeypatch: closure complete
    assert rec["closure"] == "complete" and not rec["unapproved"] and not rec["missing"]
    # a modified text is not approved
    bad = tmp_path / "bad"
    bad.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (bad / n).write_bytes((d / n).read_bytes() + b"\n")
    with pytest.raises(prov.LicenseClosureError):
        prov.copy_licenses(bad, tmp_path / "o2")
    # CLI: --license-dir defaults to the packaged dir; --run-dir is required unless --weights --no-provenance
    from indic_transcribe_finetune.errors import ConfigError
    import argparse
    ns = dict(format="nemo", model="m", weights=None, run_dir=None, no_provenance=False, family="core", revision=None,
              license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
    with pytest.raises(ConfigError, match="--run-dir is required"):
        cli.cmd_export(argparse.Namespace(**ns))
    with pytest.raises(ConfigError, match="--no-provenance is only for"):
        cli.cmd_export(argparse.Namespace(**dict(ns, no_provenance=True)))


def test_no_provenance_export_is_unverified(nemo_file, tmp_path, monkeypatch):
    from indic_transcribe_finetune import cli
    import argparse
    from indic_transcribe_finetune.export import api
    seen = {}
    monkeypatch.setattr(api, "export_model", lambda *a, **k: seen.update(k) or {"status": "UNVERIFIED"})
    ns = argparse.Namespace(format="nemo", model="m", weights="w.ckpt", run_dir=None, no_provenance=True, family="core",
                            revision=None, license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
    cli.cmd_export(ns)
    assert seen["license_dir"] == prov.PACKAGED_LICENSE_DIR
    assert any(str(f).endswith("unverified") for f in seen["run"]["flags"])


# ---------------------------------------------------------------- adapter spec in packages, package loading, decode parity
def test_safetensors_export_of_adapter_state_carries_the_adapter_spec(nemo_file, tmp_path, licenses, info, monkeypatch):
    """Without the spec (norm pre/post, dropout, locations) the 'adapter_layer' tensors cannot be rebuilt: the package
    could only be reloaded with the training run dir at hand."""
    monkeypatch.setattr(packages, "inspect_nemo", lambda *a, **k: info)
    out = tmp_path / "pkg"
    export_model("safetensors", nemo_file, "unused", out, family="core", license_dir=licenses, state=state(),
                 adapter_cfg={**SPEC, "enabled": True})
    assert json.loads((out / "config.json").read_text())["itf_adapters"] == SPEC
    ncfg = yaml.safe_load((out / "nemo_config.yaml").read_text())
    assert ncfg.pop("itf_adapters") == SPEC and ncfg == info.model_config            # the only addition to the base config
    monkeypatch.setattr(parity.contracts, "tokenizer_identity", lambda fam, files: (info.tokenizer_hash, []))
    fp = parity.fingerprint(out, "safetensors", "core")
    assert fp["adapter_spec"] == SPEC and fp["package_problems"] == []
    assert fp["config_sha256"] == parity.fingerprint(nemo_file, "nemo", "core")["config_sha256"]
    from indic_transcribe_finetune.export.load import read_package
    assert read_package(out)["kind"] == "safetensors" and read_package(out)["adapter_spec"] == SPEC
    plain = tmp_path / "plain"                                                          # no adapter tensors: no section
    export_model("safetensors", nemo_file, "unused", plain, family="core", license_dir=licenses, state=state(adapters=False))
    assert "itf_adapters" not in json.loads((plain / "config.json").read_text())
    assert read_package(plain)["adapter_spec"] is None and parity.fingerprint(plain, "safetensors", "core")["package_problems"] == []


@pytest.mark.parametrize("fmt", ["nemo", "safetensors", "adapter"])
def test_export_of_adapter_state_without_a_spec_is_refused(nemo_file, tmp_path, licenses, info, monkeypatch, fmt):
    from indic_transcribe_finetune.errors import ItfError
    monkeypatch.setattr(packages, "inspect_nemo", lambda *a, **k: info)
    for cfg in (None, {"dim": 8}):
        with pytest.raises(ItfError, match="adapter spec is missing or incomplete"):
            export_model(fmt, nemo_file, "unused", tmp_path / "o", family="core", license_dir=licenses, state=state(), adapter_cfg=cfg)


def test_adapter_spec_falls_back_to_the_run_config_next_to_the_checkpoint(tmp_path):
    from indic_transcribe_finetune.export.api import resolve_adapter_spec
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text(yaml.safe_dump({"adapter": {**SPEC, "enabled": True}}))
    assert resolve_adapter_spec(state(), None, run / "checkpoints" / "x-last.ckpt") == SPEC
    assert resolve_adapter_spec(state(adapters=False), SPEC, None) is None


def test_package_without_spec_is_reported_as_not_reloadable(nemo_file, tmp_path, licenses, info, monkeypatch):
    """Packages written before the spec was exported: parity must say so instead of passing on tensors alone."""
    from indic_transcribe_finetune.export.load import PackageLoadError, read_package
    monkeypatch.setattr(parity.contracts, "tokenizer_identity", lambda fam, files: (info.tokenizer_hash, []))
    old = tmp_path / "old"
    packages.export_safetensors(nemo_file, old, state(), family="core", license_dir=licenses, info=info)
    with pytest.raises(PackageLoadError, match="adapter spec is incomplete"):
        read_package(old)
    fp = parity.fingerprint(old, "safetensors", "core")
    assert any("not reloadable" in p for p in parity.compare_fingerprints(fp, fp))
    ad = tmp_path / "ad"
    packages.export_adapter(nemo_file, ad, state(), family="core", license_dir=licenses, adapter_cfg={"dim": 8}, info=info)
    assert any("not reloadable" in p for p in parity.fingerprint(ad, "adapter", "core")["package_problems"])
    with pytest.raises(PackageLoadError, match="neither a safetensors package"):
        read_package(tmp_path)


def _trained(tmp_path, torch, name="t.ckpt", base_shift=0.0, **extra):
    """A 'training run' on the fake base: base tensors untouched (unless base_shift), plus adapter tensors."""
    base = {"encoder.w": torch.arange(4, dtype=torch.float32).reshape(2, 2) + base_shift, "n": torch.tensor(3, dtype=torch.int64)}
    sd = {**base, "encoder.layers.0.itf_adapters.adapter_layer.up.weight": torch.ones(2, 2, dtype=torch.float32) * 0.5, **extra}
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "resolved_config.yaml").write_text(yaml.safe_dump({"adapter": {**SPEC, "enabled": True}}))
    ck = run / "checkpoints" / name
    torch.save({"state_dict": sd}, ck)
    return ck, base


def _base_with_weights(tmp_path, torch, base):
    from conftest import make_nemo
    buf = io.BytesIO()
    torch.save(base, buf)
    return make_nemo(tmp_path / "base.nemo", extra_members={"model_weights.ckpt": buf.getvalue()})


def _fixtures(tmp_path, n=21):
    f = tmp_path / "fx.jsonl"
    f.write_text("".join(json.dumps({"id": f"fx{i:02d}", "lang": ["hi", "ta", "bn"][i % 3], "mode": "native",
                                     "audio_filepath": f"a{i}.wav", "duration": 1.0}) + "\n" for i in range(n)))
    return f


def _fake_decoder(monkeypatch, export_changes=False, finetune_changes=True):
    """Stand-in for the clean-process NeMo decode: records how each side was loaded."""
    calls = []

    def fake(path, fixtures, precision, timeout=3600, weights=None, adapter_spec=None, package=None, package_kind=None):
        side = "export" if (package or (weights is None and str(path).endswith("model.nemo"))) else ("pre" if weights else "base")
        calls.append({"side": side, "path": str(path), "weights": weights, "adapter_spec": adapter_spec, "package": package,
                      "package_kind": package_kind})
        ids = [1, 2, 3]
        if side != "base" and finetune_changes:
            ids = [1, 2, 4]
        if side == "export" and export_changes:
            ids = [9]
        return {json.loads(x)["id"]: {"token_ids": ids, "text": str(ids), "logits": None}
                for x in open(fixtures).read().splitlines()}
    monkeypatch.setattr(parity, "_clean_decode", fake)
    return calls


def test_adapter_package_parity_tensors_and_decode(tmp_path, licenses, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ck, base = _trained(tmp_path, torch)
    nemo = _base_with_weights(tmp_path, torch, base)
    out = tmp_path / "ad"
    export_model("adapter", nemo, ck, out, family="core", license_dir=licenses)        # spec found next to the checkpoint
    assert {k: json.loads((out / "adapter_config.json").read_text())[k] for k in SPEC} == SPEC
    # tensors: adapter tensors equal the source's, every other source tensor equals the base (dtype codes comparable)
    rep = parity.parity_report(nemo, out, "adapter", "core", source_weights=ck)
    assert rep["state"] == "insufficient_evidence" and rep["reasons"] == [
        "decode parity (token ids, transcripts) not run: pass --fixtures on a host with NeMo"]
    calls = _fake_decoder(monkeypatch)
    rep = parity.parity_report(nemo, out, "adapter", "core", fixtures=_fixtures(tmp_path), source_weights=ck)
    assert rep["state"] == "pass" and rep["decode"] == {"fixtures": 21, "identical_to_pre_export": True, "differs_from_base": 21}
    pre, exp, null = calls
    assert (pre["side"], pre["weights"], pre["adapter_spec"], pre["package"]) == ("pre", str(ck), SPEC, None)   # the RUN's spec
    assert (exp["path"], exp["package"], exp["package_kind"], exp["weights"]) == (str(nemo), str(out), "adapter", None)
    assert (null["side"], null["weights"], null["package"]) == ("base", None, None)
    # the reloaded package decodes differently: fail
    _fake_decoder(monkeypatch, export_changes=True)
    rep = parity.parity_report(nemo, out, "adapter", "core", fixtures=_fixtures(tmp_path), source_weights=ck)
    assert rep["state"] == "fail" and any("token ids differ" in r for r in rep["reasons"]) and not rep["decode"]["identical_to_pre_export"]
    # null: the fine-tune does not change any fixture, so identical decodes prove nothing; said in the report
    _fake_decoder(monkeypatch, finetune_changes=False)
    rep = parity.parity_report(nemo, out, "adapter", "core", fixtures=_fixtures(tmp_path), source_weights=ck)
    assert rep["decode"]["differs_from_base"] == 0 and any("null check" in r for r in rep["reasons"])
    calls = _fake_decoder(monkeypatch)
    parity.parity_report(nemo, out, "adapter", "core", fixtures=_fixtures(tmp_path), source_weights=ck, base_null=False)
    assert [c["side"] for c in calls] == ["pre", "export"]


def test_adapter_package_parity_refuses_a_run_that_trained_more_than_adapters(tmp_path, licenses, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    _, base = _trained(tmp_path, torch)
    nemo = _base_with_weights(tmp_path, torch, base)
    ck, _ = _trained(tmp_path, torch, "moved.ckpt", base_shift=1.0)                    # e.g. decoder_only with adapters on
    out = tmp_path / "ad"
    export_model("adapter", nemo, ck, out, family="core", license_dir=licenses)
    rep = parity.parity_report(nemo, out, "adapter", "core", source_weights=ck)
    assert rep["state"] == "fail" and any("cannot reproduce this model" in r and "encoder.w" in r for r in rep["reasons"])
    other = _base_with_weights(tmp_path / "run", torch, {**base, "n": torch.tensor(4, dtype=torch.int64)})
    rep = parity.parity_report(other, out, "adapter", "core", source_weights=ck)
    assert any("not the base .nemo named in the adapter package" in r for r in rep["reasons"])


def test_safetensors_package_parity_against_a_torch_checkpoint(tmp_path, licenses, info, monkeypatch):
    """A Lightning checkpoint inventory (torch dtypes) must compare equal to the safetensors header (F32, I64...)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ck, base = _trained(tmp_path, torch)
    nemo = _base_with_weights(tmp_path, torch, base)
    real = inspect_nemo(nemo, family="core")
    monkeypatch.setattr(packages, "inspect_nemo", lambda *a, **k: dataclasses.replace(real, tokenizer_problems=[]))
    out = tmp_path / "st"
    export_model("safetensors", nemo, ck, out, family="core", license_dir=licenses)
    assert json.loads((out / "config.json").read_text())["itf_adapters"] == SPEC
    monkeypatch.setattr(parity, "fingerprint_clean_process", lambda p, k, f: parity.fingerprint(p, k, f))   # in-process:
    monkeypatch.setattr(parity.contracts, "tokenizer_identity", lambda fam, files: (real.tokenizer_hash, []))   # fake tokenizer bytes
    calls = _fake_decoder(monkeypatch)
    rep = parity.parity_report(nemo, out, "safetensors", "core", fixtures=_fixtures(tmp_path), source_weights=ck)
    assert rep["state"] == "pass", rep["reasons"]
    assert [(c["side"], c["package_kind"]) for c in calls] == [("pre", None), ("export", "safetensors"), ("base", None)]
    other, _ = _trained(tmp_path, torch, "o.ckpt", **{"encoder.layers.0.itf_adapters.adapter_layer.up.weight": torch.zeros(2, 2)})
    rep = parity.parity_report(nemo, out, "safetensors", "core", source_weights=other)
    assert rep["state"] == "fail" and any("tensor bytes differ" in r for r in rep["reasons"])
    # adapter tensors in --source-weights but no spec to rebuild the pre-export model: decode is not attempted
    lone = tmp_path / "lone.ckpt"
    lone.write_bytes(ck.read_bytes())
    calls = _fake_decoder(monkeypatch)
    rep = parity.parity_report(nemo, out, "safetensors", "core", fixtures=_fixtures(tmp_path), source_weights=lone)
    assert rep["state"] == "insufficient_evidence" and any("--adapter-spec" in r for r in rep["reasons"]) and calls == []


def test_apply_package_state_accepts_only_an_exact_fit():
    torch = pytest.importorskip("torch")
    from indic_transcribe_finetune.export.load import PackageLoadError, apply_package_state

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(2, 2)
            self.itf_adapters = torch.nn.ModuleDict({"adapter_layer": torch.nn.Linear(2, 2)})

    m = Layer()
    full = {k: torch.full_like(v, 2.0) for k, v in m.state_dict().items()}
    ad = {k: torch.full_like(v, 3.0) for k, v in m.state_dict().items() if "adapter_layer" in k}
    apply_package_state(m, full, "safetensors")
    assert m.w.weight[0, 0].item() == 2.0
    apply_package_state(m, ad, "adapter")
    assert m.itf_adapters["adapter_layer"].weight[0, 0].item() == 3.0 and m.w.weight[0, 0].item() == 2.0   # base untouched
    with pytest.raises(PackageLoadError, match="do not fit the base architecture"):
        apply_package_state(m, ad, "safetensors")                                  # strict: every tensor required
    with pytest.raises(PackageLoadError, match="1 unexpected"):
        apply_package_state(m, {**ad, "w.weight": full["w.weight"]}, "adapter")    # an adapter package never carries base tensors
    with pytest.raises(PackageLoadError, match="1 missing"):
        apply_package_state(m, dict(list(ad.items())[:1]), "adapter")


def test_package_load_checks_the_base_before_nemo_is_imported(nemo_file, tmp_path, licenses, info):
    """A package that names no base sha256 (or another base) is refused, not loaded onto any shape-compatible .nemo."""
    import json
    from indic_transcribe_finetune.export.load import PackageLoadError, load_package
    ad = tmp_path / "ad"
    packages.export_adapter(nemo_file, ad, state(), family="core", license_dir=licenses, adapter_cfg=SPEC, info=info)
    other = tmp_path / "other.nemo"
    other.write_bytes(b"not the base")
    with pytest.raises(PackageLoadError, match="is not the base model of this package"):
        load_package(other, ad)
    bm = ad / "base_model.json"
    bm.write_text(json.dumps({**json.loads(bm.read_text()), "nemo_sha256": None}))
    with pytest.raises(PackageLoadError, match="does not name the sha256 of its base model"):
        load_package(nemo_file, ad)


def test_export_of_weights_from_outside_the_run_is_stamped(nemo_file, tmp_path, monkeypatch):
    """`itf export --run-dir R --weights W` stamped R's provenance on any W. Only a checkpoint of R, or an `itf average`
    output naming R (and still the averaged bytes), keeps the run's provenance; anything else is stamped UNVERIFIED."""
    import argparse
    from indic_transcribe_finetune import cli
    from indic_transcribe_finetune.export import api
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "run_state.json").write_text(json.dumps({"base_model_family": "core", "run_name": "r", "run_id": "a" * 32, "flags": []}))
    own = run / "checkpoints" / "r-step=10.ckpt"
    own.write_bytes(b"own")
    foreign = tmp_path / "foreign.ckpt"
    foreign.write_bytes(b"foreign")
    avg = tmp_path / "avg.pt"
    avg.write_bytes(b"averaged")
    seen = {}
    monkeypatch.setattr(api, "export_model", lambda *a, **k: seen.update(k) or {"status": "x"})
    monkeypatch.setattr("indic_transcribe_finetune.cli._resolve", lambda s: s)

    def flags(weights):
        ns = argparse.Namespace(format="nemo", model=str(nemo_file), weights=str(weights), run_dir=str(run), no_provenance=False,
                                family="core", revision=None, license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
        cli.cmd_export(ns)
        return seen["run"]["flags"]
    assert flags(own) == [] and flags(foreign) == ["weights_external_unverified"]
    meta = {"run_id": "a" * 32, "sha256": sha256_file(avg)}
    (tmp_path / "avg.pt.average.json").write_text(json.dumps(meta))
    assert flags(avg) == []
    (tmp_path / "avg.pt.average.json").write_text(json.dumps({**meta, "run_id": "b" * 32}))        # another run's average
    assert flags(avg) == ["weights_external_unverified"]
    (tmp_path / "avg.pt.average.json").write_text(json.dumps(meta))
    avg.write_bytes(b"edited after averaging")
    assert flags(avg) == ["weights_external_unverified"]
    p = prov.write_provenance(tmp_path, kind="nemo", base={}, run={"flags": ["weights_external_unverified"]},
                              closure={"closure": "complete"}, hashes={})
    assert p["status"] == "UNVERIFIED"
