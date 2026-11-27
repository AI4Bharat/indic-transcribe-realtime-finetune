import datetime as dt
import json

import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune.data.gate import check_gate, verify_attestation
from indic_transcribe_finetune.errors import GateError


def gcfg(p, m=None, **kw):
    d = {"attestation_path": str(p), "required": True, "max_age_hours": 168, "override_unverified": False,
         "manifest_files": {"train": str(m)} if m else {}}
    d.update(kw)
    return OmegaConf.create(d)


def test_pass(attestation):
    p, m = attestation()
    att = __import__("json").loads(p.read_text())
    g = check_gate(gcfg(p, m), family="core", tokenizer_hash=att["tokenizer_hash"],
                   prompt_schema_hash=att["model_prompt_schema_hash"])
    assert g.verified and g.sha256 and len(g.sha256) == 64


def test_wrong_family_refuses(attestation):
    p, m = attestation(family="flex")
    with pytest.raises(GateError, match="model_family"):
        check_gate(gcfg(p, m), family="core")


def test_missing_and_failed_refuse(tmp_path, attestation):
    with pytest.raises(GateError, match="no attestation_path"):
        check_gate(OmegaConf.create({"attestation_path": None, "required": True}))
    p, m = attestation(status="FAIL")
    with pytest.raises(GateError, match="not PASS|schema"):
        check_gate(gcfg(p, m))


def test_stale_refuses(attestation):
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=500)).isoformat()
    p, m = attestation(created_at=old)
    with pytest.raises(GateError, match="stale"):
        check_gate(gcfg(p, m))


def test_changed_manifest_after_qa_refuses(attestation):
    p, m = attestation()
    m.write_text('{"a":2}\n')
    with pytest.raises(GateError, match="differs from the attested"):
        check_gate(gcfg(p, m))


def test_hash_and_version_and_schema(attestation):
    p, m = attestation(minimum_finetune_version="9.0.0")
    with pytest.raises(GateError) as e:
        check_gate(gcfg(p, m), tokenizer_hash="X", prompt_schema_hash="Y")
    assert "tokenizer_hash" in str(e.value) and "prompt_schema_hash" in str(e.value) and "requires finetune" in str(e.value)
    assert verify_attestation({"status": "pass"})[0].startswith("schema:")


def test_override_yields_unverified_never_pass(attestation):
    p, m = attestation(status="FAIL")
    g = check_gate(gcfg(p, m, override_unverified=True))
    assert g.state == "UNVERIFIED" and g.reasons and not g.verified


def _data(att_manifest, gate, **src):
    return OmegaConf.create({"gate": gate, **src})


GATE = {"required": True, "max_age_hours": 168, "override_unverified": False, "manifest_files": {}}


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def test_attestation_bound_to_configured_source(attestation, tmp_path):
    p, m = attestation()
    other = tmp_path / "other_train.jsonl"
    other.write_text('{"audio_filepath":"x.wav","duration":1.0,"text":"y"}\n')
    gate = dict(GATE, attestation_path=str(p))                    # empty manifest_files map used to be enough to keep PASS
    ok = _data(m, gate, manifest_filepath=str(m))
    assert check_gate(ok.gate, family="core").verified
    bad = _data(m, gate, manifest_filepath=str(other))
    with pytest.raises(GateError, match="not covered by the attestation"):
        check_gate(bad.gate, family="core")
    # unrelated entry in manifest_files does not rescue a different consumed source
    gate2 = dict(gate, manifest_files={"train": str(m)})
    with pytest.raises(GateError, match="not covered by the attestation"):
        check_gate(_data(m, gate2, manifest_filepath=str(other)).gate, family="core")
    with pytest.raises(GateError, match="no consumed training manifest"):
        check_gate(_data(m, gate2).gate, family="core")


def test_flat_manifests_are_bound_by_role(attestation, tmp_path):
    """The attestation says which hash is train, dev and test: validating on the attested TEST split (or training on
    dev) used to bind, because any attested hash was accepted for any role."""
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    dev.write_text('{"d":1}\n')
    test.write_text('{"t":1}\n')
    p, m = attestation()
    import json
    att = json.loads(p.read_text())
    att["split_manifest_hashes"].update(dev=_sha(dev.read_bytes()), test=_sha(test.read_bytes()))
    p.write_text(json.dumps(att))
    gate = dict(GATE, attestation_path=str(p))
    assert check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=str(dev)).gate, family="core").verified
    with pytest.raises(GateError, match=r"test\.jsonl is the attested 'test' split, but it is configured as the validation manifest"):
        check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=[str(dev), str(test)]).gate, family="core")
    with pytest.raises(GateError, match=r"dev\.jsonl is the attested 'dev' split, but it is configured as the training manifest"):
        check_gate(_data(m, gate, manifest_filepath=str(dev), validation_manifest=str(dev)).gate, family="core")
    with pytest.raises(GateError, match="configured as the validation manifest"):
        check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=str(m)).gate, family="core")
    other = tmp_path / "val_other.jsonl"
    other.write_text('{"audio_filepath":"v.wav","duration":1.0,"text":"z"}\n')
    with pytest.raises(GateError, match="val_other.jsonl is not covered"):
        check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=str(other)).gate, family="core")


# ------------------------------------------------------------------ tarred / SHAR sources (bound through the pack index)
@pytest.fixture
def pack(attestation, tmp_path):
    """A miniature `itdb` back half: packed/{pack_index.json, flat/, nemo_tar/, shar/} + both input_cfg files (old
    wrapped shape with paths relative to the YAML), and an attestation carrying pack_index_sha256."""
    import gzip
    import json

    import yaml
    back = tmp_path / "work" / "backhalf"
    packed = back / "packed"
    fams, tar_entries, shar_entries = {}, [], []
    for split, lang, n in (("train", "hi", 2), ("train", "ta", 1), ("dev", "hi", 1)):
        key = f"{split}/{lang}/native/src-0001"
        td, sd = packed / "nemo_tar" / key, packed / "shar" / key
        (td / "sharded_manifests").mkdir(parents=True)
        sd.mkdir(parents=True)
        full = b""
        for k in range(n):
            rows = (json.dumps({"audio_filepath": f"a{k}.flac", "duration": 1.0, "text": "x", "shard_id": k}) + "\n").encode()
            (td / "sharded_manifests" / f"manifest_{k}.json").write_bytes(rows)
            (td / f"audio_{k}.tar").write_bytes(b"tar%d" % k)
            full += rows
        (td / "manifest.jsonl").write_bytes(full)
        shards = []
        for k in range(n):
            cuts = gzip.compress(b'{"id": "c%d"}\n' % k, mtime=0)
            (sd / f"cuts.{k:06d}.jsonl.gz").write_bytes(cuts)
            (sd / f"recording.{k:06d}.tar").write_bytes(b"rec")
            shards.append({"cuts": f"cuts.{k:06d}.jsonl.gz", "cuts_sha256": _sha(cuts), "recording": f"recording.{k:06d}.tar",
                           "recording_sha256": _sha(b"rec"), "n_members": 1})
        fams[key] = {"split": split, "lang": lang, "mode": "native", "source": "src",
                     "nemo_tar": {"dir": f"nemo_tar/{key}", "n_shards": n, "manifest": "manifest.jsonl", "manifest_sha256": _sha(full)},
                     "shar": {"dir": f"shar/{key}", "n_shards": n, "shards": shards}}
        if split == "train":
            tar_entries.append({"type": "nemo_tarred", "weight": 0.5, "tags": {"lang": lang},
                                "manifest_filepath": f"packed/nemo_tar/{key}/sharded_manifests/manifest__OP_0..{n - 1}_CL_.json",
                                "tarred_audio_filepaths": f"packed/nemo_tar/{key}/audio__OP_0..{n - 1}_CL_.tar"})
            shar_entries.append({"type": "lhotse_shar", "shar_path": f"packed/shar/{key}", "weight": 0.5, "tags": {"lang": lang}})
    (packed / "flat").mkdir()
    (packed / "flat" / "dev.jsonl").write_text('{"dev":1}\n')
    index = packed / "pack_index.json"
    index.write_text(json.dumps({"schema": "itdb.pack/v1", "families": fams}, sort_keys=True))
    (back / "input_cfg.nemo_tar.yaml").write_text(yaml.safe_dump({"input_cfg": tar_entries, "metadata": {"alpha": 0.5}}))   # old shape
    (back / "input_cfg.shar.yaml").write_text(yaml.safe_dump(shar_entries))                                              # bare list
    p, _ = attestation()
    att = json.loads(p.read_text())
    att["pack_index_sha256"] = _sha(index.read_bytes())
    att["split_manifest_hashes"]["dev"] = _sha((packed / "flat" / "dev.jsonl").read_bytes())
    p.write_text(json.dumps(att))

    class Pack:
        gate = dict(GATE, attestation_path=str(p))
        dev = str(packed / "flat" / "dev.jsonl")

        def check(self, **src):
            return check_gate(_data(None, self.gate, validation_manifest=self.dev, **src).gate, family="core")
    Pack.back, Pack.packed, Pack.att, Pack.index = back, packed, p, index
    return Pack()


def test_tarred_and_shar_sources_bind_through_the_pack_index(pack, monkeypatch, tmp_path):
    """Audit B1: only flat JSONL could ever pass the gate; input_cfg / tarred / shar_path were always refused."""
    monkeypatch.chdir(tmp_path)                                        # paths in the YAML are relative to the YAML, not to the cwd
    assert pack.check(input_cfg=str(pack.back / "input_cfg.nemo_tar.yaml")).verified          # wrapped (old) shape
    assert pack.check(input_cfg=str(pack.back / "input_cfg.shar.yaml")).verified              # bare list
    hi = pack.packed / "nemo_tar/train/hi/native/src-0001"
    assert pack.check(tarred={"manifest_filepath": str(hi / "sharded_manifests/manifest__OP_0..1_CL_.json"),
                              "tarred_audio_filepaths": str(hi / "audio_{0..1}.tar")}).verified
    assert pack.check(shar_path=[str(pack.packed / "shar/train/hi/native/src-0001"),
                                 str(pack.packed / "shar/train/ta/native/src-0001")]).verified


def test_packed_source_refusals(pack, tmp_path):
    import json
    hi = pack.packed / "nemo_tar/train/hi/native/src-0001"
    tar = lambda d, hi_=1: {"manifest_filepath": str(d / f"sharded_manifests/manifest__OP_0..{hi_}_CL_.json"),   # noqa: E731
                            "tarred_audio_filepaths": str(d / f"audio__OP_0..{hi_}_CL_.tar")}
    with pytest.raises(GateError, match=r"must read exactly shards 0\.\.1"):                 # a subset of the family
        pack.check(tarred=tar(hi, 0))
    with pytest.raises(GateError, match="is a 'dev' family of the pack, but it is configured as the train source"):
        pack.check(tarred=tar(pack.packed / "nemo_tar/dev/hi/native/src-0001", 0))
    with pytest.raises(GateError, match="is a 'dev' family"):
        pack.check(shar_path=str(pack.packed / "shar/dev/hi/native/src-0001"))
    with pytest.raises(GateError, match="not inside an itdb pack"):
        pack.check(shar_path=str(tmp_path))
    with pytest.raises(GateError, match="data.input_cfg file not found"):
        pack.check(input_cfg=str(tmp_path / "nope.yaml"))
    bad = tmp_path / "bad.yaml"
    bad.write_text("metadata: {a: 1}\n")
    with pytest.raises(GateError, match="must be a non-empty YAML list"):
        pack.check(input_cfg=str(bad))
    stray = pack.packed / "shar/train/hi/native/src-0001/cuts.000009.jsonl.gz"                # left over from an earlier split
    stray.write_bytes(b"x")
    with pytest.raises(GateError, match="shard files that are not in the attested pack index"):
        pack.check(shar_path=str(stray.parent))
    stray.unlink()
    cuts = stray.parent / "cuts.000000.jsonl.gz"
    orig = cuts.read_bytes()
    cuts.write_bytes(b"tampered")
    with pytest.raises(GateError, match="cuts.000000.jsonl.gz is missing or differs"):
        pack.check(shar_path=str(stray.parent))
    cuts.write_bytes(orig)
    m0 = hi / "sharded_manifests/manifest_0.json"
    m0.write_bytes(m0.read_bytes() + b'{"extra": 1}\n')                                      # rows added after QA
    with pytest.raises(GateError, match="sharded manifests .* differ from the attested pack index"):
        pack.check(tarred=tar(hi))
    (hi / "audio_1.tar").unlink()
    with pytest.raises(GateError, match="shard file.s. not found"):
        pack.check(tarred=tar(hi))
    ta = pack.packed / "nemo_tar/train/ta/native/src-0001"
    assert pack.check(tarred=tar(ta, 0)).verified
    idx = json.loads(pack.index.read_text())                                                  # the index itself edited after QA
    idx["families"]["train/ta/native/src-0001"]["split"] = "train "
    pack.index.write_text(json.dumps(idx, sort_keys=True))
    with pytest.raises(GateError, match="is not the pack index this attestation was issued for"):
        pack.check(tarred=tar(ta, 0))
    att = json.loads(pack.att.read_text())
    del att["pack_index_sha256"]
    pack.att.write_text(json.dumps(att))
    with pytest.raises(GateError, match="carries no pack_index_sha256"):
        pack.check(tarred=tar(ta, 0))


def test_an_attestation_without_pack_index_hash_is_reported_once_for_many_sources(pack):
    """An attestation from an older builder cannot bind any packed source; the two-source input_cfg used to repeat the
    same reason once per source."""
    att = json.loads(pack.att.read_text())
    del att["pack_index_sha256"]
    pack.att.write_text(json.dumps(att))
    with pytest.raises(GateError) as e:
        pack.check(input_cfg=str(pack.back / "input_cfg.nemo_tar.yaml"))
    assert str(e.value).count("carries no pack_index_sha256") == 1


def test_input_cfg_is_handed_to_nemo_as_an_absolute_inline_list(pack, make_cfg, monkeypatch, tmp_path):
    """NeMo reads an input_cfg path as a bare list and resolves relative paths against the cwd: the wrapped file with
    YAML-relative paths written by itdb would fail at dataloader construction."""
    from indic_transcribe_finetune.config.resolve import compute_model_overrides
    from indic_transcribe_finetune.data.gate import expand_shards, load_input_cfg
    monkeypatch.chdir(tmp_path)
    for name, key in (("input_cfg.nemo_tar.yaml", "tarred_audio_filepaths"), ("input_cfg.shar.yaml", "shar_path")):
        cfg = make_cfg(sets=["data.manifest_filepath=null", f"data.input_cfg={pack.back / name}"])
        ic = compute_model_overrides(cfg)["train_ds"]["input_cfg"]
        assert isinstance(ic, list) and len(ic) == 2 and ic == load_input_cfg(pack.back / name)
        for e in ic:
            assert e[key].startswith(str(pack.packed)) and e["weight"] == 0.5 and e["tags"]["lang"] in ("hi", "ta")
            assert all(__import__("pathlib").Path(f).exists() for f in expand_shards(e[key]))
    assert expand_shards("a/audio__OP_0..2_CL_.tar") == ["a/audio_0.tar", "a/audio_1.tar", "a/audio_2.tar"]
    assert expand_shards("a/audio_{3..4}.tar") == ["a/audio_3.tar", "a/audio_4.tar"] and expand_shards("x.tar") == ["x.tar"]


def test_emitted_input_cfg_is_bound_when_the_pack_index_records_it(pack, tmp_path):
    """Packs written by newer itdb versions list the sha256 of their input_cfg files in the attested index."""
    import json
    y = pack.back / "input_cfg.shar.yaml"
    idx = json.loads(pack.index.read_text())
    idx["input_cfg"] = {"shar": {"file": "input_cfg.shar.yaml", "sha256": _sha(y.read_bytes()), "split": "train", "location": "parent"}}
    pack.index.write_text(json.dumps(idx, sort_keys=True))
    att = json.loads(pack.att.read_text())
    att["pack_index_sha256"] = _sha(pack.index.read_bytes())
    pack.att.write_text(json.dumps(att))
    assert pack.check(input_cfg=str(y)).verified
    edited = y.read_text().replace("weight: 0.5", "weight: 0.9", 1)
    mine = pack.back / "my_mix.yaml"                                    # a deliberate change under another name is the user's mix
    mine.write_text(edited)
    assert pack.check(input_cfg=str(mine)).verified
    y.write_text(edited)                                                 # the emitted file itself edited after QA
    with pytest.raises(GateError, match="differs from the shar input_cfg recorded in the attested pack index"):
        pack.check(input_cfg=str(y))


@pytest.mark.parametrize("entry", [
    {"type": "lhotse", "cuts_path": "/elsewhere/cuts.jsonl.gz", "manifest_filepath": "TRAIN"},   # NeMo reads cuts_path
    {"type": "nemo", "manifest_filepath": "/elsewhere/other.jsonl", "shar_path": "SHAR"},         # NeMo reads manifest_filepath
    {"type": "lhotse", "cuts_path": "/elsewhere/cuts.jsonl.gz"},
    {"type": "parquet", "manifest_filepath": "TRAIN"},
    {"manifest_filepath": "TRAIN"}])
def test_input_cfg_entry_binds_what_nemo_reads_for_its_type(tmp_path, entry):
    """The gate classified entries by key while NeMo dispatches by `type`: an attested key next to the key NeMo actually
    reads for that type passed the gate."""
    import hashlib
    from omegaconf import OmegaConf
    from indic_transcribe_finetune.data.gate import verify_source_binding
    train, dev = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    train.write_text('{"a": 1}\n')
    dev.write_text('{"b": 2}\n')
    att = {"split_manifest_hashes": {"train": hashlib.sha256(train.read_bytes()).hexdigest(),
                                     "dev": hashlib.sha256(dev.read_bytes()).hexdigest()}}
    e = {k: (str(train) if v == "TRAIN" else str(tmp_path) if v == "SHAR" else v) for k, v in entry.items()}
    reasons = verify_source_binding(att, OmegaConf.create({"input_cfg": [e], "validation_manifest": str(dev), "tarred": {}}))
    assert reasons and any("cannot be bound" in r for r in reasons), reasons
    ok = verify_source_binding(att, OmegaConf.create({"input_cfg": [{"type": "nemo", "manifest_filepath": str(train)}],
                                                     "validation_manifest": str(dev), "tarred": {}}))
    assert ok == []                                                     # control: the plain flat entry still binds
