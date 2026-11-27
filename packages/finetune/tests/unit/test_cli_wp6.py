import json

import pytest

from indic_transcribe_finetune.cli import main
from indic_transcribe_finetune.eval.metrics import score_row


def _rows(path, err, langs=("hi",), err_langs=None):
    with open(path, "w", encoding="utf-8") as f:
        for lang in langs:
            for i in range(30):
                ref = "a b c d e f g h i j"
                hyp = ref.replace("a", "x") if (i < err and (err_langs is None or lang in err_langs)) else ref
                f.write(json.dumps({"id": f"{lang}-u{i}", "lang": lang, "mode": "native", "reference": ref,
                                    "hypothesis": hyp, "duration": 5.0}) + "\n")
        f.write(json.dumps({"id": "s", "lang": "hi", "mode": "native", "reference": "", "hypothesis": "",
                            "duration": 5.0, "is_silence": True}) + "\n")


def _certify(tmp_path, *extra, base=(0, ("hi", "ta")), ft=(0, ("hi", "ta")), err_langs=None, base_err_langs=None,
             models=None):
    """``models``: (base sha256, fine-tuned sha256) recorded in an eval_report.json next to each results file."""
    for d in ("eb", "ef"):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / "eval_report.json").unlink(missing_ok=True)
    _rows(tmp_path / "eb" / "utterances.jsonl", *base, err_langs=base_err_langs)
    _rows(tmp_path / "ef" / "utterances.jsonl", *ft, err_langs=err_langs)
    for d, sha in zip(("eb", "ef"), models or ()):
        (tmp_path / d / "eval_report.json").write_text(json.dumps({"model": {"path": "m.nemo", "sha256": sha}}))
    rc = main(["certify", "--base-results", str(tmp_path / "eb" / "utterances.jsonl"),
               "--ft-results", str(tmp_path / "ef" / "utterances.jsonl"),
               "--family", "core", "--min-utterances", "10", "--min-minutes", "0", "--out", str(tmp_path / "o"), *extra])
    return rc, json.loads((tmp_path / "o" / "publish_state.json").read_text()) if (tmp_path / "o" / "publish_state.json").is_file() else None


ALL_SUPPLIED = {g: {"state": "pass", "reasons": []} for g in (
    "licence_closure", "secret_path_scan", "benchmark_usage_declared", "exact_overlap_zero", "tokenizer_parity", "export_roundtrip")}


def _gate_file(tmp_path, doc, name="gates.json"):
    (tmp_path / name).write_text(json.dumps(doc))
    return str(tmp_path / name)


def test_certify_cli_never_passes_with_missing_gates(tmp_path, capsys):
    rc, doc = _certify(tmp_path)
    assert rc == 2 and doc["state"] == "insufficient_evidence" and not doc["publishable"]
    assert doc["gates"]["forgetting"]["state"] == "pass"
    assert doc["gates"]["tokenizer_parity"]["reasons"] == ["gate not evaluated"]
    assert (tmp_path / "o" / "forgetting.json").is_file()


def test_certify_cli_fails_on_regression(tmp_path):
    rc, doc = _certify(tmp_path, ft=(30, ("hi", "ta")))
    assert rc == 2 and doc["state"] == "fail"


def test_forgetting_needs_retained_language_evidence(tmp_path):
    """Only the fine-tuned language evaluated: every cell that could regress is absent, so 'pass' was the default outcome."""
    rc, doc = _certify(tmp_path, base=(0, ("hi",)), ft=(0, ("hi",)))
    g = doc["gates"]["forgetting"]
    assert g["state"] == "insufficient_evidence" and any("no retained-language evidence" in r for r in g["reasons"])
    rc, doc = _certify(tmp_path, "--target-lang", "hi", base=(30, ("hi",)), ft=(0, ("hi",)))    # hi improves, nothing else seen
    g = doc["gates"]["forgetting"]
    assert g["state"] == "insufficient_evidence" and any("only the target language(s) ['hi']" in r for r in g["reasons"])
    rc, doc = _certify(tmp_path, "--target-lang", "hi", base=(30, ("hi", "ta")), base_err_langs=("hi",))   # ta is retained
    assert doc["gates"]["forgetting"]["state"] == "pass"
    cov = json.loads((tmp_path / "o" / "forgetting.json").read_text())
    assert cov["coverage"]["retained_languages_evaluated"] == ["ta"] and "kn" in cov["coverage"]["languages_not_evaluated"]
    assert any("says nothing about them" in w for w in cov["warnings"])                      # the other 23 are named, not implied
    rc, doc = _certify(tmp_path, "--retained-lang", "ta", "--retained-lang", "kn")           # a required language is missing
    g = doc["gates"]["forgetting"]
    assert g["state"] == "insufficient_evidence" and any(r.startswith("kn|native: cell missing") for r in g["reasons"])
    rc, _ = _certify(tmp_path, "--retained-lang", "kan")
    assert rc == 1


def test_gate_file_supplies_missing_gates_but_never_overrides_computed_ones(tmp_path, capsys):
    rc, doc = _certify(tmp_path, "--gate-file", _gate_file(tmp_path, ALL_SUPPLIED))
    assert doc["gates"]["run_manifest_valid"]["state"] == "insufficient_evidence" and doc["state"] == "insufficient_evidence"
    src = doc["gates"]["secret_path_scan"]["source"]
    assert src["file"] == "gates.json" and len(src["sha256"]) == 64                          # which file said so is on record
    # a retained language regresses: forgetting fails, and a gate file claiming otherwise is refused outright
    for key in ("forgetting", "safety", "flex_modes", "run_manifest_valid"):
        rc, _ = _certify(tmp_path, "--gate-file", _gate_file(tmp_path, {**ALL_SUPPLIED, key: {"state": "pass", "reasons": []}}),
                         ft=(30, ("hi", "ta")), err_langs=("ta",))
        assert rc == 1 and "is computed by `itf certify`" in capsys.readouterr().err
    rc, doc = _certify(tmp_path, "--gate-file", _gate_file(tmp_path, ALL_SUPPLIED), ft=(30, ("hi", "ta")), err_langs=("ta",))
    assert rc == 2 and doc["state"] == "fail" and not doc["publishable"] and doc["gates"]["forgetting"]["state"] == "fail"


def test_gate_file_is_validated(tmp_path, capsys):
    cases = [({"license_closure": {"state": "pass"}}, "unknown gate 'license_closure'"),               # US spelling typo
             ({"schema": "itf.parity/v1", "state": "pass", "reasons": []}, "unknown gate 'schema'"),    # raw `itf parity` output
             ({"secret_path_scan": "pass"}, "must be an object with"),
             ({"secret_path_scan": {"reasons": []}}, "must be an object with"),
             ({"secret_path_scan": {"state": "ok"}}, "must be an object with"),
             ({"secret_path_scan": {"state": "pass", "reasons": "none"}}, "must be a list of strings"),
             ([], "non-empty JSON object")]
    for doc, msg in cases:
        rc, _ = _certify(tmp_path, "--gate-file", _gate_file(tmp_path, doc))
        assert rc == 1 and msg in capsys.readouterr().err, msg
    (tmp_path / "broken.json").write_text("{")
    assert _certify(tmp_path, "--gate-file", str(tmp_path / "broken.json"))[0] == 1
    assert _certify(tmp_path, "--gate-file", str(tmp_path / "absent.json"))[0] == 1
    # two files disagree: the worse state stands
    bad = _gate_file(tmp_path, {"secret_path_scan": {"state": "fail", "reasons": ["x.py:1 home_directory"]}}, "bad.json")
    for order in ((_gate_file(tmp_path, ALL_SUPPLIED), bad), (bad, _gate_file(tmp_path, ALL_SUPPLIED))):
        rc, doc = _certify(tmp_path, "--gate-file", order[0], "--gate-file", order[1])
        assert doc["gates"]["secret_path_scan"]["state"] == "fail" and doc["state"] == "fail"


def test_scan_and_parity_write_gate_files_certify_accepts(tmp_path, monkeypatch, capsys):
    from indic_transcribe_finetune.export import parity
    from indic_transcribe_finetune.guards.publish import load_gate_file
    exp = tmp_path / "export"
    (exp / "LICENSES").mkdir(parents=True)
    (exp / "LICENSES" / "A.txt").write_text("licence text")
    (exp / "NOTICE").write_text("notice")
    import hashlib
    (exp / "MODEL_PROVENANCE.json").write_text(json.dumps({"licences": {
        "closure": "complete", "missing": [], "unapproved": [], "files": {"A.txt": hashlib.sha256(b"licence text").hexdigest()}}}))
    assert main(["scan", str(exp), "--gate-out", str(tmp_path / "g_scan.json")]) == 0
    g = load_gate_file(tmp_path / "g_scan.json")
    assert g["secret_path_scan"]["state"] == "pass" and g["licence_closure"]["state"] == "pass"
    (exp / "LICENSES" / "A.txt").write_text("edited")
    (exp / "leak.txt").write_text("x = '/ho" + "me/alice/data/'\n")
    assert main(["scan", str(exp), "--gate-out", str(tmp_path / "g_scan.json")]) == 1
    g = load_gate_file(tmp_path / "g_scan.json")
    assert g["secret_path_scan"]["state"] == "fail" and g["licence_closure"]["state"] == "fail"
    (tmp_path / "plain").mkdir()                                                                # not an export: no licence gate
    main(["scan", str(tmp_path / "plain"), "--gate-out", str(tmp_path / "g_plain.json")])
    assert set(load_gate_file(tmp_path / "g_plain.json")) == {"secret_path_scan"}
    monkeypatch.setattr(parity, "parity_report", lambda *a, **k: {"schema": "itf.parity/v1", "state": "pass", "reasons": [], "kind": "nemo"})
    monkeypatch.setattr("indic_transcribe_finetune.cli._resolve", lambda s: s)
    assert main(["parity", "--source", "b.nemo", "--exported", "e.nemo", "--kind", "nemo", "--family", "core",
                 "--gate-out", str(tmp_path / "g_par.json")]) == 0
    assert {k: v["state"] for k, v in load_gate_file(tmp_path / "g_par.json").items()} == {"export_roundtrip": "pass", "tokenizer_parity": "pass"}
    rc, doc = _certify(tmp_path, "--gate-file", str(tmp_path / "g_par.json"), "--gate-file", str(tmp_path / "g_plain.json"))
    for g in ("export_roundtrip", "secret_path_scan"):         # accepted as files, but not tied to an export: never pass
        assert doc["gates"][g]["state"] == "insufficient_evidence" and "--export" in doc["gates"][g]["reasons"][-1]


def test_new_subcommands_registered(capsys):
    for sub in ("eval", "certify", "average", "export", "parity", "scan"):
        with pytest.raises(SystemExit) as e:
            main([sub, "--help"])
        assert e.value.code == 0


def test_gate_file_cannot_mark_a_gate_not_applicable(tmp_path, capsys):
    """Every supplied gate applies to every model; "not_applicable" was skipped by the publish state, so a file of them
    published as `pass` with licence, secret scan, overlap, tokenizer and export checks never run."""
    na = {g: {"state": "not_applicable", "reasons": []} for g in ALL_SUPPLIED}
    rc, _ = _certify(tmp_path, "--gate-file", _gate_file(tmp_path, na))
    assert rc == 1 and "must be an object with" in capsys.readouterr().err


def test_every_declared_target_language_needs_results(tmp_path):
    """--target-lang hi --target-lang kn with no kn rows: the improvement gate averaged hi alone and could pass."""
    rc, doc = _certify(tmp_path, "--target-lang", "hi", "--target-lang", "kn", base=(30, ("hi", "ta")), base_err_langs=("hi",))
    g = doc["gates"]["forgetting"]
    assert g["state"] == "insufficient_evidence" and any("target language(s) ['kn']" in r for r in g["reasons"])


def _run_dir(tmp_path, family="core", manifest=True):
    rd = tmp_path / "run"
    rd.mkdir()
    (rd / "run_state.json").write_text(json.dumps({"base_model_family": family, "resolved_config_sha256": "a" * 64,
                                                   "contract_valid": True, "contract_problems": [], "flags": []}))
    if manifest:
        (rd / "run_manifest.json").write_text(json.dumps({"resolved_config_sha256": "a" * 64}))
    return rd


def test_certify_checks_the_run_dir_as_it_is_now(tmp_path, capsys):
    """The family must match the run, and the run manifest is validated from disk, not from the verdict cached in
    run_state.json when it was written."""
    rc, _ = _certify(tmp_path, "--run-dir", str(_run_dir(tmp_path, family="flex")))
    assert rc == 1 and "fine-tuned the flex model" in capsys.readouterr().err
    for manifest in (False, True):        # deleted, or not a valid run manifest (cached contract_valid says True)
        rd = tmp_path / "x"
        rd.mkdir()
        rc, doc = _certify(rd, "--run-dir", str(_run_dir(rd, manifest=manifest)))
        assert doc["gates"]["run_manifest_valid"]["state"] == "fail", manifest
        import shutil
        shutil.rmtree(rd)


def _export_dir(tmp_path, run_id, name="export", base_sha="b" * 64, flags=()):
    """An export directory as `itf export --format nemo` writes it (provenance listing every file's sha256)."""
    from indic_transcribe_finetune.export import provenance as prov
    d = tmp_path / name
    (d / "LICENSES").mkdir(parents=True)
    (d / "model.nemo").write_bytes(name.encode() + b" weights")
    (d / "NOTICE").write_text("notice")
    prov.write_provenance(d, kind="nemo", base={"family": "core", "nemo_sha256": base_sha},
                          run={"run_id": run_id, "flags": list(flags)},
                          closure={"closure": "complete", "missing": [], "unapproved": [], "files": {}},
                          hashes=prov.hash_tree(d))
    return d


def _bound(tmp_path, status="PASS", flags=(), run_id="r" * 32):
    """Everything a certification needs, all tied to one run and one export: run dir (valid manifest, run_id), export,
    gate files naming the export (and the run, for the declarations) and eval reports of the export's model and base."""
    import importlib.resources as ir
    from indic_transcribe_finetune.export.provenance import export_subject
    from indic_transcribe_finetune.models.loader import sha256_file
    doc = json.loads((ir.files("indic_transcribe_contracts") / "examples" / "run_manifest.json").read_text())
    doc["model"]["family"], doc["output_modes"], doc["flex_modes_unverified"] = "core", ["native"], False
    doc["data"]["attestation_status"], doc["resolved_config_sha256"] = status, "a" * 64
    rd = tmp_path / "run"
    if not rd.is_dir():
        rd = _run_dir(tmp_path)
    (rd / "run_manifest.json").write_text(json.dumps(doc))
    st = json.loads((rd / "run_state.json").read_text())
    (rd / "run_state.json").write_text(json.dumps({**st, "flags": list(flags), "run_id": run_id}))
    exp = tmp_path / "export"
    if not exp.is_dir():
        exp = _export_dir(tmp_path, run_id)
    subj = export_subject(exp)
    tool = {g: ALL_SUPPLIED[g] for g in ("licence_closure", "secret_path_scan", "tokenizer_parity", "export_roundtrip")}
    decl = {g: ALL_SUPPLIED[g] for g in ("benchmark_usage_declared", "exact_overlap_zero")}
    args = ["--run-dir", str(rd), "--export", str(exp), "--target-lang", "hi", "--retained-lang", "ta",
            "--gate-file", _gate_file(tmp_path, {**tool, "subject": subj}, "g_tool.json"),
            "--gate-file", _gate_file(tmp_path, {**decl, "subject": {"run_id": run_id}}, "g_decl.json")]
    return args, dict(base_err_langs=("hi",), base=(15, ("hi", "ta")), models=("b" * 64, sha256_file(exp / "model.nemo")))


@pytest.mark.parametrize("status,flags", [("UNVERIFIED", ["data_gate_unverified"]), ("PASS", ["model_unverified"]),
                                          ("PASS", ["resume_external_unverified"])])
def test_certify_never_passes_a_run_with_unverified_inputs(tmp_path, status, flags):
    """data.gate.override_unverified (or an unpinned base model, or weights resumed from outside the run) stamps the run;
    such a run must never certify as pass, even with every other gate passing (docs/finetune/data.md)."""
    args, kw = _bound(tmp_path, status, flags)
    rc, out = _certify(tmp_path, *args, **kw)
    assert out["gates"]["run_manifest_valid"]["state"] == "fail" and out["state"] == "fail" and rc == 2
    args, kw = _bound(tmp_path)                                             # control: the same run, verified inputs
    rc, out = _certify(tmp_path, *args, **kw)
    assert out["gates"]["run_manifest_valid"]["state"] == "pass" and out["state"] == "pass" and rc == 0, out["reasons"]


def test_certify_refuses_evidence_about_another_run_or_export(tmp_path):
    """Gate files, evaluation results and the export were not tied to the run being certified: a parity gate file from
    another export, or results of another model, were accepted."""
    from indic_transcribe_finetune.export.provenance import export_subject

    def state(args, kw, gate):
        rc, out = _certify(tmp_path, *args, **kw)
        return out["gates"][gate]["state"], rc

    args, kw = _bound(tmp_path)
    assert state(args, kw, "export_roundtrip") == ("pass", 0)
    other = _export_dir(tmp_path, "r" * 32, name="other")                     # another export of the same run
    bad = _gate_file(tmp_path, {"export_roundtrip": ALL_SUPPLIED["export_roundtrip"], "subject": export_subject(other)}, "g_o.json")
    assert state(args + ["--gate-file", bad], kw, "export_roundtrip") == ("fail", 2)
    hand = _gate_file(tmp_path, {"tokenizer_parity": ALL_SUPPLIED["tokenizer_parity"]}, "g_hand.json")     # names nothing
    assert state(args + ["--gate-file", hand], kw, "tokenizer_parity") == ("insufficient_evidence", 2)
    decl = _gate_file(tmp_path, {"exact_overlap_zero": ALL_SUPPLIED["exact_overlap_zero"], "subject": {"run_id": "x" * 32}}, "g_d.json")
    assert state(args + ["--gate-file", decl], kw, "exact_overlap_zero") == ("fail", 2)
    assert state(args, {**kw, "models": (kw["models"][0], "c" * 64)}, "forgetting") == ("fail", 2)     # results of another model
    assert state(args, {**kw, "models": ("c" * 64, kw["models"][1])}, "forgetting") == ("fail", 2)     # base results of another base
    assert state(args, {**kw, "models": ()}, "forgetting") == ("insufficient_evidence", 2)             # results tied to nothing
    no_export = [a for k, a in enumerate(args) if a != "--export" and (k == 0 or args[k - 1] != "--export")]
    assert state(no_export, kw, "export_roundtrip") == ("insufficient_evidence", 2)
    st = json.loads((tmp_path / "run" / "run_state.json").read_text())
    (tmp_path / "run" / "run_state.json").write_text(json.dumps({**st, "run_id": "y" * 32}))   # export of another run
    assert state(args, kw, "run_manifest_valid") == ("fail", 2)
    (tmp_path / "run" / "run_state.json").write_text(json.dumps(st))
    (tmp_path / "export" / "model.nemo").write_bytes(b"swapped weights")                     # export edited afterwards
    assert state(args, kw, "export_roundtrip") == ("fail", 2)


def test_scan_and_parity_gate_files_name_the_export(tmp_path, monkeypatch):
    from indic_transcribe_finetune.export import parity
    from indic_transcribe_finetune.export.provenance import export_subject
    from indic_transcribe_finetune.guards.publish import load_gate_file
    exp = _export_dir(tmp_path, "r" * 32)
    assert main(["scan", str(exp), "--gate-out", str(tmp_path / "s.json")]) == 0
    monkeypatch.setattr(parity, "parity_report", lambda *a, **k: {"schema": "itf.parity/v1", "state": "pass", "reasons": [], "kind": "nemo"})
    monkeypatch.setattr("indic_transcribe_finetune.cli._resolve", lambda s: s)
    assert main(["parity", "--source", "b.nemo", "--exported", str(exp / "model.nemo"), "--kind", "nemo", "--family", "core",
                 "--gate-out", str(tmp_path / "p.json")]) == 0
    for f in ("s.json", "p.json"):
        for g in load_gate_file(tmp_path / f).values():
            assert g["source"]["subject"] == export_subject(exp) and g["source"]["subject"]["run_id"] == "r" * 32
