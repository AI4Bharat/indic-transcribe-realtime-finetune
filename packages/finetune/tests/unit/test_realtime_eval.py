"""Realtime evaluation, emission delay, certification, export/licence closure, parity plumbing, CLI (no NeMo)."""
import json
import sys
import types

import pytest

from indic_transcribe_finetune import cli
from indic_transcribe_finetune.errors import ConfigError, ItfError
from indic_transcribe_finetune.export import provenance as prov
from indic_transcribe_finetune.guards.forgetting import ForgettingConfig
from indic_transcribe_finetune.realtime import certify as C, emission as E, evaluate as EV, registry as R

from rt_helpers import make_rt_nemo

WORDS = {"hi": "एक दो तीन चार", "ta": "ஒன்று இரண்டு மூன்று நான்கு"}


def manifest(tmp_path, n=6, langs=("hi", "ta"), dur=12.0):
    p = tmp_path / "eval.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for l in langs:
            for i in range(n):
                f.write(json.dumps({"id": f"{l}{i}", "audio_filepath": f"{l}{i}.wav", "duration": dur, "target_lang": l,
                                    "text": WORDS[l]}, ensure_ascii=False) + "\n")
    return p


def fake_decode(err_at=(), delay=0, calls=None):
    """Both heads from one call. RNNT is perfect except in languages/lookaheads listed in ``err_at``; CTC drops a word."""
    def fn(rows, k):
        if calls is not None:
            calls.append((len(rows), k))
        out = {"rnnt": [], "ctc": []}
        for r in rows:
            ref = r["reference"].split()
            hyp = ref[:-1] if (r["lang"], k) in err_at else ref
            out["rnnt"].append({"text": " ".join(hyp), "token_ids": list(range(len(hyp))),
                                "emit_steps": [i + delay for i in range(len(hyp))], "n_steps": len(ref) + delay + 1})
            out["ctc"].append({"text": " ".join(ref[1:]), "token_ids": list(range(len(ref) - 1)),
                               "emit_steps": [i + delay for i in range(len(ref) - 1)], "n_steps": len(ref) + delay + 1})
        return out
    return fn


def run_eval(tmp_path, name, **kw):
    out = tmp_path / name
    kw.setdefault("concat_fn", lambda group, path: path.write_bytes(b""))
    rep = EV.evaluate("model.nemo", str(manifest(tmp_path)), str(out), **kw)
    rows = [json.loads(x) for x in (out / "utterances.jsonl").read_text(encoding="utf-8").splitlines()]
    return rep, rows


def test_eval_cells_are_language_x_decoder_x_lookahead_from_one_pass_per_lookahead(tmp_path):
    calls = []
    rep, rows = run_eval(tmp_path, "o", decode_fn=fake_decode(err_at={("ta", 0)}, calls=calls))
    assert rep["lookaheads"] == [47, 7, 0] and rep["decoders"] == ["rnnt", "ctc"]
    assert [c for c in calls if c[0] == 12] == [(12, 47), (12, 7), (12, 0)]            # one pass per lookahead, not per decoder
    assert set(rep["aggregate"]["cells"]) == {f"{l}|{d}-k{k}" for l in ("hi", "ta") for d in ("rnnt", "ctc") for k in (47, 7, 0)}
    assert rep["aggregate"]["cells"]["ta|rnnt-k0"]["norm"]["wer"] == pytest.approx(0.25)
    assert rep["aggregate"]["cells"]["ta|rnnt-k47"]["norm"]["wer"] == 0 and rep["aggregate"]["cells"]["hi|ctc-k7"]["norm"]["wer"] == pytest.approx(0.25)
    assert rep["conditions"]["rnnt-k0"]["macro"]["norm_wer"] == pytest.approx(0.125) and rep["conditions"]["rnnt-k0"]["chunk_ms"] == 80
    assert rep["ctc_minus_rnnt_wer"] == {"47": pytest.approx(0.25), "7": pytest.approx(0.25), "0": pytest.approx(0.125)}
    assert len(rows) == 12 * 6 and len({r["id"] for r in rows}) == len(rows) and rows[0]["utt_id"] == "hi0"
    assert any("says nothing about" in w for w in rep["warnings"]) and any("lookaheads evaluated" in w for w in rep["warnings"])
    md = (tmp_path / "o" / "eval_report.md").read_text(encoding="utf-8")
    assert "| rnnt | 0 | 80 |" in md and "Steady state" in md and "streaming" in md


def test_eval_options(tmp_path):
    rep, rows = run_eval(tmp_path, "a", decode_fn=fake_decode(), all_lookaheads=True, decoders=["rnnt"], languages=["hi"],
                         long_stream_sec=0)
    assert rep["lookaheads"] == list(R.LOOKAHEADS) and rep["languages"] == ["hi"] and len(rows) == 6 * 7 and "steady_state" not in rep
    assert not any("lookaheads evaluated" in w for w in rep["warnings"])
    with pytest.raises(ConfigError):
        run_eval(tmp_path, "b", decode_fn=fake_decode(), lookaheads=[5])
    with pytest.raises(ValueError, match="no rows"):
        run_eval(tmp_path, "c", decode_fn=fake_decode(), languages=["bn"])


def test_steady_state_groups_and_delta(tmp_path):
    rows = [{"id": f"hi{i}", "lang": "hi", "duration": 25.0} for i in range(5)] + [{"id": "ta0", "lang": "ta", "duration": 30.0}]
    groups = EV.plan_long_streams(rows, 60.0)
    assert [[r["id"] for r in g] for g in groups] == [["hi0", "hi1", "hi2"]]            # remainder and short language dropped
    written = []
    rep, _ = run_eval(tmp_path, "s", decode_fn=fake_decode(), concat_fn=lambda g, p: written.append((len(g), p.name)))
    ss = rep["steady_state"]
    assert ss["n_streams"] == 2 and ss["n_utterances"] == 10 and ss["lookaheads"] == [47, 0] and len(written) == 2
    assert ss["conditions"]["rnnt-k0"] == {"long_stream_wer": 0.0, "per_utterance_wer": 0.0, "delta": 0.0}
    assert ss["conditions"]["ctc-k47"]["delta"] == pytest.approx(1 / 20 - 1 / 4)       # fake CTC drops one word per decode call
    rep, _ = run_eval(tmp_path, "t", decode_fn=fake_decode(), long_stream_sec=600)
    assert rep["steady_state"]["n_streams"] == 0 and any("unmeasured" in w for w in rep["warnings"])


def test_unk_symbol_rate_has_its_null():
    u = EV.unk_rate([{"hypothesis": "a ⁇ b", "reference": "a b"}, {"hypothesis": "a", "reference": "a"}])
    assert u == {"rate": 0.5, "null": 0.0, "reference_rate": 0.0, "n_rows": 2}


# ---------------------------------------------------------------- emission delay
def test_emission_shift_is_zero_against_itself_and_sees_a_delay():
    assert E.token_shifts([1, 2, 3], [0, 1, 2], [1, 2, 3], [0, 1, 2]) == [0, 0, 0]
    assert E.token_shifts([1, 2, 3, 4], [0, 1, 2, 3], [1, 9, 3, 4], [2, 3, 4, 5]) == [2, 2, 2]     # substituted token not matched
    assert E.token_shifts([], [], [1], [0]) == [] and E.token_shifts([1], [0, 1], [1], [0]) == []


def test_emission_gate(tmp_path):
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    same = E.emission_gate(base, base)
    assert same["state"] == "pass" and all(s["median_ms"] == 0 and s["p90_ms"] == 0 for s in same["conditions"].values())
    _, late = run_eval(tmp_path, "l", decode_fn=fake_decode(delay=2), long_stream_sec=0)
    g = E.emission_gate(base, late)
    assert g["state"] == "fail" and g["conditions"]["rnnt-k0"]["median_ms"] == 160 and g["conditions"]["rnnt-k47"]["median_ms"] == 2 * 3840
    assert all("k0" in r for r in g["reasons"]) and len(g["reasons"]) == 2            # gated at the smallest lookahead only
    _, one = run_eval(tmp_path, "o", decode_fn=fake_decode(delay=1), long_stream_sec=0)
    assert E.emission_gate(base, one)["state"] == "pass"                                # one 80 ms frame is inside the tolerance
    stripped = [{**r, "emit_steps": None} for r in base]
    assert E.emission_gate(stripped, stripped)["state"] == "insufficient_evidence"


# ---------------------------------------------------------------- certification
def fc(**kw):
    return ForgettingConfig(target_langs=("hi",), min_utterances_per_cell=5, min_minutes_per_cell=1.0, bootstrap_iters=200,
                            target_min_relative_improvement=-1.0, **kw)


def long_rows(tmp_path, name):
    return [json.loads(x) for x in (tmp_path / name / EV.LONG_STREAM_ROWS).read_text(encoding="utf-8").splitlines()]


def test_certify_other_languages_need_proof_or_evaluation(tmp_path):
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode())
    L = long_rows(tmp_path, "b")
    res = C.certify(base, base, fc())
    assert res["other_languages"]["state"] == "insufficient_evidence" and res["gates"]["forgetting"]["state"] == "insufficient_evidence"
    assert any("uncertified" in r for r in res["gates"]["forgetting"]["reasons"])
    assert set(res["cells"]) >= {f"hi|{m}" for m in res["conditions"]} and res["emission"]["state"] == "pass"
    no_long = C.certify(base, base, fc(), equality_proof={"state": "pass", "reasons": []})
    assert no_long["long_streams"]["state"] == "insufficient_evidence" and no_long["gates"]["forgetting"]["state"] == "insufficient_evidence"
    ok = C.certify(base, base, fc(), equality_proof={"state": "pass", "reasons": []}, base_long=L, ft_long=L)
    assert ok["long_streams"]["state"] == "pass" and all(c["delta_pp"] == 0 for c in ok["long_streams"]["conditions"].values())
    assert ok["other_languages"]["method"].startswith("logits equality") and ok["gates"]["forgetting"]["state"] == "pass"
    assert ok["gates"]["flex_modes"]["state"] == "not_applicable"
    bad = C.certify(base, base, fc(), equality_proof={"state": "fail", "reasons": ["3 languages differ"]})
    assert bad["gates"]["forgetting"]["state"] == "fail" and "3 languages differ" in bad["gates"]["forgetting"]["reasons"]
    allreq = C.certify(base, base, fc(), all_languages=True)
    assert allreq["cells"]["bn|rnnt-k47"]["state"] == "insufficient_evidence" and allreq["gates"]["forgetting"]["state"] == "insufficient_evidence"
    with pytest.raises(ConfigError, match="target language"):
        C.certify(base, base, ForgettingConfig())


def test_certify_detects_regression_delay_and_lookahead_coverage(tmp_path):
    proof = {"state": "pass", "reasons": []}
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    _, worse = run_eval(tmp_path, "w", decode_fn=fake_decode(err_at={("hi", 0)}), long_stream_sec=0)
    res = C.certify(base, worse, fc(), equality_proof=proof)
    assert res["cells"]["hi|rnnt-k0"]["state"] == "fail" and res["cells"]["hi|rnnt-k47"]["state"] == "pass"
    assert res["gates"]["forgetting"]["state"] == "fail"
    _, late = run_eval(tmp_path, "l", decode_fn=fake_decode(delay=3), long_stream_sec=0)
    res = C.certify(base, late, fc(), equality_proof=proof)
    assert res["emission"]["state"] == "fail" and res["gates"]["forgetting"]["state"] == "fail"
    res = C.certify(base, base, fc(), equality_proof=proof, lookahead_specialised=True)
    assert res["lookahead_coverage"]["state"] == "insufficient_evidence" and res["gates"]["forgetting"]["state"] == "insufficient_evidence"
    _, full = run_eval(tmp_path, "f", decode_fn=fake_decode(), all_lookaheads=True)
    L = long_rows(tmp_path, "f")
    assert C.certify(full, full, fc(), equality_proof=proof, lookahead_specialised=True, base_long=L,
                     ft_long=L)["gates"]["forgetting"]["state"] == "pass"


def test_certify_long_stream_gate_compares_fine_tuned_with_base_on_the_same_streams(tmp_path):
    proof = {"state": "pass", "reasons": []}
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode())
    good = fake_decode()

    def breaks_on_long_input(rows, k):        # identical on single utterances, drops half the words on long streams
        out = good(rows, k)
        for dec in out:
            for r, h in zip(rows, out[dec]):
                if r["id"].startswith("long"):
                    h["text"] = " ".join(h["text"].split()[::2])
        return out
    _, ft = run_eval(tmp_path, "f", decode_fn=breaks_on_long_input)
    bl, fl = long_rows(tmp_path, "b"), long_rows(tmp_path, "f")
    assert {r["mode"] for r in bl} == {"rnnt-k47", "rnnt-k0", "ctc-k47", "ctc-k0"} and len({r["utt_id"] for r in bl}) == 2
    res = C.certify(base, ft, fc(), equality_proof=proof, base_long=bl, ft_long=fl)
    assert all(res["cells"][c]["state"] == "pass" for c in res["cells"] if c.startswith("hi|"))     # per-utterance: identical
    assert res["long_streams"]["state"] == "fail" and res["gates"]["forgetting"]["state"] == "fail"
    assert any("long-stream WER" in r for r in res["gates"]["forgetting"]["reasons"])
    other = [{**r, "utt_id": "x" + r["utt_id"]} for r in fl]
    assert C.long_stream_gate(bl, other, fc())["state"] == "insufficient_evidence"        # not the same streams


def test_equality_report_logic():
    from indic_transcribe_finetune.realtime.equality import GATE, equality_report

    def probe_factory(changed):
        def probe(base, ft, clips, langs, lookaheads, streaming):
            return {l: {"identical": l not in changed, "checks": {"encoder@k0": l not in changed}} for l in langs}
        return probe
    rep = equality_report(None, None, [{"audio_filepath": "a.wav"}], ["hi"], probe=probe_factory({"hi"}))
    assert rep[GATE] == {"state": "pass", "reasons": []} and len(rep["other_languages"]) == 26 and rep["warnings"] == []
    rep = equality_report(None, None, [{"audio_filepath": "a.wav"}], ["hi"], probe=probe_factory({"hi", "ta", "en"}))
    assert rep[GATE]["state"] == "fail" and "2 of 26" in rep[GATE]["reasons"][0] and "encoder@k0" in rep[GATE]["reasons"][0]
    rep = equality_report(None, None, [{"audio_filepath": "a.wav"}], ["hi"], probe=probe_factory(set()))
    assert rep[GATE]["state"] == "pass" and "changed nothing" in rep["warnings"][0]
    with pytest.raises(ValueError):
        equality_report(None, None, [], ["hi"], probe=probe_factory(set()))


# ---------------------------------------------------------------- export, licences, rows
def test_realtime_licence_closure_is_the_indic_open_model_license_plus_openmdw(tmp_path):
    shipped = prov.PACKAGED_LICENSE_DIR / "OPENMDW_1.1.txt"
    assert prov.sha256_bytes(shipped.read_bytes()) in prov.REALTIME_APPROVED_LICENSE_SHA256["OPENMDW_1.1.txt"]
    assert shipped.read_text().startswith("OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)")
    # the weights licence is the Core/Flex one, same pinned text
    assert prov.REALTIME_APPROVED_LICENSE_SHA256["INDIC_OPEN_MODEL_LICENSE.txt"] == prov.APPROVED_LICENSE_SHA256["INDIC_OPEN_MODEL_LICENSE.txt"]
    rec = prov.copy_licenses(prov.PACKAGED_LICENSE_DIR, tmp_path / "a", family="realtime")      # the packaged texts close it
    assert rec["closure"] == "complete" and sorted(rec["files"]) == sorted(prov.REALTIME_REQUIRED_LICENSES)
    assert "NVIDIA_CC_BY_4.0.txt" not in rec["files"]
    notice = (tmp_path / "a" / "NOTICE").read_text()
    assert "OpenMDW-1.1" in notice and "nemotron-3.5-asr-streaming-0.6b" in notice and "canary" not in notice.lower()
    assert "Indic Open Model License" in notice
    only_ioml = tmp_path / "ioml"
    only_ioml.mkdir()
    (only_ioml / "INDIC_OPEN_MODEL_LICENSE.txt").write_bytes((prov.PACKAGED_LICENSE_DIR / "INDIC_OPEN_MODEL_LICENSE.txt").read_bytes())
    rec = prov.copy_licenses(only_ioml, tmp_path / "b", family="realtime")       # OpenMDW comes from the packaged fallback
    assert rec["closure"] == "complete"
    assert (tmp_path / "b" / "LICENSES" / "OPENMDW_1.1.txt").read_bytes() == shipped.read_bytes()
    with pytest.raises(prov.LicenseClosureError):                  # the weights licence is never filled in silently
        prov.copy_licenses(tmp_path / "empty", tmp_path / "c", family="realtime")
    rec = prov.copy_licenses(tmp_path / "empty", tmp_path / "c", allow_missing=True, family="realtime")
    assert rec["closure"] == "incomplete" and rec["missing"] == ["INDIC_OPEN_MODEL_LICENSE.txt"]
    lic = tmp_path / "lic"
    lic.mkdir()
    for n in prov.REALTIME_REQUIRED_LICENSES:
        (lic / n).write_text("text " + n)
    rec = prov.copy_licenses(lic, tmp_path / "d", allow_missing=True, family="realtime")
    assert rec["unapproved"] == list(prov.REALTIME_REQUIRED_LICENSES) and rec["closure"] == "incomplete"
    assert "canary" in (prov.copy_licenses(None, tmp_path / "e", allow_missing=True) and (tmp_path / "e" / "NOTICE").read_text()).lower()


def test_realtime_exports(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from indic_transcribe_finetune.export.api import export_model
    from indic_transcribe_finetune.realtime import rows as RW
    base = make_rt_nemo(tmp_path / "rt.nemo")
    g = torch.Generator().manual_seed(0)
    full = {n: torch.randn(6913, *s, generator=g) for n, s in zip(RW.state_names(), [(3,), (), (3, 1), (), (3,)])}
    state = {**full, "encoder.layers.0.itf_adapters.adapter_layer.up.weight": torch.ones(2, 2), "encoder.x": torch.zeros(1)}
    for (attr, names), pre in zip(RW.FULL_VOCAB_LAYERS, RW.FULL_VOCAB_PARAM_PREFIXES):
        for n in names:
            state[f"{attr}.{n}"] = state[pre + n]
    assert RW.alias_problems(state) == []
    spec = {"dim": 2, "norm": "pre", "dropout": 0.0, "locations": ["encoder"], "gate_languages": ["hi", "ta"]}
    with pytest.raises(ItfError, match="safetensors export is not available"):
        export_model("safetensors", base, "x", tmp_path / "s", family="realtime", state=state)
    p = export_model("adapter", base, "x", tmp_path / "ad", family="realtime", state=state, adapter_cfg=spec, allow_missing_licenses=True)
    assert p["status"] == "UNVERIFIED"
    cfg = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    assert cfg["gate_languages"] == ["hi", "ta"] and cfg["target_rows"]["languages"] == ["hi", "ta"] and cfg["n_tensors"] == 1
    rows = load_file(str(tmp_path / "ad" / "target_rows.safetensors"))
    hi, ta = R.LANGUAGES.index("hi") * 256, R.LANGUAGES.index("ta") * 256
    assert set(rows) == set(RW.state_names()) and all(v.shape[0] == 512 for v in rows.values())
    w = "joint.joint_net.2.weight"
    assert torch.equal(rows[w][:256], full[w][hi:hi + 256]) and torch.equal(rows[w][256:], full[w][ta:ta + 256])
    assert "Realtime" in (tmp_path / "ad" / "README.md").read_text() and "target_rows.safetensors" in json.loads((tmp_path / "ad" / "hashes.json").read_text())

    class M:                                              # writing the rows back touches only the target languages' rows
        def reset_inference_language(self):
            pass
    m = M()
    for (attr, names), pre in zip(RW.FULL_VOCAB_LAYERS, RW.FULL_VOCAB_PARAM_PREFIXES):
        setattr(m, attr, types.SimpleNamespace(**{n: torch.zeros_like(full[pre + n]) for n in names}))
    RW.write_target_rows(m, rows, ["hi", "ta"])
    got = m._full_joint_out.weight
    assert torch.equal(got[hi:hi + 256], full[w][hi:hi + 256]) and float(got[:hi].abs().sum()) == 0 and float(got[6912].abs().sum()) == 0
    with pytest.raises(ValueError):
        RW.write_target_rows(m, {w: rows[w]}, ["hi", "ta"])
    broken = dict(state, **{"_full_joint_out.weight": state[w] + 1})
    assert RW.alias_problems(broken) == ["_full_joint_out.weight and joint.joint_net.2.weight differ"]
    with pytest.raises(ItfError, match="inconsistent"):
        export_model("adapter", base, "x", tmp_path / "bad", family="realtime", state=broken, adapter_cfg=spec, allow_missing_licenses=True)
    sliced = dict(state, **{w: state[w][:257], "_full_joint_out.weight": state[w][:257]})
    assert any("sliced" in x for x in RW.alias_problems(sliced))
    del broken["_full_joint_out.weight"]
    assert any("only one" in x for x in RW.alias_problems(broken))


def test_adapter_spec_of_a_gated_run_carries_the_gate():
    from indic_transcribe_finetune.export.api import _adapter_spec
    cfg = {"adapter": {"enabled": True, "dim": 8, "norm": "pre", "dropout": 0.1, "locations": ["encoder"]},
           "regime": {"name": "adapter_lang_gated"}, "data": {"languages": ["hi"]}}
    assert _adapter_spec(cfg)["gate_languages"] == ["hi"]
    cfg["regime"]["name"] = "adapter_linear"
    assert "gate_languages" not in _adapter_spec(cfg) and _adapter_spec({"adapter": {"enabled": False}}) is None


def test_parity_report_realtime_uses_both_decoders_modes_and_adapter_kind(tmp_path, monkeypatch):
    from indic_transcribe_finetune.export import parity as P
    from indic_transcribe_finetune.realtime import parity as RP
    base = make_rt_nemo(tmp_path / "rt.nemo")
    fx = tmp_path / "fx.jsonl"
    fx.write_text("\n".join(json.dumps({"id": f"f{i}", "audio_filepath": f"{i}.wav", "lang": R.LANGUAGES[i % 4]}) for i in range(20)))
    monkeypatch.setattr(P, "fingerprint_clean_process", lambda path, kind, family: P.fingerprint(path, kind, family))
    monkeypatch.setattr(P, "weights_inventory", lambda w: None)
    calls = []

    def dec(path, fixtures, precision, weights=None, adapter_spec=None, adapter_dir=None):
        calls.append({"path": path, "weights": weights, "adapter_dir": adapter_dir})
        return {f"f0|{d}|{m}|k{k}": {"token_ids": [1], "text": "x"} for d in R.DECODERS for m in RP.MODES for k in (47, 0)}
    rep = RP.parity_report(base, base, "nemo", fixtures=fx, source_weights=tmp_path / "w.ckpt", decoder=dec)
    assert rep["state"] == "pass" and rep["decode"] == {"decoders": ["rnnt", "ctc"], "modes": ["offline", "streaming"],
                                                         "lookaheads": [47, 0], "token_ids": "language-local",
                                                         "fixtures": 8, "identical_to_pre_export": True,
                                                         "differs_from_base": 0}
    assert calls[0]["weights"] and calls[1] == {"path": str(base), "weights": None, "adapter_dir": None}
    # the base-null decode (third call) is the untouched base; identical to the source here, so the report says so
    assert calls[2] == {"path": str(base), "weights": None, "adapter_dir": None} and len(calls) == 3
    assert any("null check" in r for r in rep["reasons"])
    flip = iter([{"a|rnnt|streaming|k0": {"token_ids": [1], "text": "x"}}, {"a|rnnt|streaming|k0": {"token_ids": [2], "text": "x"}}])
    rep = RP.parity_report(base, base, "nemo", fixtures=fx, source_weights=tmp_path / "w.ckpt", decoder=lambda *a, **k: next(flip),
                           base_null=False)
    assert rep["state"] == "fail" and any("token ids differ" in r for r in rep["reasons"])
    with pytest.raises(ValueError, match="fp32"):
        RP.parity_report(base, base, "nemo", precision="bf16")


# ---------------------------------------------------------------- compat + CLI
def test_overlay_capability_is_registered_and_probe_reports_absence():
    from indic_transcribe_finetune.compat import capabilities as cap, patches, realtime as rtc
    assert "multisoftmax_overlay" in patches.APPLIERS and rtc.FLAGS == ("multisoftmax_overlay",)
    res = cap.run_probes(("multisoftmax_overlay", "nope"))
    assert set(res) == {"multisoftmax_overlay", "nope"} and not res["nope"].ok
    if "indic_transcribe_rt_shim" not in sys.modules:
        assert not res["multisoftmax_overlay"].ok and "not importable" in res["multisoftmax_overlay"].detail
    assert set(cap.run_probes()) == set(cap.FLAGS)


def test_cli_realtime(tmp_path, capsys, monkeypatch):
    model = make_rt_nemo(tmp_path / "rt.nemo")
    common = ["--base", "realtime", "--regime", "adapter_lang_gated", "--preset", "quickstart_24gb",
              "--set", "run.name=r", "--set", f"run.output_dir={tmp_path / 'o'}", "--set", "data.manifest_filepath=t.json",
              "--set", "data.validation_manifest=d.json", "--set", "data.languages=[hi]"]
    assert cli.main(["resolve", *common]) == 0 and "adapter_lang_gated" in capsys.readouterr().out
    unpin = ["--set", "base_model.allow_unpinned=true", "--set", "base_model.sha256=null", "--set", "base_model.verify_tokenizer_lock=false",
             "--set", "data.gate.override_unverified=true"]
    assert cli.main(["train", *common, *unpin, "--model", str(model), "--dry-run"]) == 0
    assert (tmp_path / "o" / "r" / "run_state.json").is_file()
    from indic_transcribe_contracts import hub

    def no_access(*a, **k):
        raise hub.ModelFetchError("bodhan-ai/indic-transcribe-realtime not found", "not_found")
    monkeypatch.setattr(hub, "fetch_model", no_access)
    assert cli.main(["train", *common, *unpin, "--model", "realtime", "--dry-run"]) != 0
    err = capsys.readouterr().err
    assert "not public" in err and "--model /path/to/indic_transcribe_rt.nemo" in err
    assert cli.main(["train", *common, "--model", str(model), "--dry-run"]) == 1 and "sha256 mismatch" in capsys.readouterr().err
    assert cli._family_of(str(model)) == "realtime" and cli._family_of(str(tmp_path / "nope.nemo")) == cli.DEFAULT_FAMILY


def test_cli_certify_with_a_prepared_but_never_trained_run_dir(tmp_path, capsys):
    """A run directory whose run manifest was never written (run_state has contract_valid/contract_problems = null)
    must give run_manifest_valid = insufficient_evidence, not a crash."""
    model = make_rt_nemo(tmp_path / "rt.nemo")
    assert cli.main(["train", "--base", "realtime", "--regime", "adapter_lang_gated", "--preset", "quickstart_24gb",
                     "--set", "run.name=r", "--set", f"run.output_dir={tmp_path / 'o'}", "--set", "data.manifest_filepath=t.json",
                     "--set", "data.validation_manifest=d.json", "--set", "data.languages=[hi,ta]",
                     "--set", "base_model.allow_unpinned=true", "--set", "base_model.sha256=null",
                     "--set", "base_model.verify_tokenizer_lock=false", "--set", "data.gate.override_unverified=true",
                     "--model", str(model), "--dry-run"]) == 0
    run_dir = tmp_path / "o" / "r"
    assert json.loads((run_dir / "run_state.json").read_text()).get("contract_problems") is None
    run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    proof = tmp_path / "equality.json"
    proof.write_text(json.dumps({"schema": "itf.realtime-equality/v1",
                                 "other_languages_unchanged": {"state": "pass", "reasons": []}, "method": "x",
                                 "other_languages": {"bn": {"identical": True, "checks": {}}}}))
    rc = cli.main(["certify", "--family", "realtime", "--base-results", str(tmp_path / "b" / "utterances.jsonl"),
                   "--ft-results", str(tmp_path / "b" / "utterances.jsonl"), "--target-lang", "hi", "--target-lang", "ta",
                   "--run-dir", str(run_dir), "--gate-file", str(proof), "--min-utterances", "1", "--min-minutes", "0",
                   "--out", str(tmp_path / "cert")])
    assert rc == 2
    doc = json.loads((tmp_path / "cert" / "publish_state.json").read_text())
    assert doc["gates"]["run_manifest_valid"]["state"] == "insufficient_evidence"
    assert "never started" in doc["gates"]["run_manifest_valid"]["reasons"][0]


def test_redacted_literal_is_case_insensitive_and_gated(tmp_path):
    rows = [{"hypothesis": "मेरा नाम redacted है", "reference": "मेरा नाम राम है"}, {"hypothesis": "x", "reference": "x"},
            {"hypothesis": "REDACTED", "reference": "redacted"}, {"hypothesis": "ok", "reference": "ok"}]
    assert EV.redacted_rate(rows) == {"rate": 0.25, "null": 0.25, "n_rows": 4}
    proof = {"state": "pass", "reasons": []}
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    assert C.certify(base, base, fc(), equality_proof=proof)["redacted_literal"]["state"] == "pass"
    bad = [{**r, "hypothesis": r["hypothesis"] + " redacted"} if r["utt_id"] == "hi0" else r for r in base]
    res = C.certify(base, bad, fc(), equality_proof=proof)
    assert res["redacted_literal"]["state"] == "fail" and res["gates"]["safety"]["state"] == "fail"


def test_apostrophe_is_treated_the_same_in_references_and_hypotheses():
    from indic_transcribe_finetune.eval.metrics import score_row
    same = score_row({"reference": "ক'বলৈ ওলাইছোঁ", "hypothesis": "ক'বলৈ ওলাইছোঁ", "lang": "as"})
    assert same["raw"]["w_err"] == 0 and same["norm"]["w_err"] == 0
    dropped = score_row({"reference": "ক'বলৈ ওলাইছোঁ", "hypothesis": "কবলৈ ওলাইছোঁ", "lang": "as"})
    assert dropped["raw"]["w_err"] == 1 and dropped["norm"]["w_err"] == 0      # raw keeps it, normalised drops it on both sides


def test_gated_regime_is_certified_only_with_end_of_training_isolation_and_equality(tmp_path):
    _, base = run_eval(tmp_path, "b", decode_fn=fake_decode(), long_stream_sec=0)
    proof, iso = {"state": "pass", "reasons": []}, {"unchanged": True}
    g = lambda **kw: C.certify(base, base, fc(), regime="adapter_lang_gated", **kw)["other_languages"]      # noqa: E731
    assert g(equality_proof=proof, isolation=iso)["state"] == "pass"
    assert g(equality_proof=proof)["state"] == "insufficient_evidence"                 # no end-of-training record
    assert g(isolation=iso)["state"] == "insufficient_evidence"                        # no proof on the final model
    assert g(equality_proof=proof, isolation={"unchanged": False, "moved": ["joint.pred.weight"]})["state"] == "fail"
    assert g(equality_proof={"state": "fail", "reasons": ["x"]}, isolation=iso)["state"] == "fail"
