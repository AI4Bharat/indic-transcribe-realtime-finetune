import json
import math

import pytest

from indic_transcribe_finetune.eval.metrics import aggregate, best_reference, count_pair, edit_counts, score_row
from indic_transcribe_finetune.eval.normalize import normalize
from indic_transcribe_finetune.eval.run import build_report, evaluate
from indic_transcribe_finetune.eval.safety import safety_metrics
from indic_transcribe_finetune.eval.transcribe import prompt_entry, read_manifest, row_mode
from indic_transcribe_finetune.errors import ConfigError


def row(i, lang, mode, ref, hyp, dur=5.0, **kw):
    return score_row({"id": i, "lang": lang, "mode": mode, "reference": ref, "hypothesis": hyp,
                      "duration": dur, **kw})


def test_normalize_rules():
    assert normalize("Hello, World!  It's OK.") == "hello world its ok"
    assert normalize("नमस्ते। दुनिया॥") == "नमस्ते दुनिया"
    assert normalize("á".replace("a", "e")) == "é"             # NFC
    assert normalize("<|hi|> text") == "text"
    assert normalize(None) == "" and normalize("   ") == ""


def test_normalize_keeps_marks_digits_and_zwj():
    ks = "كٲشُر"   # Kashmiri-style marks survive
    assert normalize(ks, "ks") == ks
    assert normalize("5 बजे", "hi", "itn") == "5 बजे"                     # digits untouched
    assert normalize("क‍ष") == "क‍ष"


def test_normalize_casefolds_latin_only():
    assert normalize("ΣΑΣ Hello") == "ΣΑΣ hello"


def test_edit_counts_sdi():
    assert edit_counts(list("abc"), list("abc"))[0] == 0
    e, s, d, i = edit_counts("a b c".split(), "a x c d".split())
    assert (e, s, d, i) == (2, 1, 0, 1)
    assert edit_counts(["a"], [])[2] == 1 and edit_counts([], ["a", "b"])[3] == 2


def test_count_pair_and_multi_reference():
    c = count_pair("a b c d", "a b x d")
    assert c.ref_words == 4 and c.w_err == 1 and c.wer == 0.25
    ref, c2 = best_reference(["a b c d", "a b x d"], "a b x d")
    assert ref == "a b x d" and c2.w_err == 0
    r = row("1", "hi", "native", "a b c d", "a b x d", references=["a b x d"])
    assert r["raw"]["w_err"] == 0 and r["norm"]["w_err"] == 0


def test_raw_vs_norm_differ():
    r = row("1", "en", "native", "Hello, world.", "hello world")
    assert r["raw"]["w_err"] == 2 and r["norm"]["w_err"] == 0


def test_macro_is_equal_weight_over_cells_not_pooled():
    # cell A: 1 utt x 100 words, 0 errors; cell B: 1 utt x 1 word, 1 error => macro 0.5, pooled ~0.0099
    a = row("a", "hi", "native", " ".join(["w"] * 100), " ".join(["w"] * 100))
    b = row("b", "ta", "native", "x", "y")
    agg = aggregate([a, b])
    assert agg["macro"]["norm_wer"] == pytest.approx(0.5)
    assert agg["micro"]["norm"]["wer"] == pytest.approx(1 / 101)
    assert agg["macro"]["n_cells"] == 2
    assert agg["per_language"]["ta"]["norm_wer"] == 1.0


def test_flex_cells_per_language_mode_and_undefined():
    rows = [row("1", "hi", "native", "a b", "a b"), row("2", "hi", "itn", "a 5", "a 6"),
            row("3", "hi", "romanized", "", "junk")]
    agg = aggregate(rows)
    assert set(agg["cells"]) == {"hi|native", "hi|itn", "hi|romanized"}
    assert agg["undefined_cells"] == ["hi|romanized"]
    assert agg["macro"]["n_cells"] == 3 and agg["macro"]["norm_wer"] == pytest.approx(0.25)
    assert agg["per_mode"]["itn"]["norm_wer"] == 0.5


def test_safety_with_nulls():
    rows = [row("1", "hi", "native", "", "कुछ"), row("2", "hi", "native", "", ""),
            row("3", "hi", "native", "नमस्ते", "REDACTED"), row("4", "hi", "native", "नमस्ते", "hello world")]
    s = safety_metrics(rows)
    assert s["silence_hallucination"]["rate"] == 0.5 and s["silence_hallucination"]["null"] == 0.0
    assert s["redacted_literal"]["rate"] == 0.25 and s["redacted_literal"]["null"] == 0.0
    assert s["wrong_script"]["rate"] is not None and s["wrong_script"]["null"] is not None
    assert s["wrong_script"]["excess"] > 0


def test_safety_silence_undefined_without_silence_rows():
    s = safety_metrics([row("1", "hi", "native", "नमस्ते", "नमस्ते")])
    assert s["silence_hallucination"]["rate"] is None


def test_wrong_script_null_uses_references(monkeypatch):
    # code-switched reference (legit) must not count as excess when the hypothesis matches it
    r = row("1", "hi", "native", "यह एक test message है okay", "यह एक test message है okay")
    s = safety_metrics([r])
    assert s["wrong_script"]["excess"] == 0


def test_repeat_loop():
    s = safety_metrics([row("1", "en", "native", "a b", " ".join(["a"] * 9))])
    assert s["repeat_loop"]["rate"] == 1.0


def test_runaway_insertion_catches_loops_the_word_run_misses():
    ref = "my favourite quote is from a classic play named hamlet"
    phrase = row("p", "en", "native", ref, " ".join(["and st"] * 40))          # alternating words: no single-word run
    digits = row("d", "en", "native", "no two three", "no 2301" + "4" * 200)   # one long unspaced token
    ok = row("k", "en", "native", ref, ref + " and so on")                     # a few extra words is ordinary error
    short = row("s", "en", "native", "yes", "yes yes yes yes")                 # long ratio but only 3 extra words
    s = safety_metrics([phrase, digits, ok, short])
    assert s["repeat_loop"]["rate"] == 0.0                    # the existing metric does not see these two
    ra = s["runaway_insertion"]
    assert ra["count"] == 2 and ra["null"] == 0.0 and ra["rate"] == 0.5
    assert [x["id"] for x in ra["rows"]] == ["d", "p"] and ra["rows"][1]["extra_words"] == 80 - 10
    assert ra["rows"][0]["extra_words"] < 0 and ra["rows"][0]["extra_chars"] > 150    # visible in characters only


def test_runaway_rows_are_listed_in_the_report():
    from indic_transcribe_finetune.eval.report import to_markdown
    rows = [row(f"u{i}", "en", "native", "one two three four five", "one two three four five") for i in range(9)]
    rows.append(row("loop", "en", "native", "one two three four five", " ".join(["o"] * 105)))
    rep = build_report(rows, model={"path": "m.nemo", "sha256": "0" * 64},
                       manifest={"path": "x.jsonl", "sha256": "0" * 64, "n_rows": 10}, wall_sec=None)
    md = to_markdown(rep)
    assert "## Runaway insertions (1 rows)" in md and "| loop | en | native | 5 | 105 | 19 | 105 | 200.0 |" in md


def test_row_mode_and_prompt_entry():
    assert row_mode({"itn": "true", "romanized": "false"}) == "itn"
    assert row_mode({"itn": "false", "romanized": "true"}) == "romanized"
    assert row_mode({}) == "native"
    with pytest.raises(ConfigError):
        row_mode({"itn": "true", "romanized": "true"})
    e = prompt_entry({"audio_filepath": "a.flac", "duration": 1.0, "lang": "hi", "mode": "itn"})
    assert e["source_lang"] == e["target_lang"] == "hi" and e["itn"] == "true" and e["romanized"] == "false"


def test_read_manifest_errors(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"audio_filepath":"a"}\n')
    with pytest.raises(ConfigError, match="language"):
        read_manifest(p)
    p.write_text("not json\n")
    with pytest.raises(ConfigError, match="invalid JSON"):
        read_manifest(p)


def test_read_manifest_names_the_expected_language_codes(tmp_path):
    """`kan` used to reach NeMo and fail there; the error now names the code to use."""
    p = tmp_path / "m.jsonl"
    p.write_text('{"audio_filepath":"a.flac","duration":1.0,"text":"x","lang":"kan"}\n')
    with pytest.raises(ConfigError, match=r"m\.jsonl:1: unknown language code 'kan' \(did you mean 'kn'\?\).*ISO 639-1.*kn, not kan"):
        read_manifest(p)
    for bad, good in (("hin", "hi"), ("ory", "or"), ("ori", "or"), ("HI", "hi"), ("ta-IN", "ta"), ("eng", "en")):
        p.write_text(json.dumps({"audio_filepath": "a.flac", "duration": 1.0, "text": "x", "target_lang": bad}) + "\n")
        with pytest.raises(ConfigError, match=f"did you mean '{good}'"):
            read_manifest(p)
    p.write_text('{"audio_filepath":"a.flac","duration":1.0,"text":"x","lang":"xx"}\n')
    with pytest.raises(ConfigError, match="unknown language code 'xx'\\. Use the model's codes") as e:
        read_manifest(p)
    assert " brx " in str(e.value) and " kn " in str(e.value)          # the full list, three-letter codes included
    for ok in ("kn", "brx", "hne", "en"):
        p.write_text(json.dumps({"audio_filepath": "a.flac", "duration": 1.0, "text": "x", "lang": ok}) + "\n")
        assert read_manifest(p)[0]["lang"] == ok


def test_relative_audio_paths_resolve_against_the_manifest(tmp_path, monkeypatch):
    """`itdb` packed/flat manifests name audio relative to themselves; decoding goes through a manifest written in the
    output directory, so the paths must be absolute by then."""
    d = tmp_path / "packed" / "flat"
    (d / "audio" / "ab").mkdir(parents=True)
    (d / "audio" / "ab" / "x.flac").write_bytes(b"0")
    (d / "dev.jsonl").write_text(json.dumps({"audio_filepath": "audio/ab/x.flac", "duration": 1.0, "text": "x", "lang": "hi"}) + "\n" +
                                 json.dumps({"audio_filepath": "audio/missing.flac", "duration": 1.0, "text": "x", "lang": "hi"}) + "\n" +
                                 json.dumps({"audio_filepath": str(tmp_path / "abs.flac"), "duration": 1.0, "text": "x", "lang": "hi"}) + "\n")
    monkeypatch.chdir(tmp_path)
    rows = read_manifest(d / "dev.jsonl")
    assert rows[0]["audio_filepath"] == str((d / "audio" / "ab" / "x.flac").resolve())
    assert rows[1]["audio_filepath"] == "audio/missing.flac" and rows[2]["audio_filepath"] == str(tmp_path / "abs.flac")
    (tmp_path / "cwd.flac").write_bytes(b"0")                                       # found only under the current directory
    (d / "dev.jsonl").write_text(json.dumps({"audio_filepath": "cwd.flac", "duration": 1.0, "text": "x", "lang": "hi"}) + "\n")
    assert read_manifest(d / "dev.jsonl")[0]["audio_filepath"] == str((tmp_path / "cwd.flac").resolve())


def test_transcriber_device_falls_back_to_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from indic_transcribe_finetune.eval import transcribe
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert transcribe.default_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert transcribe.default_device() == "cuda"
    import inspect
    assert inspect.signature(transcribe.NemoTranscriber.__init__).parameters["device"].default is None


def _manifest(tmp_path, n=3):
    p = tmp_path / "m.jsonl"
    rows = [{"id": f"u{i}", "audio_filepath": f"a{i}.flac", "duration": 4.0, "target_lang": "hi",
             "itn": "false", "romanized": "false", "text": "नमस्ते दुनिया"} for i in range(n)]
    rows.append({"id": "sil", "audio_filepath": "s.flac", "duration": 4.0, "target_lang": "hi", "text": ""})
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return p


def test_evaluate_pipeline_with_fake_transcriber(tmp_path, nemo_file):
    mf = _manifest(tmp_path)
    seen = []

    def fake(entries):
        seen.extend(entries)
        return ["नमस्ते दुनिया" if e["audio_filepath"] != "s.flac" else "" for e in entries]

    rep = evaluate(str(nemo_file), str(mf), str(tmp_path / "out"), transcriber=fake)
    assert rep["aggregate"]["macro"]["norm_wer"] == 0.0
    assert rep["safety"]["silence_hallucination"]["rate"] == 0.0
    assert rep["rtfx"]["audio_sec"] == 16.0
    assert all(e["taskname"] == "asr" for e in seen)
    j = json.loads((tmp_path / "out" / "eval_report.json").read_text())
    assert j["schema"] == "itf.eval-report/v1" and j["model"]["path"] == "m.nemo"      # basename only
    md = (tmp_path / "out" / "eval_report.md").read_text()
    assert "Macro" in md and "null" in md and "claimable" in md
    assert any("below the claim minimum" in w for w in rep["warnings"])               # 4 utterances << 100
    assert (tmp_path / "out" / "utterances.jsonl").is_file()


def test_evaluate_rejects_wrong_hypothesis_count(tmp_path, nemo_file):
    with pytest.raises(ConfigError, match="hypotheses"):
        evaluate(str(nemo_file), str(_manifest(tmp_path)), str(tmp_path / "o"), transcriber=lambda e: ["x"])


def test_mode_flags_are_parsed_strictly(tmp_path):
    """`"itn": "yes"` (accepted by stock NeMo) used to be read as false: the row was decoded and scored as native."""
    assert row_mode({"itn": True, "romanized": False}) == "itn" and row_mode({"mode": "romanized"}) == "romanized"
    for bad in ({"itn": "yes"}, {"itn": "1"}, {"itn": "<|itn|>"}, {"romanized": "yes"}, {"itn": "True"}, {"itn": 1},
                {"itn": None, "romanized": "true"}, {"itn": ["true"]}):
        with pytest.raises(ConfigError, match="is not a mode flag"):
            row_mode({"id": "u1", **bad})
    with pytest.raises(ConfigError, match="unknown mode 'ITN'"):
        row_mode({"mode": "ITN"})
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"audio_filepath": "a.flac", "duration": 1.0, "text": "x", "lang": "hi", "itn": "yes"}) + "\n")
    with pytest.raises(ConfigError, match=r"m\.jsonl:1: row row1: itn='yes' is not a mode flag"):
        read_manifest(p)


def test_eval_family_refuses_modes_and_languages_the_model_lacks(tmp_path):
    p = tmp_path / "m.jsonl"
    row = {"audio_filepath": "a.flac", "duration": 1.0, "text": "x", "lang": "hi", "itn": "true", "romanized": "false"}
    p.write_text(json.dumps(row) + "\n")
    assert read_manifest(p)[0]["mode"] == "itn" and read_manifest(p, family="flex")[0]["mode"] == "itn"
    with pytest.raises(ConfigError, match="mode 'itn' is not a mode of the core model"):
        read_manifest(p, family="core")
    p.write_text(json.dumps({**row, "itn": "false", "lang": "hne"}) + "\n")
    assert read_manifest(p, family="flex")[0]["lang"] == "hne"
    with pytest.raises(ConfigError, match="language 'hne' is not a language of the core model"):
        read_manifest(p, family="core")
