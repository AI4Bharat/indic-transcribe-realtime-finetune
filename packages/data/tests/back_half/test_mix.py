import numpy as np
import pytest
import yaml

import synth
from indic_transcribe_data.mix import MixConfig, build_mix, emit_input_cfg, simulate
from test_split import mk

PCM_S = synth.make_audio(2, 1.0)
PCM_L = synth.make_audio(3, 4.0)


def corpus_rows():
    rows = []
    i = 0
    for lang, n, pcm in (("hi", 400, PCM_S), ("ta", 100, PCM_S), ("en", 25, PCM_L)):
        for _ in range(n):
            r = mk(i, lang=lang, pcm=pcm, src=("src-a" if i % 2 else "src-b"))
            r["grouping"]["split"] = "train"
            rows.append(r)
            i += 1
    return rows


def test_probabilities_sum_to_one_and_alpha_changes_share_vs_null():
    rows = corpus_rows()
    m = build_mix(rows, MixConfig(model="core", max_single_source_fraction_per_language=1.0))
    assert abs(sum(b["p_audio"] for b in m["buckets"]) - 1) < 1e-9
    L = m["languages"]
    # null (alpha=1) = proportional to hours; alpha=0.5 up-samples the small language, down-samples the big one
    assert L["en"]["p_audio"] > L["en"]["null_p_audio_proportional"]
    assert L["hi"]["p_audio"] < L["hi"]["null_p_audio_proportional"]
    one = build_mix(rows, MixConfig(model="core", alpha=1.0, max_single_source_fraction_per_language=1.0))
    for l, d in one["languages"].items():
        assert abs(d["p_audio"] - d["null_p_audio_proportional"]) < 1e-9


def test_hours_not_utterance_counts_drive_mass():
    rows = corpus_rows()
    hours = build_mix(rows, MixConfig(model="core", alpha=1.0, max_single_source_fraction_per_language=1.0))
    legacy = build_mix(rows, MixConfig(model="core", alpha=1.0, legacy_mode=True, max_single_source_fraction_per_language=1.0))
    # 25 four-second clips = 100 s vs 100 one-second clips = 100 s: equal hours, 4x different utterances
    assert abs(hours["languages"]["en"]["p_audio"] - hours["languages"]["ta"]["p_audio"] * 1.0) < 0.2 * hours["languages"]["ta"]["p_audio"] + 1e-9
    assert legacy["languages"]["en"]["p_audio"] != pytest.approx(hours["languages"]["en"]["p_audio"], rel=0.05)
    assert legacy["config"]["mass_unit"] == "utterances"


def test_source_cap_applied():
    rows = corpus_rows()
    for r in rows:   # make hi extremely source-skewed
        if r["language"]["target_lang"] == "hi":
            r["source"]["source_id"] = "src-big" if r["segment_id"] < "seg-00380" else "src-small"
    m = build_mix(rows, MixConfig(model="core", max_single_source_fraction_per_language=0.6))
    hi = [b for b in m["buckets"] if b["language"] == "hi"]
    tot = sum(b["p_audio"] for b in hi)
    big = sum(b["p_audio"] for b in hi if b["source"] == "src-big")
    assert big / tot <= 0.6 + 1e-9


def test_flex_mode_fractions_and_core_native_only():
    rows = corpus_rows()
    # give 'hi' itn + romanized variants of the same segments
    extra = []
    for r in rows:
        if r["language"]["target_lang"] == "hi":
            for mode, t in (("itn", synth.HI_ITN), ("romanized", synth.HI_ROM)):
                x = synth.make_row("hi", mode, r["segment_id"], r["recording_id"], r["audio"]["uri"], PCM_S, 0, len(PCM_S), t,
                                   r["source"]["source_id"], r["source"]["speaker_id"], r["source"]["document_id"])
                x["grouping"]["split"] = "train"
                extra.append(x)
    flex = build_mix(rows + extra, MixConfig(model="flex", max_single_source_fraction_per_language=1.0))
    modes = flex["languages"]["hi"]["modes"]
    tot = sum(v["p_audio"] for v in modes.values())
    assert modes["native"]["p_audio"] / tot == pytest.approx(0.5, abs=1e-9)
    assert modes["itn"]["p_audio"] / tot == pytest.approx(0.3, abs=1e-9)
    assert modes["romanized"]["p_audio"] / tot == pytest.approx(0.2, abs=1e-9)
    core = build_mix(rows + extra, MixConfig(model="core"))
    assert {b["mode"] for b in core["buckets"]} == {"native"}


def test_simulation_matches_intended_audio_shares():
    m = build_mix(corpus_rows(), MixConfig(model="core", sim_draws=400_000))
    s = simulate(m)
    assert s["max_abs_error_audio_fraction"] < 0.005
    # same seed -> same result
    assert simulate(m) == s
    # utterance-count fractions differ from audio fractions for the long-clip language (the point of the conversion)
    en = s["per_language"]["en"]
    assert en["observed_utt"] < en["observed_audio"]
    # naive per-utterance weights = p_audio would NOT realise the audio shares
    naive = dict(m)
    naive["buckets"] = [dict(b, weight_per_utterance=b["p_audio"]) for b in m["buckets"]]
    assert simulate(naive)["max_abs_error_audio_fraction"] > 0.01


def test_input_cfg_emission(processed, tmp_path):
    m = build_mix(processed["keep"], MixConfig(model="flex"))
    for fmt in ("shar", "nemo_tar"):
        cfg = emit_input_cfg(m, processed["pack"], fmt, root_prefix="packed")
        assert isinstance(cfg, list)                                    # NeMo iterates the file as the list of groups
        assert cfg and abs(sum(e["weight"] for e in cfg) - 1) < 1e-6
        assert all("type" in e for e in cfg)
        assert len({e["type"] for e in cfg}) == 1                       # one input type per file
        assert yaml.safe_load(yaml.safe_dump(cfg)) == cfg
    flat = emit_input_cfg(m, processed["pack"], "shar")
    assert all(not e["shar_path"].startswith("/") for e in flat)


def test_empty_train_split_is_reported():
    rows = corpus_rows()
    for r in rows:
        r["grouping"]["split"] = "dev"
    assert build_mix(rows)["buckets"] == []
