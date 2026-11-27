import math
import random

import pytest

from indic_transcribe_finetune.eval.metrics import score_row
from indic_transcribe_finetune.eval.safety import safety_metrics
from indic_transcribe_finetune.guards.forgetting import (FAIL, INSUFFICIENT, PASS, ForgettingConfig, certify,
                                                         certify_cells, paired_bootstrap)
from indic_transcribe_finetune.guards.publish import REQUIRED_GATES, publish_state
from indic_transcribe_finetune.guards.selection import macro_selection_score

CFG = ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=0.0, bootstrap_iters=300)


def rows(lang, mode, n, err_rate, seed, prefix, dur=6.0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ref = " ".join(f"w{j}" for j in range(10))
        hyp = ref.split()
        for j in range(10):
            if rng.random() < err_rate:
                hyp[j] = "zz"
        out.append(score_row({"id": f"{prefix}{lang}{mode}{i}", "lang": lang, "mode": mode, "reference": ref,
                              "hypothesis": " ".join(hyp), "duration": dur}))
    return out


def paired(lang, mode, n, base_rate, ft_rate, seed=1):
    b = rows(lang, mode, n, base_rate, seed, "")
    f = rows(lang, mode, n, ft_rate, seed if ft_rate == base_rate else seed + 100, "")   # identical errors when unchanged
    return b, f


def test_bootstrap_deterministic_and_ci_contains_point():
    ea, eb, w = [1, 0, 2, 1] * 25, [1, 1, 2, 1] * 25, [10] * 100
    r1 = paired_bootstrap(ea, eb, w, 500, 0.95, 7)
    assert r1 == paired_bootstrap(ea, eb, w, 500, 0.95, 7)
    assert r1[1] <= r1[0] <= r1[2]


def test_cell_pass_fail_insufficient():
    b1, f1 = paired("hi", "native", 400, 0.10, 0.10)                  # no change
    b2, f2 = paired("ta", "native", 400, 0.10, 0.25)                  # +15 pp: clear regression
    b3, f3 = paired("bn", "native", 60, 0.10, 0.115, seed=3)          # small: CI straddles margin
    res = certify_cells(b1 + b2 + b3, f1 + f2 + f3, ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=0.0, bootstrap_iters=300))
    c = res["cells"]
    assert c["hi|native"]["state"] == PASS
    assert c["ta|native"]["state"] == FAIL and "regression" in c["ta|native"]["reason"]
    assert c["bn|native"]["state"] == INSUFFICIENT


def test_small_cell_is_insufficient_not_pass():
    b, f = paired("hi", "native", 20, 0.10, 0.10)
    res = certify_cells(b, f, ForgettingConfig(min_utterances_per_cell=500, bootstrap_iters=100))
    assert res["cells"]["hi|native"]["state"] == INSUFFICIENT
    assert "below minimum size" in res["cells"]["hi|native"]["reason"]


def test_minutes_threshold():
    b, f = paired("hi", "native", 100, 0.1, 0.1)
    res = certify_cells(b, f, ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=60, bootstrap_iters=100))
    assert res["cells"]["hi|native"]["state"] == INSUFFICIENT         # 100 x 6 s = 10 min


def test_margin_is_max_of_abs_and_relative():
    b, f = paired("hi", "native", 100, 0.50, 0.50)
    c = certify_cells(b, f, CFG)["cells"]["hi|native"]
    assert c["margin_pp"] == pytest.approx(100 * 0.05 * c["base_wer"])   # 5 % of ~50 % = ~2.5 pp > 1 pp


def test_missing_expected_cell_is_insufficient():
    b, f = paired("hi", "native", 100, 0.1, 0.1)
    res = certify_cells(b, f, CFG, expected_cells=[("hi", "native"), ("hi", "itn")])
    assert res["cells"]["hi|itn"]["state"] == INSUFFICIENT


def _certify(b, f, **kw):
    return certify(b, f, safety_metrics(b), safety_metrics(f), kw.pop("cfg", CFG), **kw)


def test_certify_core_all_pass_has_silence_gap_insufficient():
    b, f = paired("hi", "native", 200, 0.1, 0.1)
    one = _certify(b, f, family="core")["gates"]["forgetting"]       # one language only: nothing retained was tested
    assert one["state"] == INSUFFICIENT and "no retained-language evidence" in one["reasons"][-1]
    b2, f2 = paired("ta", "native", 200, 0.1, 0.1)
    b, f = b + b2, f + f2
    r = _certify(b, f, family="core")
    assert r["gates"]["forgetting"]["state"] == PASS
    assert r["coverage"]["evaluated_languages"] == ["hi", "ta"] and len(r["coverage"]["languages_not_evaluated"]) == 23
    assert r["gates"]["flex_modes"]["state"] == "not_applicable"
    assert r["gates"]["safety"]["state"] == INSUFFICIENT              # no silence rows: not a pass


def test_certify_flex_native_only_is_insufficient():
    b, f = paired("hi", "native", 200, 0.1, 0.1)
    r = _certify(b, f, family="flex")
    assert r["gates"]["flex_modes"]["state"] == INSUFFICIENT
    assert "missing" in r["gates"]["flex_modes"]["reasons"][0]


def test_certify_flex_unverified_override():
    cells = [paired(l, m, 200, 0.1, 0.1) for l in ("hi", "ta") for m in ("native", "itn", "romanized")]
    b = sum((c[0] for c in cells), [])
    f = sum((c[1] for c in cells), [])
    assert _certify(b, f, family="flex")["gates"]["flex_modes"]["state"] == PASS
    r = _certify(b, f, family="flex", flex_modes_unverified=True)
    assert r["gates"]["flex_modes"]["state"] == INSUFFICIENT


def test_macro_warnings_and_target_gate():
    cells = [paired("hi", "native", 200, 0.10, 0.20), paired("ta", "native", 200, 0.30, 0.20)]
    b, f = sum((c[0] for c in cells), []), sum((c[1] for c in cells), [])
    cfg = ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=0, bootstrap_iters=200, target_langs=("ta",))
    r = _certify(b, f, cfg=cfg, family="core")
    assert r["target"]["state"] == PASS and r["target"]["relative_improvement"] > 0.02
    assert any("retained-language macro" in w for w in r["warnings"])
    assert r["gates"]["forgetting"]["state"] == FAIL                   # hi regressed 10 pp


def test_target_without_improvement_fails():
    b, f = paired("ta", "native", 200, 0.30, 0.30)
    cfg = ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=0, bootstrap_iters=200, target_langs=("ta",))
    assert _certify(b, f, cfg=cfg)["target"]["state"] == FAIL


def test_safety_gate_fails_on_redacted_and_silence():
    b, f = paired("hi", "native", 100, 0.1, 0.1)
    f.append(score_row({"id": "s1", "lang": "hi", "mode": "native", "reference": "", "hypothesis": "REDACTED"}))
    b.append(score_row({"id": "s1", "lang": "hi", "mode": "native", "reference": "", "hypothesis": ""}))
    r = _certify(b, f)
    assert r["gates"]["safety"]["state"] == FAIL


def test_safety_gate_fails_on_a_new_runaway_insertion():
    b, f = paired("hi", "native", 100, 0.1, 0.1)
    assert _certify(b, f)["gates"]["safety"]["state"] != FAIL
    ref = f[0]["reference"]
    f[0] = score_row({"id": f[0]["id"], "lang": "hi", "mode": "native", "reference": ref, "hypothesis": " ".join(["e"] * 60)})
    r = _certify(b, f)
    assert r["gates"]["safety"]["state"] == FAIL
    assert any("runaway insertions: 1 rows vs 0" in x and f[0]["id"] in x for x in r["gates"]["safety"]["reasons"])
    b[0] = dict(f[0])                              # the base model loops on the same row: no new runaway, no failure
    assert not any("runaway" in x for x in _certify(b, f)["gates"]["safety"]["reasons"])


def test_publish_state_machine():
    ok = {g: {"state": "pass", "reasons": []} for g in REQUIRED_GATES}
    assert publish_state(ok)["state"] == "pass"
    missing = dict(ok)
    del missing["tokenizer_parity"]
    d = publish_state(missing)
    assert d["state"] == "insufficient_evidence" and not d["publishable"] and any("not evaluated" in r for r in d["reasons"])
    bad = dict(ok, safety={"state": "fail", "reasons": ["x"]}, flex_modes={"state": "insufficient_evidence", "reasons": []})
    d = publish_state(bad)
    assert d["state"] == "fail" and any(r.startswith("safety: fail") for r in d["reasons"])
    na = dict(ok, flex_modes={"state": "not_applicable", "reasons": []})
    assert publish_state(na)["state"] == "pass"
    ov = publish_state(bad, override="lead ruling")
    assert ov["state"] == "unverified" and not ov["publishable"] and "UNVERIFIED" in ov["model_card_warning"]


def test_selection_score_macro_and_guard():
    s, t = macro_selection_score({"hi|native": 0.10, "ta|native": 0.30})
    assert s == pytest.approx(0.20) and t == []
    s, t = macro_selection_score({"hi|native": 0.105, "ta|native": 0.30}, {"hi|native": 0.10, "ta|native": 0.30})
    assert s == pytest.approx(0.2025) and t == []                      # +0.5 pp is inside max(1 pp, 5 % rel)
    s, t = macro_selection_score({"hi|native": 0.12, "ta|native": 0.30}, {"hi|native": 0.10, "ta|native": 0.30})
    assert math.isinf(s) and t == ["hi|native"]                        # +2 pp trips the guard
    assert math.isinf(macro_selection_score({})[0])


def test_duplicate_ids_rejected():
    from indic_transcribe_finetune.errors import ConfigError
    b, f = paired("hi", "native", 60, 0.1, 0.1)
    with pytest.raises(ConfigError, match="duplicate utterance id"):
        certify_cells(b + [dict(b[0])], f, CFG)


def test_non_identical_id_sets_rejected():
    from indic_transcribe_finetune.errors import ConfigError
    b, f = paired("hi", "native", 60, 0.1, 0.1)
    with pytest.raises(ConfigError, match="identical utterance ids"):
        certify_cells(b, f[:-5], CFG)                       # cherry-picked / truncated fine-tuned side
    b2, f2 = paired("hi", "native", 60, 0.1, 0.1)
    b2 += paired("ta", "native", 60, 0.1, 0.1)[0]
    with pytest.raises(ConfigError, match="identical utterance ids"):
        certify_cells(b2, f2, CFG)                          # a whole cell missing on one side


def test_reference_or_cell_mismatch_rejected():
    from indic_transcribe_finetune.errors import ConfigError
    b, f = paired("hi", "native", 60, 0.1, 0.1)
    f[0] = score_row({**f[0], "reference": "something else", "norm": None} if False else
                     {k: v for k, v in f[0].items() if k != "norm"} | {"reference": "different"})
    with pytest.raises(ConfigError, match="language/mode/reference"):
        certify_cells(b, f, CFG)


def test_missing_or_zero_duration_is_insufficient_not_bypass():
    b, f = paired("hi", "native", 100, 0.1, 0.1)
    for r in b + f:
        r["duration"] = 0.0
    res = certify_cells(b, f, ForgettingConfig(min_utterances_per_cell=50, min_minutes_per_cell=60, bootstrap_iters=100))
    c = res["cells"]["hi|native"]
    assert c["state"] == INSUFFICIENT and "duration" in c["reason"]
