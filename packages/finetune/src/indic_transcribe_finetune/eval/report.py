"""JSON + Markdown evaluation report (``itf.eval-report/v1``)."""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "itf.eval-report/v1"
#: D-26
TARGET_UTT, WARN_UTT, CLAIM_MIN_UTT, CLAIM_MIN_MIN = 500, 500, 100, 10.0


def cell_sizes(cells: dict) -> tuple[dict, list[str]]:
    flags, warns = {}, []
    for k, c in cells.items():
        n, mins = c["n_utterances"], c["duration_sec"] / 60.0
        claim = n >= CLAIM_MIN_UTT and (mins >= CLAIM_MIN_MIN or c["duration_sec"] == 0)
        flags[k] = {"n_utterances": n, "minutes": round(mins, 2), "claimable": claim,
                    "below_target": n < TARGET_UTT}
        if not claim:
            warns.append(f"cell {k}: {n} utterances / {mins:.1f} min is below the claim minimum "
                         f"({CLAIM_MIN_UTT} utt, {CLAIM_MIN_MIN:.0f} min): report as INSUFFICIENT, do not claim a metric")
        elif n < WARN_UTT:
            warns.append(f"cell {k}: {n} utterances < {WARN_UTT} target: wide confidence")
    return flags, warns


def _f(v, pct=True):
    return "n/a" if v is None else (f"{100*v:.2f}" if pct else f"{v:.4f}")


def to_markdown(rep: dict) -> str:
    a, s = rep["aggregate"], rep["safety"]
    L = [f"# Evaluation report", "", f"- model: `{rep['model'].get('path','?')}` (sha256 `{rep['model'].get('sha256','?')[:16]}`)",
         f"- manifest: `{rep['manifest'].get('path','?')}` (sha256 `{rep['manifest'].get('sha256','?')[:16]}`, "
         f"{rep['manifest'].get('n_rows')} rows)", f"- normaliser: `{a['profile']}`; scorer: `{a['scorer']}`",
         f"- ruler status: {rep.get('ruler_status','unspecified')}", ""]
    m = a["macro"]
    L += ["## Macro (equal weight per language x mode cell)", "",
          f"{m['n_cells']} cells. {m['definition']}.", "",
          "| | WER % | CER % |", "|---|---|---|",
          f"| raw | {_f(m['raw_wer'])} | {_f(m['raw_cer'])} |", f"| normalised | {_f(m['norm_wer'])} | {_f(m['norm_cer'])} |", ""]
    L += ["## Per mode", "", "| mode | raw WER % | norm WER % | norm CER % | cells |", "|---|---|---|---|---|"]
    L += [f"| {k} | {_f(v['raw_wer'])} | {_f(v['norm_wer'])} | {_f(v['norm_cer'])} | {v['n_cells']} |" for k, v in a["per_mode"].items()]
    L += ["", "## Per cell", "", "| language | mode | utt | min | raw WER % | norm WER % | norm CER % | claimable |",
          "|---|---|---|---|---|---|---|---|"]
    for k, c in a["cells"].items():
        z = rep["cell_sizes"][k]
        L.append(f"| {c['lang']} | {c['mode']} | {z['n_utterances']} | {z['minutes']} | {_f(c['raw']['wer'])} | "
                 f"{_f(c['norm']['wer'])} | {_f(c['norm']['cer'])} | {'yes' if z['claimable'] else 'NO'} |")
    L += ["", "## Safety (rate vs null expectation)", "", "| metric | rate | null |", "|---|---|---|"]
    for k in ("silence_hallucination", "redacted_literal", "unk_literal", "wrong_script", "repeat_loop", "runaway_insertion"):
        v = s.get(k)
        if v is not None:
            L.append(f"| {k} | {_f(v['rate'], False)} | {_f(v['null'], False)} |")
    ra = s.get("runaway_insertion")
    if ra and ra["rows"]:
        L += ["", f"## Runaway insertions ({ra['count']} rows)", "",
              f"Rule: {ra['rule']}. Extra words count as insertions in the row's cell WER; the column \"cell WER "
              "points\" is roughly how much of that cell's WER this one row accounts for. A runaway inside one long "
              "token (digits, no spaces) shows in characters and CER, and may barely move WER.", "",
              "| id | language | mode | ref words | hyp words | ref chars | hyp chars | cell WER points | hypothesis starts |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in ra["rows"]:
            c = a["cells"].get(f"{x['lang']}|{x['mode']}") or {}
            refw = (c.get("norm") or {}).get("ref_words")
            pts = f"{100 * x['extra_words'] / refw:.1f}" if refw and x["extra_words"] > 0 else "n/a"
            L.append(f"| {x['id']} | {x['lang']} | {x['mode']} | {x['ref_words']} | {x['hyp_words']} | "
                     f"{x.get('ref_chars', 'n/a')} | {x.get('hyp_chars', 'n/a')} | {pts} | "
                     f"{x['hypothesis_start'].replace('|', ' ')} |")
    if rep.get("rtfx"):
        r = rep["rtfx"]
        L += ["", "## Throughput", "", f"RTFx {r['rtfx'] and round(r['rtfx'],1)} ({r['audio_sec']:.0f} s audio in {r['wall_sec']:.1f} s). {r['includes']}"]
    if rep["warnings"]:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(L) + "\n"


def write_report(rep: dict, out_dir: str | Path) -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    j, m = d / "eval_report.json", d / "eval_report.md"
    j.write_text(json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=False))
    m.write_text(to_markdown(rep), encoding="utf-8")
    return j, m
