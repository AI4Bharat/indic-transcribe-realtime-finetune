"""Self-contained static HTML QA report (no JavaScript, no external resources).

Audio players use *relative* links; flagged segments point into the canonical recording FLAC with a
media fragment (``#t=start,end``). The health score is advisory and never gates (D-15).
"""
from __future__ import annotations

import html
import os
from collections import Counter, defaultdict
from pathlib import Path

import jinja2
from indic_transcribe_contracts.reason_codes import REASON_CODES, severity

HEALTH_DISPLAY_REFERENCE = 85.0
_SEV_RANK = {"hard_fail": 0, "quarantine": 1, "review": 2, "warn": 3}


def histogram_svg(values, *, bins=20, lo=None, hi=None, width=420, height=140, label="", log_y=False) -> str:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return f'<p class="muted">{html.escape(label)}: no data</p>'
    lo = min(vals) if lo is None else lo
    hi = max(vals) if hi is None else hi
    if hi <= lo:
        hi = lo + 1e-9
    counts = [0] * bins
    for v in vals:
        i = min(bins - 1, max(0, int((v - lo) / (hi - lo) * bins)))
        counts[i] += 1
    import math
    f = (lambda c: math.log1p(c)) if log_y else (lambda c: c)
    m = max(f(c) for c in counts) or 1
    bw = (width - 30) / bins
    bars = []
    for i, c in enumerate(counts):
        h = (height - 34) * f(c) / m
        x = 25 + i * bw
        e0, e1 = lo + (hi - lo) * i / bins, lo + (hi - lo) * (i + 1) / bins
        bars.append(f'<rect x="{x:.1f}" y="{height - 18 - h:.1f}" width="{bw - 1:.1f}" height="{h:.1f}" class="bar">'
                    f'<title>{e0:.3g} to {e1:.3g}: {c}</title></rect>')
    return (f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}" class="hist">'
            f'{"".join(bars)}<line x1="25" y1="{height - 18}" x2="{width - 5}" y2="{height - 18}" class="axis"/>'
            f'<text x="25" y="{height - 4}" class="tick">{lo:.3g}</text>'
            f'<text x="{width - 5}" y="{height - 4}" class="tick" text-anchor="end">{hi:.3g}</text>'
            f'<text x="2" y="12" class="tick">{max(counts)}</text></svg>')


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def _dist_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "min": min(vals), "p05": _pct(vals, .05), "median": _pct(vals, .5),
            "p95": _pct(vals, .95), "max": max(vals)}


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }}</title>
<style>
:root{--bg:#fff;--fg:#1b1f24;--mut:#59636e;--line:#d0d7de;--bar:#2f6fda;--warn:#9a6700;--bad:#cf222e;--ok:#1a7f37;--card:#f6f8fa}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#30363d;--bar:#58a6ff;--warn:#d29922;--bad:#f85149;--ok:#3fb950;--card:#161b22}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:1100px;margin-inline:auto}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid var(--line);padding-bottom:.2rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.muted{color:var(--mut)}.card{background:var(--card);padding:10px 14px;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}.hist .bar{fill:var(--bar)}.hist .axis{stroke:var(--line)}
.hist .tick{fill:var(--mut);font-size:9px}.hist{width:100%;height:auto}.hard_fail,.quarantine{color:var(--bad)}.review,.warn{color:var(--warn)}.ok{color:var(--ok)}
audio{width:100%;max-width:320px;height:32px}code{font-size:.85em;word-break:break-all}.scroll{overflow-x:auto}
</style></head><body>
<h1>{{ title }}</h1>
<p class="muted">Generated report; static, no scripts. Data hash <code>{{ dataset_hash or 'n/a' }}</code>.</p>

<h2>Summary</h2>
<div class="grid">
<div class="card"><b>{{ n_rows }}</b> rows, <b>{{ '%.2f'|format(hours_total) }}</b> h<br>
{% for d, c in decisions %}<span class="{{ 'ok' if d in ('pass','warn') else d }}">{{ d }}</span>: {{ c }}<br>{% endfor %}</div>
<div class="card">Health score (<b>advisory only</b>, never gates): <b>{{ health_text }}</b><br>
<span class="muted">display reference {{ health_ref }}; the gate is the invariants + warning budgets in the attestation</span></div>
{% if readback %}<div class="card">Read-back: <b class="{{ 'ok' if readback.ok else 'bad' }}">{{ 'OK' if readback.ok else 'FAILED' }}</b><br>
{% for k, v in readback.counts.items() %}{{ k }}: {{ v }}<br>{% endfor %}</div>{% endif %}
{% if leakage is not none %}<div class="card">Split leakage: hard <b class="{{ 'ok' if leakage.hard == 0 else 'bad' }}">{{ leakage.hard }}</b>, review {{ leakage.review }}</div>{% endif %}
</div>

<h2>Hours per language and mode</h2>
<div class="scroll"><table><tr><th>language</th><th>mode</th><th class="n">segments</th><th class="n">hours</th>
{% for s in splits %}<th class="n">{{ s }} h</th>{% endfor %}</tr>
{% for r in lang_mode %}<tr><td>{{ r.lang }}</td><td>{{ r.mode }}</td><td class="n">{{ r.n }}</td><td class="n">{{ '%.3f'|format(r.hours) }}</td>
{% for s in splits %}<td class="n">{{ '%.3f'|format(r.split_hours.get(s, 0)) }}</td>{% endfor %}</tr>{% endfor %}</table></div>
<p class="muted">Only decision pass or warn rows count toward training hours; all rows are listed in the decision table above.</p>

<h2>Distributions</h2>
<div class="grid">
<div><b>Duration (s)</b>{{ hist_duration|safe }}{{ stats_duration|safe }}</div>
<div><b>SNR, WADA (dB)</b>{{ hist_snr|safe }}{{ stats_snr|safe }}</div>
<div><b>Hard-clipped fraction (log count)</b>{{ hist_clip|safe }}{{ stats_clip|safe }}</div>
<div><b>Speech ratio</b>{{ hist_speech|safe }}{{ stats_speech|safe }}</div>
</div>

<h2>Reason codes</h2>
{% if reasons %}<table><tr><th>reason code</th><th>severity</th><th class="n">rows</th><th>description</th></tr>
{% for code, sev, n, desc in reasons %}<tr><td><code>{{ code }}</code></td><td class="{{ sev }}">{{ sev }}</td><td class="n">{{ n }}</td><td>{{ desc }}</td></tr>{% endfor %}</table>
{% else %}<p class="muted">No reason codes recorded.</p>{% endif %}
{% if rejects %}<h2>Rejected items (never became rows)</h2><table><tr><th>reason code</th><th>stage</th><th class="n">items</th></tr>
{% for code, stage, n in rejects %}<tr><td><code>{{ code }}</code></td><td>{{ stage }}</td><td class="n">{{ n }}</td></tr>{% endfor %}</table>{% endif %}

{% if mix %}<h2>Mixing (hours-based, alpha {{ mix.config.alpha }})</h2>
<div class="scroll"><table><tr><th>language</th><th class="n">available h</th><th class="n">effective h</th><th class="n">p(audio)</th><th class="n">null p (proportional)</th><th class="n">repetition</th></tr>
{% for l, d in mix.languages.items() %}<tr><td>{{ l }}</td><td class="n">{{ '%.3f'|format(d.available_hours) }}</td><td class="n">{{ '%.3f'|format(d.effective_hours) }}</td><td class="n">{{ '%.4f'|format(d.p_audio) }}</td><td class="n">{{ '%.4f'|format(d.null_p_audio_proportional) }}</td><td class="n">{{ '%.2f'|format(d.repetition_unique_audio) }}</td></tr>{% endfor %}</table></div>
<p class="muted">Null: sampling every language in proportion to its hours (alpha = 1). p(audio) above the null means up-sampling.</p>
<div class="scroll"><table><tr><th>language</th><th>mode</th><th class="n">available h</th><th class="n">effective h</th></tr>
{% for l, d in mix.languages.items() %}{% for m, v in d.modes.items() %}<tr><td>{{ l }}</td><td>{{ m }}</td><td class="n">{{ '%.3f'|format(v.available_hours) }}</td><td class="n">{{ '%.3f'|format(v.effective_hours) }}</td></tr>{% endfor %}{% endfor %}</table></div>{% endif %}

{% if text_gate %}<h2>Text gate per language</h2>
<p class="muted">Share of each language's rows that were quarantined (the build fails above {{ '%.0f'|format(text_gate.survival.max_quarantine_fraction * 100) }}% for a language with at least {{ text_gate.survival.min_rows }} rows) and the &lt;unk&gt; rate measured after normalisation. Packed rows always have zero &lt;unk&gt;. Rows packed with a user-supplied transliteration: {{ text_gate.transliterated_rows }}.</p>
<div class="scroll"><table><tr><th>language</th><th class="n">rows</th><th class="n">quarantined</th><th class="n">share</th><th>gate</th><th class="n">rows with &lt;unk&gt;</th><th class="n">&lt;unk&gt; token rate</th><th>top reasons</th></tr>
{% for l, s in text_gate.survival.languages.items() %}<tr><td>{{ l }}</td><td class="n">{{ s.rows }}</td><td class="n">{{ s.quarantined }}</td><td class="n">{{ '%.1f'|format(s.rate * 100) }}%</td>
<td class="{{ 'quarantine' if not s.within else '' }}">{{ ('FAIL' if s.judged else 'over the limit, too few rows to judge: UNVERIFIED') if not s.within else ('ok' if s.judged else 'ok (too few rows to judge)') }}</td>
<td class="n">{{ text_gate.unk_rates[l].rows_with_unk }}</td><td class="n">{{ '%.4f'|format(text_gate.unk_rates[l].token_rate) }}</td>
<td>{% for t in s.top_reasons %}<code>{{ t.code }}</code> ({{ t.rows }}) {% endfor %}</td></tr>{% endfor %}</table></div>{% endif %}
{% if text_fix %}<h2>Rows to fix in the transcript ({{ text_fix_total }})</h2>
<p class="muted">Quarantined for a text problem and kept out of training. Fix the target in your source and re-run; core/native mode needs numbers written as words.</p>
<div class="scroll"><table><tr><th>example</th><th>source</th><th>lang/mode</th><th>reasons</th><th>text</th></tr>
{% for f in text_fix %}<tr><td><code>{{ f.example_id }}</code></td><td>{{ f.source }}</td><td>{{ f.lang }}/{{ f.mode }}</td>
<td>{% for c in f.codes %}<code>{{ c }}</code> {% endfor %}</td><td>{{ f.text }}</td></tr>{% endfor %}</table></div>{% endif %}

<h2>Flagged samples ({{ flagged|length }}{% if flagged_total > flagged|length %} of {{ flagged_total }}{% endif %})</h2>
{% if flagged %}<div class="scroll"><table><tr><th>example</th><th>lang/mode</th><th>decision</th><th>reasons</th><th>text</th><th>audio</th></tr>
{% for f in flagged %}<tr><td><code>{{ f.example_id }}</code></td><td>{{ f.lang }}/{{ f.mode }}</td><td class="{{ f.decision if f.decision in ('quarantine','review') else 'warn' }}">{{ f.decision }}</td>
<td>{% for c in f.codes %}<code>{{ c }}</code> {% endfor %}</td><td>{{ f.text }}</td>
<td>{% if f.src %}<audio controls preload="none" src="{{ f.src }}"></audio>{% else %}<span class="muted">n/a</span>{% endif %}</td></tr>{% endfor %}</table></div>
{% else %}<p class="muted">Nothing flagged.</p>{% endif %}
</body></html>
"""


def _rel(report_dir: Path, audio_root: Path, uri: str) -> str:
    rel = os.path.relpath(audio_root / uri, report_dir)
    return rel.replace(os.sep, "/")


def build_report(out_path, rows, *, sidecars=None, rejects=None, mix=None, leakage=None, readback=None,
                 audio_root=None, dataset_hash=None, final_json=None, title="indic-transcribe-data QA report",
                 max_flagged=100) -> dict:
    """Write the report. ``rows``: canonical + quarantine rows; ``sidecars``: ``read_sidecars`` output."""
    out_path = Path(out_path)
    report_dir = out_path.parent.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    audio_root_p = Path(audio_root).resolve() if audio_root else None
    sc_by_ex = {s["example_id"]: s for s in (sidecars or [])}

    decisions = Counter(r["quality"]["decision"] for r in rows)
    eligible = [r for r in rows if r["quality"]["decision"] in ("pass", "warn")]
    splits = sorted({r["grouping"].get("split", "train") for r in eligible}) or ["train"]
    lm: dict = defaultdict(lambda: {"n": 0, "hours": 0.0, "split_hours": defaultdict(float)})
    for r in eligible:
        k = (r["language"]["target_lang"], r["output_mode"])
        lm[k]["n"] += 1
        h = r["audio"]["duration"] / 3600.0
        lm[k]["hours"] += h
        lm[k]["split_hours"][r["grouping"].get("split", "train")] += h
    lang_mode = [{"lang": k[0], "mode": k[1], **v} for k, v in sorted(lm.items())]

    def col(name, fallback=None):
        out = []
        for r in rows:
            s = sc_by_ex.get(r["example_id"])
            v = s.get(name) if s else None
            if v is None and fallback:
                v = fallback(r)
            out.append(v)
        return [v for v in out if v is not None]

    durs = [r["audio"]["duration"] for r in rows]
    snr = col("snr_wada_db")
    clip = col("clip_fraction_hard", lambda r: r["quality"].get("clipping_fraction"))
    speech = col("speech_ratio", lambda r: r["quality"].get("vad_occupancy"))

    def st(v, unit=""):
        d = _dist_stats(v)
        if not d:
            return ""
        return (f'<p class="muted">n={d["n"]} min {d["min"]:.3g} p05 {d["p05"]:.3g} median {d["median"]:.3g} '
                f'p95 {d["p95"]:.3g} max {d["max"]:.3g}</p>')

    code_counts: Counter = Counter()
    for r in rows:
        code_counts.update(r["quality"]["reason_codes"])
    reasons = sorted(((c, severity(c), n, REASON_CODES[c]["description"]) for c, n in code_counts.items()),
                     key=lambda t: (_SEV_RANK[t[1]], -t[2], t[0]))
    rej = None
    if rejects:
        rc = Counter((x.get("reason_code"), x.get("stage")) for x in rejects)
        rej = sorted(((c, s, n) for (c, s), n in rc.items()), key=lambda t: (-t[2], str(t[0])))

    health = [s["health_score"] for s in (sidecars or []) if s.get("health_score") is not None]
    health_text = f"{sum(health) / len(health):.1f} (mean over {len(health)} segments)" if health else "not available"

    flagged_all = []
    for r in rows:
        dec, codes = r["quality"]["decision"], r["quality"]["reason_codes"]
        if dec == "pass":
            continue
        a = r["audio"]
        src = None
        if audio_root_p is not None:
            try:
                src = f"{_rel(report_dir, audio_root_p, a['uri'])}#t={a['start_sample'] / 16000:.3f},{(a['start_sample'] + a['num_samples']) / 16000:.3f}"
            except ValueError:
                src = None
        worst = min((_SEV_RANK[severity(c)] for c in codes), default=4)
        flagged_all.append((worst, r["example_id"], {"example_id": r["example_id"], "lang": r["language"]["target_lang"],
                            "mode": r["output_mode"], "decision": dec, "codes": codes,
                            "text": r["text"]["targets"][r["output_mode"]]["text"][:200], "src": src}))
    flagged_all.sort(key=lambda t: (t[0], t[1]))
    flagged = [f for _, _, f in flagged_all[:max_flagged]]

    from ..text.processor import ROW_TEXT_CODES
    from ..text.realtime_processor import REALTIME_TEXT_CODES
    TEXT_ROW_CODES = ROW_TEXT_CODES + tuple(c for c in REALTIME_TEXT_CODES if c not in ROW_TEXT_CODES)
    text_gate = final_json if final_json and final_json.get("survival") and final_json.get("unk_rates") else None
    fix_all = sorted(((r["example_id"], {"example_id": r["example_id"], "source": r["source"]["source_id"],
                                         "lang": r["language"]["target_lang"], "mode": r["output_mode"],
                                         "codes": [c for c in r["quality"]["reason_codes"] if c in TEXT_ROW_CODES],
                                         "text": r["text"]["targets"][r["output_mode"]]["text"][:200]})
                      for r in rows if r["quality"]["decision"] in ("quarantine", "fail")
                      and any(c in TEXT_ROW_CODES for c in r["quality"]["reason_codes"])), key=lambda t: t[0])
    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined)
    page = env.from_string(TEMPLATE).render(
        title=title, dataset_hash=dataset_hash, n_rows=len(rows), hours_total=sum(durs) / 3600.0,
        decisions=sorted(decisions.items()), health_text=health_text, health_ref=HEALTH_DISPLAY_REFERENCE,
        readback=readback, leakage=(None if leakage is None else {"hard": len(leakage.hard),
                                                                   "review": len(leakage.violations) - len(leakage.hard)}),
        splits=splits, lang_mode=lang_mode,
        hist_duration=histogram_svg(durs, bins=20, label="duration"), stats_duration=st(durs),
        hist_snr=histogram_svg(snr, bins=20, label="snr"), stats_snr=st(snr),
        hist_clip=histogram_svg(clip, bins=20, label="clipping", log_y=True), stats_clip=st(clip),
        hist_speech=histogram_svg(speech, bins=20, lo=0.0, hi=1.0, label="speech ratio"), stats_speech=st(speech),
        reasons=reasons, rejects=rej, text_gate=text_gate, text_fix=[f for _, f in fix_all[:max_flagged]], text_fix_total=len(fix_all), mix=mix, flagged=flagged, flagged_total=len(flagged_all))
    out_path.write_text(page, encoding="utf-8")
    return {"path": str(out_path.name), "bytes": len(page.encode()), "rows": len(rows), "flagged": len(flagged_all)}
