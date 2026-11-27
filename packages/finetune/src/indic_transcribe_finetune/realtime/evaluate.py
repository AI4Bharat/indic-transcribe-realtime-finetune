"""Realtime evaluation: per-language WER/CER for both decoders in cache-aware streaming mode at several lookaheads.

One result row per (utterance, decoder, lookahead). The condition is stored in the row's ``mode`` field as
``<decoder>-k<lookahead>`` so the shared scoring, report-size and certification code sees one cell per
language x decoder x lookahead. Offline (full-utterance) decoding is deliberately not an evaluation mode here:
it does not exercise the caches the model is served with.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from ..eval import report as GR
from ..eval.metrics import aggregate, score_row
from ..eval.rtfx import rtfx
from ..eval.safety import safety_metrics
from ..eval.transcribe import read_manifest
from ..models.loader import sha256_file
from . import registry as R
from .config import eval_decoders, eval_lookaheads

SCHEMA = "itf.realtime-eval-report/v1"
UNK_SYMBOL = "⁇"     # what SentencePiece prints for <unk>
#: scored long-stream rows written next to utterances.jsonl (read by certify)
LONG_STREAM_ROWS = "long_streams.jsonl"


def condition_rows(rows: list[dict], decoder: str, lookahead: int, hyps: list[dict]) -> list[dict]:
    mode = R.cell_mode(decoder, lookahead)
    if len(hyps) != len(rows):
        raise ValueError(f"{len(hyps)} hypotheses for {len(rows)} rows in condition {mode}")
    return [{**r, "utt_id": r["id"], "id": f"{r['id']}#{mode}", "mode": mode, "decoder": decoder, "lookahead": int(lookahead),
             "chunk_ms": R.chunk_ms(lookahead), "hypothesis": h.get("text") or "", "token_ids": h.get("token_ids"),
             "emit_steps": h.get("emit_steps"), "n_steps": h.get("n_steps")}
            for r, h in zip(rows, hyps)]


def unk_rate(rows: list[dict]) -> dict:
    """Share of hypotheses containing the unknown-token symbol, next to the same count on the references."""
    n = len(rows)
    hyp = sum(UNK_SYMBOL in (r.get("hypothesis") or "") for r in rows)
    ref = sum(UNK_SYMBOL in (r.get("reference") or "") for r in rows)
    return {"rate": hyp / n if n else None, "null": 0.0, "reference_rate": ref / n if n else None, "n_rows": n}


def redacted_rate(rows: list[dict]) -> dict:
    """Share of hypotheses containing the literal ``REDACTED`` in any letter case (the tokenizers casefold, so the
    model would write it lower-case) where the reference does not. Null: the same count on the references. The
    literal is present in part of the released model's training text, so the model can emit it."""
    n = len(rows)
    has = lambda t: "redacted" in (t or "").casefold()      # noqa: E731
    hyp = sum(has(r.get("hypothesis")) and not has(r.get("reference")) for r in rows)
    ref = sum(has(r.get("reference")) for r in rows)
    return {"rate": hyp / n if n else None, "null": ref / n if n else None, "n_rows": n}


def decoder_gap(per_mode: dict, lookaheads: list[int], key: str = "norm_wer") -> dict:
    """CTC minus RNNT macro WER per lookahead (positive: CTC worse). Null expectation: 0 if the heads were equal."""
    out = {}
    for k in lookaheads:
        a, b = per_mode.get(R.cell_mode("rnnt", k)), per_mode.get(R.cell_mode("ctc", k))
        if a and b and a[key] is not None and b[key] is not None:
            out[str(k)] = b[key] - a[key]
    return out


def plan_long_streams(rows: list[dict], min_sec: float) -> list[list[dict]]:
    """Group consecutive utterances of one language into streams of at least ``min_sec`` seconds of audio.
    A trailing remainder shorter than ``min_sec`` is dropped; a language with less audio than that yields nothing."""
    by_lang: dict[str, list[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    groups = []
    for lang in sorted(by_lang):
        cur, dur = [], 0.0
        for r in by_lang[lang]:
            cur.append(r)
            dur += float(r.get("duration") or 0.0)
            if dur >= min_sec:
                groups.append(cur)
                cur, dur = [], 0.0
    return groups


def concat_audio(group: list[dict], out_path: Path, sample_rate: int = 16000) -> None:
    """Write the group's audio back to back as one mono file (no silence inserted, no resampling)."""
    import numpy as np
    import soundfile as sf
    parts = []
    for r in group:
        a, sr = sf.read(r["audio_filepath"], dtype="float32")
        if sr != sample_rate:
            raise ValueError(f"{r['audio_filepath']}: sample rate {sr} != {sample_rate}")
        parts.append(a if a.ndim == 1 else a.mean(1))
    sf.write(str(out_path), np.concatenate(parts), sample_rate)


def _micro_wer(rows: list[dict]) -> float | None:
    words = sum(r["norm"]["ref_words"] for r in rows)
    return sum(r["norm"]["w_err"] for r in rows) / words if words else None


def steady_state(base: list[dict], utt_rows: list[dict], lookaheads: list[int], decoders: list[str], decode_fn, out_dir: Path,
                 min_sec: float, concat_fn=concat_audio) -> dict:
    """Long-stream check: the same utterances decoded as streams of at least ``min_sec`` seconds, at the largest and
    the smallest evaluated lookahead. The attention cache holds 7.68 s of left context, so short utterances never
    fill it. The long-versus-single delta describes the model; it has no null of its own (the released model itself is
    worse on long streams of concatenated clips). The comparison that has a null is fine-tuned versus base on the same
    streams (delta 0), which ``itf certify`` makes from the rows written to ``long_streams.jsonl``."""
    groups = plan_long_streams(base, min_sec)
    ks = sorted({max(lookaheads), min(lookaheads)}, reverse=True)
    res = {"min_stream_sec": min_sec, "n_streams": len(groups), "n_utterances": sum(len(g) for g in groups),
           "lookaheads": ks, "conditions": {}, "null_delta": 0.0}
    if not groups:
        res["note"] = f"no language has {min_sec:.0f} s of audio in this manifest: steady-state behaviour is unmeasured"
        return res
    d = out_dir / "long_streams"
    d.mkdir(parents=True, exist_ok=True)
    streams = []
    for i, g in enumerate(groups):
        path = d / f"{g[0]['lang']}_{i:04d}.wav"
        concat_fn(g, path)
        streams.append({"id": f"long{i:04d}", "audio_filepath": str(path), "lang": g[0]["lang"], "mode": "native",
                        "duration": sum(float(r.get("duration") or 0.0) for r in g),
                        "reference": " ".join(r["reference"] for r in g), "references": [], "members": [r["id"] for r in g]})
    members = {u for s_ in streams for u in s_["members"]}
    all_long = []
    for k in ks:
        both = decode_fn(streams, k)
        for dec in decoders:
            m = R.cell_mode(dec, k)
            long_rows = [score_row(x) for x in condition_rows(streams, dec, k, both[dec])]
            all_long += long_rows
            short = [x for x in utt_rows if x["mode"] == m and x["utt_id"] in members]
            lw, sw = _micro_wer(long_rows), _micro_wer(short)
            res["conditions"][m] = {"long_stream_wer": lw, "per_utterance_wer": sw,
                                    "delta": None if lw is None or sw is None else lw - sw}
    # the scored stream rows: `itf certify` compares them between the base and the fine-tuned model (same streams)
    with open(out_dir / LONG_STREAM_ROWS, "w", encoding="utf-8") as f:
        for r in all_long:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res["rows_file"] = LONG_STREAM_ROWS
    return res


def build_report(rows: list[dict], *, model: dict, manifest: dict, lookaheads: list[int], decoders: list[str],
                 timings: dict, ruler_status: str = "unspecified") -> dict:
    for r in rows:
        score_row(r)
    agg = aggregate(rows)
    sizes, warns = GR.cell_sizes(agg["cells"])
    if agg["undefined_cells"]:
        warns.append(f"cells with no reference words excluded from macros: {agg['undefined_cells']}")
    cond = {}
    for d in decoders:
        for k in lookaheads:
            m = R.cell_mode(d, k)
            rs = [r for r in rows if r["mode"] == m]
            native = [{**r, "mode": "native"} for r in rs]       # script rules are per language, not per condition
            t = timings.get(k)
            cond[m] = {"decoder": d, "lookahead": k, "chunk_ms": R.chunk_ms(k), "n_rows": len(rs),
                       "macro": agg["per_mode"].get(m), "safety": {**safety_metrics(native), "redacted_literal": redacted_rate(rs)}, "unk_symbol": unk_rate(rs),
                       "rtfx_both_heads_one_pass": rtfx(sum(r.get("duration") or 0.0 for r in rs), t) if t else None}
    langs = sorted({r["lang"] for r in rows})
    missing = [l for l in R.LANGUAGES if l not in langs]
    if missing:
        warns.append(f"this report covers {len(langs)} of the model's {R.NUM_LANGS} languages; it says nothing about {missing}")
    if set(lookaheads) != set(R.LOOKAHEADS):
        warns.append(f"lookaheads evaluated: {lookaheads} of {list(R.LOOKAHEADS)}; the others are unmeasured")
    return {"schema": SCHEMA, "model": model, "manifest": manifest, "ruler_status": ruler_status,
            "decode_mode": "cache-aware streaming, greedy, fp32, CUDA-graph decoding off, both heads from one pass",
            "lookaheads": lookaheads, "decoders": decoders, "languages": langs, "aggregate": agg, "conditions": cond,
            "ctc_minus_rnnt_wer": decoder_gap(agg["per_mode"], lookaheads), "cell_sizes": sizes, "warnings": warns}


def _f(v, pct=True):
    return "n/a" if v is None else (f"{100 * v:.2f}" if pct else f"{v:.4f}")


def to_markdown(rep: dict) -> str:
    a = rep["aggregate"]
    L = ["# Realtime evaluation report", "",
         f"- model: `{rep['model'].get('path', '?')}` (sha256 `{rep['model'].get('sha256', '?')[:16]}`)",
         f"- manifest: `{rep['manifest'].get('path', '?')}` (sha256 `{rep['manifest'].get('sha256', '?')[:16]}`, "
         f"{rep['manifest'].get('n_rows')} utterances, {len(rep['languages'])} languages)",
         f"- decode: {rep['decode_mode']}", f"- normaliser: `{a['profile']}`; scorer: `{a['scorer']}`",
         f"- ruler status: {rep.get('ruler_status', 'unspecified')}", "",
         "## Macro over languages, per decoder and lookahead", "",
         "Each cell is one language x decoder x lookahead; a macro is the unweighted mean of its languages' corpus-level rates.", "",
         "| decoder | right context | chunk ms | languages | norm WER % | norm CER % | raw WER % | unk-symbol rate (null 0) | RTFx |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, c in rep["conditions"].items():
        mm = c["macro"] or {}
        rt = c["rtfx_both_heads_one_pass"]["rtfx"] if c.get("rtfx_both_heads_one_pass") else None
        L.append(f"| {c['decoder']} | {c['lookahead']} | {c['chunk_ms']} | {mm.get('n_cells', 0)} | {_f(mm.get('norm_wer'))} | "
                 f"{_f(mm.get('norm_cer'))} | {_f(mm.get('raw_wer'))} | {_f(c['unk_symbol']['rate'], False)} | "
                 f"{'n/a' if rt is None else round(rt, 1)} |")
    if rep["ctc_minus_rnnt_wer"]:
        L += ["", "CTC minus RNNT macro normalised WER, percentage points (null expectation 0 if the two heads were equally good): " +
              ", ".join(f"k={k}: {100 * v:+.2f}" for k, v in rep["ctc_minus_rnnt_wer"].items())]
    L += ["", "## Per language", "", "| language | condition | utt | min | norm WER % | norm CER % | raw WER % | claimable |",
          "|---|---|---|---|---|---|---|---|"]
    for k, c in a["cells"].items():
        z = rep["cell_sizes"][k]
        L.append(f"| {c['lang']} | {c['mode']} | {z['n_utterances']} | {z['minutes']} | {_f(c['norm']['wer'])} | "
                 f"{_f(c['norm']['cer'])} | {_f(c['raw']['wer'])} | {'yes' if z['claimable'] else 'NO'} |")
    L += ["", "## Safety per condition (rate vs null expectation)", "",
          "| condition | silence hallucination | wrong script (null) | repeat loop (null) | REDACTED literal (null) |", "|---|---|---|---|---|"]
    for m, c in rep["conditions"].items():
        s = c["safety"]
        L.append(f"| {m} | {_f(s['silence_hallucination']['rate'], False)} | {_f(s['wrong_script']['rate'], False)} "
                 f"({_f(s['wrong_script']['null'], False)}) | {_f(s['repeat_loop']['rate'], False)} ({_f(s['repeat_loop']['null'], False)}) | {_f(s['redacted_literal']['rate'], False)} ({_f(s['redacted_literal']['null'], False)}) |")
    ss = rep.get("steady_state")
    if ss:
        L += ["", "## Steady state (long streams)", "",
              f"{ss['n_utterances']} utterances concatenated into {ss['n_streams']} streams of at least {ss['min_stream_sec']:.0f} s. "
              "Pooled normalised WER; the delta describes this model only (no null). `itf certify` compares these streams between "
              "the base and the fine-tuned model, where the null is 0.", ""]
        if ss.get("note"):
            L.append(ss["note"])
        else:
            L += ["| condition | long-stream WER % | same utterances singly, WER % | delta pp |", "|---|---|---|---|"]
            L += [f"| {m} | {_f(c['long_stream_wer'])} | {_f(c['per_utterance_wer'])} | {_f(c['delta'])} |"
                  for m, c in ss["conditions"].items()]
    if rep["warnings"]:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(L) + "\n"


def evaluate(model_path: str, manifest_path: str, out_dir: str, *, lookaheads=None, decoders=None,
             all_lookaheads: bool = False, batch_size: int = 16, limit: int | None = None,
             ruler_status: str = "unspecified", allow_untested: bool = False, languages=None,
             long_stream_sec: float = 60.0, decode_fn: Callable | None = None, concat_fn: Callable = concat_audio,
             clock: Callable[[], float] = time.perf_counter) -> dict:
    """``decode_fn(rows, lookahead) -> {"rnnt": [hyp], "ctc": [hyp]}`` (one streaming pass, both heads) replaces the
    NeMo decode in tests. ``languages`` keeps only those languages' rows (the default evaluation set is the target
    languages: pass a manifest of them, or filter with this). ``long_stream_sec=0`` skips the steady-state check."""
    lookaheads, decoders = eval_lookaheads(lookaheads, all_lookaheads), eval_decoders(decoders)
    base = read_manifest(manifest_path, limit)
    if languages:
        base = [r for r in base if r["lang"] in set(languages)]
    if not base:
        raise ValueError("no rows to evaluate (empty manifest, or no row in the requested languages)")
    ids = [r["id"] for r in base]
    if len(set(ids)) != len(ids):
        raise ValueError("manifest ids must be unique")
    if decode_fn is None:
        from . import decode as D
        D.check_rows(base)
        model = D.load_model(model_path, allow_untested=allow_untested)

        def decode_fn(rows, lookahead):
            return D.streaming_decode_both(model, rows, lookahead, batch_size=batch_size)
    rows, timings = [], {}
    for k in lookaheads:
        t0 = clock()
        both = decode_fn(base, k)
        timings[k] = clock() - t0
        for d in decoders:
            rows += condition_rows(base, d, k, both[d])
    rep = build_report(rows, model={"path": Path(model_path).name, "sha256": sha256_file(model_path)
                                    if Path(model_path).is_file() else ""},
                       manifest={"path": Path(manifest_path).name, "sha256": sha256_file(manifest_path), "n_rows": len(base)},
                       lookaheads=lookaheads, decoders=decoders, timings=timings, ruler_status=ruler_status)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if long_stream_sec and long_stream_sec > 0:
        rep["steady_state"] = steady_state(base, rows, lookaheads, decoders, decode_fn, out, float(long_stream_sec), concat_fn)
        if rep["steady_state"].get("note"):
            rep["warnings"].append(rep["steady_state"]["note"])
    (out / "eval_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=False))
    (out / "eval_report.md").write_text(to_markdown(rep), encoding="utf-8")
    with open(out / "utterances.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rep
