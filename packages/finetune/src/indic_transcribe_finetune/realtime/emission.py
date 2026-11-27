"""Emission-delay shift of a fine-tuned model against the base, from streaming decodes (pure Python).

WER is computed on final transcripts, so a model that emits every token a few chunks later scores the same. Each
streaming hypothesis records, per token, the index of the chunk after which the token first existed. Base and
fine-tuned token sequences of the same utterance are aligned (longest matching blocks) and the shift
``chunk_ft - chunk_base`` is taken over matched tokens, in milliseconds (one chunk = (lookahead + 1) x 80 ms).
Null expectation: base against base is exactly 0 for every token. Resolution is one chunk, so at large lookaheads
the metric is coarse; the 80 ms operating point is where it is informative.
"""
from __future__ import annotations

from difflib import SequenceMatcher

#: starting tolerances at the smallest evaluated lookahead: median shift of at most one 80 ms frame, p90 at most four
MEDIAN_TOLERANCE_MS = 80.0
P90_TOLERANCE_MS = 320.0


def token_shifts(base_ids, base_steps, ft_ids, ft_steps) -> list[int]:
    """Chunk-index shifts over the tokens the two hypotheses share (alignment by matching blocks)."""
    if not base_ids or not ft_ids or len(base_ids) != len(base_steps) or len(ft_ids) != len(ft_steps):
        return []
    out = []
    for a, b, n in SequenceMatcher(None, list(base_ids), list(ft_ids), autojunk=False).get_matching_blocks():
        out += [ft_steps[b + i] - base_steps[a + i] for i in range(n)]
    return out


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def condition_stats(base_rows: list[dict], ft_rows: list[dict]) -> dict:
    """Shift statistics for one condition; rows are paired by ``utt_id`` and carry token_ids / emit_steps / n_steps / chunk_ms."""
    ft = {r["utt_id"]: r for r in ft_rows}
    shifts, final_b, final_f, n_tok_b, n_tok_f, chunk = [], 0, 0, 0, 0, None
    for b in base_rows:
        f = ft.get(b["utt_id"])
        if f is None or b.get("emit_steps") is None or f.get("emit_steps") is None:
            continue
        chunk = b["chunk_ms"]
        shifts += [s * chunk for s in token_shifts(b["token_ids"], b["emit_steps"], f["token_ids"], f["emit_steps"])]
        final_b += sum(1 for s in b["emit_steps"] if s == b["n_steps"] - 1)
        final_f += sum(1 for s in f["emit_steps"] if s == f["n_steps"] - 1)
        n_tok_b += len(b["emit_steps"])
        n_tok_f += len(f["emit_steps"])
    if not shifts:
        return {"n_matched_tokens": 0, "median_ms": None, "p90_ms": None, "mean_ms": None, "null_ms": 0.0, "chunk_ms": chunk}
    return {"n_matched_tokens": len(shifts), "median_ms": _quantile(shifts, 0.5), "p90_ms": _quantile(shifts, 0.9),
            "mean_ms": sum(shifts) / len(shifts), "null_ms": 0.0, "chunk_ms": chunk,
            "final_chunk_share_base": final_b / n_tok_b if n_tok_b else None,
            "final_chunk_share_ft": final_f / n_tok_f if n_tok_f else None}


def emission_gate(base_rows: list[dict], ft_rows: list[dict], median_tol_ms: float = MEDIAN_TOLERANCE_MS,
                  p90_tol_ms: float = P90_TOLERANCE_MS) -> dict:
    """Per-condition shift statistics and a gate on the smallest evaluated lookahead of each decoder."""
    modes = sorted({r["mode"] for r in base_rows})
    stats = {m: condition_stats([r for r in base_rows if r["mode"] == m], [r for r in ft_rows if r["mode"] == m]) for m in modes}
    gated = {}
    for m in modes:
        dec, k = m.rsplit("-k", 1)
        if dec not in gated or int(k) < gated[dec][1]:
            gated[dec] = (m, int(k))
    reasons, state = [], "pass"
    for dec, (m, k) in sorted(gated.items()):
        s = stats[m]
        if not s["n_matched_tokens"]:
            state = "insufficient_evidence" if state == "pass" else state
            reasons.append(f"{m}: no per-token emission data (results not produced by the streaming evaluation of this toolkit?)")
        elif s["median_ms"] > median_tol_ms or s["p90_ms"] > p90_tol_ms:
            state = "fail"
            reasons.append(f"{m}: tokens are emitted later than by the base model: median {s['median_ms']:+.0f} ms "
                           f"(tolerance {median_tol_ms:.0f}), p90 {s['p90_ms']:+.0f} ms (tolerance {p90_tol_ms:.0f}); null 0")
    return {"state": state, "reasons": reasons, "conditions": stats,
            "tolerance": {"median_ms": median_tol_ms, "p90_ms": p90_tol_ms, "applies_to": "smallest evaluated lookahead per decoder",
                          "status": "starting values, not calibrated"}}
