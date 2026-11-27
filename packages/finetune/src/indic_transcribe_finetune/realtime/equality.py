"""Proof that a fine-tuned Realtime model is unchanged on non-target languages: bit-identical outputs.

No data in the other languages is needed. What a language changes in this model is the prompt index, the vocabulary
block and (for gated adapters) whether adapters fire; the audio can be anything. So the same few clips are run
under every non-target language id through the base and the fine-tuned model, with identical batches, and the
outputs are compared with ``torch.equal``: prompted encoder output, CTC log-probabilities and RNNT greedy token
ids (full-utterance, at each lookahead), plus both heads' token ids from a cache-aware streaming pass.

Null expectation: a fine-tune that touches anything shared (blank row, prediction network, joint projections,
prompt projection, ungated adapters, encoder) fails this for every language; only the language-gated regime is
built to pass. As a control the target languages are probed too and reported as changed or not.
Needs NeMo + torch; a GPU makes it take seconds.
"""
from __future__ import annotations

from . import registry as R

SCHEMA = "itf.realtime-equality/v1"
GATE = "other_languages_unchanged"


def is_equality_proof(path) -> bool:
    """True for a JSON file written by ``itf rt-equality`` (its ``schema``); every other ``--gate-file`` goes through the
    gate-file rules of ``guards.publish`` (a hand-written ``{"other_languages_unchanged": ...}`` is refused there)."""
    import json
    from pathlib import Path
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("schema") == SCHEMA and isinstance(doc.get(GATE), dict)


def bind_proof(paths, export_dir) -> dict | None:
    """The equality proof certify may use, bound to the export being certified like any export gate file: it must name
    that export (``subject.export_provenance_sha256``, written by ``itf rt-equality --ft-model <export>/...``). Without
    ``--export``, unnamed, or a proof file about another export, the proof can only make the gate worse: insufficient
    evidence, or fail. Several proofs: the worst stands. None when no proof was given."""
    import json
    from pathlib import Path

    from ..export.provenance import export_subject
    from ..guards.publish import _worse
    if not paths:
        return None
    want = (export_subject(export_dir) or {}).get("export_provenance_sha256") if export_dir else None
    out = None
    for p in paths:
        doc = json.loads(Path(p).read_text())
        g = doc[GATE]
        g = {"state": g.get("state") if g.get("state") in ("pass", "fail", "insufficient_evidence") else "insufficient_evidence",
             "reasons": [str(r) for r in g.get("reasons") or []]}
        named = (doc.get("subject") or {}).get("export_provenance_sha256")
        name = Path(p).name
        if not want:
            g = _worse(g, "insufficient_evidence", f"{name}: pass --export <export dir> so certify can check that this "
                       "logits-equality proof is about the export being certified")
        elif not named:
            g = _worse(g, "insufficient_evidence", f"{name} names no export: run `itf rt-equality --ft-model "
                       "<export dir>/model.nemo` (or --ft-adapter-dir <adapter export>) on the export being certified")
        elif named != want:
            g = _worse(g, "fail", f"{name} is a logits-equality proof about another export (provenance sha256 "
                       f"{named[:12]}, certified export {want[:12]})")
        if out is None or {"fail": 3, "insufficient_evidence": 2, "pass": 1}[g["state"]] > \
                {"fail": 3, "insufficient_evidence": 2, "pass": 1}[out["state"]]:
            out = g
    return out


def forward_outputs(model, rows: list[dict], lookahead: int) -> dict:
    """Prompted encoder output, CTC log-probs and RNNT greedy ids for one batch (full-utterance, chunked mask)."""
    import torch

    from . import decode as D
    D.configure(model, "rnnt", lookahead)
    dev = next(model.parameters()).device
    langs, pd = list(model.tokenizer.langs), model.cfg.model_defaults.prompt_dictionary
    wavs = [D._load_audio(r["audio_filepath"], int(model.cfg.sample_rate)) for r in rows]
    n = torch.tensor([len(w) for w in wavs])
    sig = torch.zeros(len(wavs), int(n.max()))
    for j, w in enumerate(wavs):
        sig[j, :len(w)] = torch.from_numpy(w)
    ids = torch.tensor([langs.index(r["lang"]) for r in rows], device=dev)
    prompt = torch.tensor([int(pd[r["lang"]]) for r in rows], device=dev)
    try:
        with torch.inference_mode():
            model.ctc_decoder._active_language_ids = ids
            enc, enc_len = model.forward(input_signal=sig.to(dev), input_signal_length=n.to(dev), prompt_indices=prompt)
            logp = model.ctc_decoder(encoder_output=enc, language_ids=ids)
            model.decoding.set_lang_context(ids)
            hyps = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=enc_len, return_hypotheses=True)
            hyps = hyps[0] if isinstance(hyps, tuple) else hyps
        return {"encoder": enc.float().cpu(), "ctc_log_probs": logp.float().cpu(),
                "rnnt_ids": [D._hyp(h)["token_ids"] for h in hyps]}
    finally:
        model.clear_inference_state()


def _same(a: dict, b: dict) -> dict:
    import torch
    return {"encoder": bool(a["encoder"].shape == b["encoder"].shape and torch.equal(a["encoder"], b["encoder"])),
            "ctc_log_probs": bool(a["ctc_log_probs"].shape == b["ctc_log_probs"].shape
                                  and torch.equal(a["ctc_log_probs"], b["ctc_log_probs"])),
            "rnnt_ids": a["rnnt_ids"] == b["rnnt_ids"]}


def probe_languages(base_model, ft_model, clips: list[dict], languages, lookaheads=(R.LOOKAHEADS[0], R.LOOKAHEADS[-1]),
                    streaming: bool = True) -> dict:
    """Per language: is every compared output identical between the two models? ``clips`` supply audio only."""
    from . import decode as D
    out = {}
    for lang in languages:
        rows = [{"id": f"{c.get('id', i)}", "audio_filepath": c["audio_filepath"], "lang": lang} for i, c in enumerate(clips)]
        checks = {}
        for k in lookaheads:
            s = _same(forward_outputs(base_model, rows, k), forward_outputs(ft_model, rows, k))
            checks.update({f"{name}@k{k}": v for name, v in s.items()})
            if streaming:
                a, b = D.streaming_decode_both(base_model, rows, k, len(rows)), D.streaming_decode_both(ft_model, rows, k, len(rows))
                for dec in R.DECODERS:
                    checks[f"streaming_{dec}_ids@k{k}"] = [h["token_ids"] for h in a[dec]] == [h["token_ids"] for h in b[dec]]
        out[lang] = {"identical": all(checks.values()), "checks": checks}
    return out


def equality_report(base_model, ft_model, clips: list[dict], target_langs, lookaheads=(R.LOOKAHEADS[0], R.LOOKAHEADS[-1]),
                    streaming: bool = True, probe=probe_languages) -> dict:
    """Gate record ``{other_languages_unchanged: {state, reasons}}`` plus the per-language detail."""
    targets = [l for l in R.LANGUAGES if l in set(target_langs)]
    if not targets or len(targets) != len(set(target_langs)):
        raise ValueError(f"target languages must be a non-empty subset of {list(R.LANGUAGES)}; got {list(target_langs)}")
    if not clips:
        raise ValueError("at least one audio clip is needed")
    others = [l for l in R.LANGUAGES if l not in targets]
    res = probe(base_model, ft_model, clips, others, lookaheads, streaming)
    control = probe(base_model, ft_model, clips, targets, lookaheads, False)
    changed = [l for l in others if not res[l]["identical"]]
    reasons = []
    if changed:
        bad = sorted({c for l in changed for c, ok in res[l]["checks"].items() if not ok})
        reasons.append(f"{len(changed)} of {len(others)} non-target languages differ from the base model ({changed}); "
                       f"differing outputs: {bad}. Null for a fine-tune that touches shared parameters: all differ.")
    unchanged_targets = [l for l in targets if control[l]["identical"]]
    warnings = [f"target language(s) {unchanged_targets} are ALSO identical to the base: the fine-tune changed nothing for them"] \
        if unchanged_targets else []
    return {"schema": SCHEMA, GATE: {"state": "fail" if changed else "pass", "reasons": reasons},
            "method": "torch.equal on prompted encoder output and CTC log-probs, RNNT greedy ids, streaming token ids of both heads",
            "n_clips": len(clips), "lookaheads": [int(k) for k in lookaheads], "target_languages": targets,
            "other_languages": res, "target_control": control, "warnings": warnings}
