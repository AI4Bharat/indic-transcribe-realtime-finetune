"""Decoding of the Realtime model: cache-aware STREAMING (the mode the model is served in) and offline.

Both decoders (RNNT, CTC) at any of the seven trained lookaheads. The streaming path follows NeMo's cache-aware
streaming reference loop (``CacheAwareStreamingAudioBuffer`` + ``conformer_stream_step``) with one language per
stream; the offline path is one full-utterance forward under the chunked attention mask. Greedy decoding only;
CUDA-graph RNNT decoding stays off (a captured graph would keep the language ids of the batch it was captured on).

Needs NeMo + torch (imported lazily); a GPU is strongly recommended.
"""
from __future__ import annotations

from pathlib import Path

from ..errors import ConfigError, ModelValidationError
from . import registry as R


def load_model(path: str, *, device: str | None = None, weights: str | None = None, adapter_spec: dict | None = None,
               adapter_dir: str | None = None, allow_untested: bool = False):
    """Restore a Realtime .nemo for inference.

    ``weights``: a Lightning .ckpt / state file loaded strictly on top (``adapter_spec`` when it carries adapters).
    ``adapter_dir``: an adapter-only export applied on top of the base ``path``.
    """
    if adapter_dir:       # checked before torch / NeMo are imported: a package applied to another base fails fast
        check_package_base(path, adapter_dir)
    import torch

    from ..compat import realtime as rt_compat
    from .train import restore
    rt_compat.apply(allow_untested=allow_untested)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = restore(path, map_location="cpu")
    if weights and adapter_dir:
        raise ConfigError("pass either weights or adapter_dir, not both")
    if weights:
        from ..export.nemo_export import load_checkpoint_state
        if adapter_spec:
            from ..models import itf_adapters
            itf_adapters.add_adapters(model, _ns(adapter_spec))
        model.load_state_dict(load_checkpoint_state(weights), strict=True)
    if adapter_dir:
        apply_adapter_package(model, adapter_dir)
    assert_cuda_graphs_off(model)
    return model.to(device=device, dtype=torch.float32).eval()


def check_package_base(base_nemo: str, adapter_dir: str) -> None:
    """An adapter-only package must be applied to the base .nemo it was exported from (``base_model.json`` sha256)."""
    import json

    from ..export.load import PackageLoadError
    from ..models.loader import sha256_file
    meta = Path(adapter_dir) / "base_model.json"
    want = json.loads(meta.read_text()).get("nemo_sha256") if meta.is_file() else None
    if not want:
        raise PackageLoadError(f"{adapter_dir} does not name the sha256 of its base model (base_model.json), so the base "
                               "cannot be checked")
    if sha256_file(base_nemo) != want:
        raise PackageLoadError(f"{base_nemo} is not the base model of this adapter package (expected sha256 {want})")


def _ns(spec: dict):
    from omegaconf import OmegaConf
    return OmegaConf.create({"dim": spec["dim"], "norm": spec.get("norm", "pre"), "dropout": spec.get("dropout", 0.05),
                             "locations": list(spec.get("locations", ["encoder"])),
                             "gate_languages": list(spec.get("gate_languages") or [])})


def apply_adapter_package(model, adapter_dir: str) -> int:
    """Inject adapters described by an adapter-only export and load exactly its tensors. Returns the tensor count."""
    import json

    from safetensors.torch import load_file

    from ..models import itf_adapters
    d = Path(adapter_dir)
    spec = json.loads((d / "adapter_config.json").read_text())
    if not getattr(model, "_itf_adapters_injected", False):
        itf_adapters.add_adapters(model, _ns(spec))
    state = load_file(str(d / "adapter_model.safetensors"))
    rows_file = d / "target_rows.safetensors"
    if spec.get("target_rows") and not rows_file.is_file():
        raise ModelValidationError("adapter package declares trained target-language rows but target_rows.safetensors is missing")
    if rows_file.is_file():
        from .rows import write_target_rows
        write_target_rows(model, load_file(str(rows_file)), spec["target_rows"]["languages"])
    want = {k for k in model.state_dict() if ".adapter_layer." in k}
    if set(state) != want:
        raise ModelValidationError(f"adapter package tensors do not match the injected adapters: "
                                   f"{len(want - set(state))} missing, {len(set(state) - want)} unexpected")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ModelValidationError(f"adapter package has unexpected tensors: {unexpected[:3]}")
    return len(state)


def assert_cuda_graphs_off(model) -> None:
    g = model.cfg.decoding.get("greedy") or {}
    if g.get("use_cuda_graph_decoder", None) is not False:
        raise ModelValidationError("decoding.greedy.use_cuda_graph_decoder must be false for the Realtime model")
    if getattr(getattr(model.decoding, "decoding", None), "use_cuda_graph_decoder", False):
        raise ModelValidationError("the live RNNT decoder has CUDA-graph decoding enabled")


def check_rows(rows: list[dict]) -> None:
    bad = sorted({str(r.get("lang")) for r in rows if r.get("lang") not in R.LANGUAGES})
    if bad:
        raise ConfigError(f"manifest languages {bad} are not Realtime languages {list(R.LANGUAGES)}; every row needs "
                          "`target_lang` (or `lang`) set to one of them: the model has no language identification")


def configure(model, decoder: str, lookahead: int) -> None:
    """Select the decoder and the attention context; drops any earlier inference language state."""
    R.cell_mode(decoder, lookahead)          # validates both
    model.eval()                             # a decode with dropout active is never wanted (a failed NeMo call can leave it on)
    model.clear_inference_state()
    model.encoder.set_default_att_context_size([R.LEFT_CONTEXT, int(lookahead)])
    model.change_decoding_strategy(decoder_type=decoder, verbose=False)
    assert_cuda_graphs_off(model)


def _hyp(h) -> dict:
    """Text and (when the decoder returns them) language-local token ids of one hypothesis."""
    if isinstance(h, str):
        return {"text": h, "token_ids": None}
    ys = getattr(h, "y_sequence", None)
    if ys is not None:
        ys = [int(x) for x in (ys.tolist() if hasattr(ys, "tolist") else ys)]
        if R.VOCAB_PER_LANG in ys:      # NeMo's CTC hypotheses carry the raw frame labels (with blanks): collapse them
            ys = fold_ctc(ys)
    return {"text": getattr(h, "text", "") or "", "token_ids": ys}


def _batches(rows, batch_size):
    for i in range(0, len(rows), batch_size):
        yield rows[i:i + batch_size]


def streaming_decode(model, rows: list[dict], decoder: str, lookahead: int, batch_size: int = 16) -> list[dict]:
    """Cache-aware streaming greedy decode. Returns ``[{"text", "token_ids"}]`` in row order."""
    import torch
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    check_rows(rows)
    configure(model, decoder, lookahead)
    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    out = []
    try:
        for batch in _batches(rows, batch_size):
            for r in batch:
                buf.append_audio_file(r["audio_filepath"], stream_id=-1)
            model.set_inference_prompt_langs([r["lang"] for r in batch], strict=True)
            cache_ch, cache_t, cache_len = model.encoder.get_initial_cache_state(batch_size=len(batch))
            prev_hyps = pred_out = texts = None
            for step, (chunk, chunk_len) in enumerate(iter(buf)):
                with torch.inference_mode():
                    pred_out, texts, cache_ch, cache_t, cache_len, prev_hyps = model.conformer_stream_step(
                        processed_signal=chunk.to(torch.float32), processed_signal_length=chunk_len,
                        cache_last_channel=cache_ch, cache_last_time=cache_t, cache_last_channel_len=cache_len,
                        keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyps, previous_pred_out=pred_out,
                        drop_extra_pre_encoded=0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                        return_transcription=True)
            if texts is None or len(texts) != len(batch):
                raise RuntimeError(f"streaming decode returned {0 if texts is None else len(texts)} hypotheses for {len(batch)} streams")
            out += [_hyp(h) for h in texts]
            buf.reset_buffer()
    finally:
        model.clear_inference_state()
    return out


def _load_audio(path: str, sample_rate: int):
    import soundfile as sf
    a, sr = sf.read(path, dtype="float32")
    if sr != sample_rate:
        raise ConfigError(f"{path}: sample rate {sr} != {sample_rate}; offline decode does not resample")
    return a if a.ndim == 1 else a.mean(1)


def offline_decode(model, rows: list[dict], decoder: str, lookahead: int, batch_size: int = 16) -> list[dict]:
    """Full-utterance greedy decode under the chunked attention mask of ``lookahead`` (no caches)."""
    import torch

    check_rows(rows)
    configure(model, decoder, lookahead)
    dev = next(model.parameters()).device
    langs, pd = list(model.tokenizer.langs), model.cfg.model_defaults.prompt_dictionary
    out = []
    try:
        for batch in _batches(rows, batch_size):
            wavs = [_load_audio(r["audio_filepath"], int(model.cfg.sample_rate)) for r in batch]
            n = torch.tensor([len(w) for w in wavs])
            sig = torch.zeros(len(wavs), int(n.max()))
            for j, w in enumerate(wavs):
                sig[j, :len(w)] = torch.from_numpy(w)
            ids = torch.tensor([langs.index(r["lang"]) for r in batch], device=dev)
            prompt = torch.tensor([int(pd[r["lang"]]) for r in batch], device=dev)
            with torch.inference_mode():
                model.ctc_decoder._active_language_ids = ids      # language-gated adapters read it during the encoder pass
                enc, enc_len = model.forward(input_signal=sig.to(dev), input_signal_length=n.to(dev), prompt_indices=prompt)
                if decoder == "rnnt":
                    model.decoding.set_lang_context(ids)
                    hyps = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=enc_len,
                                                                         return_hypotheses=True)
                else:
                    logp = model.ctc_decoder(encoder_output=enc, language_ids=ids)
                    model.ctc_decoding.set_lang_context(ids)
                    hyps = model.ctc_decoding.ctc_decoder_predictions_tensor(decoder_outputs=logp, decoder_lengths=enc_len,
                                                                            return_hypotheses=True)
                if isinstance(hyps, tuple):
                    hyps = hyps[0]
            out += [_hyp(h) for h in hyps]
    finally:
        model.clear_inference_state()
    return out


def fold_ctc(frames: list[int], blank: int = R.VOCAB_PER_LANG) -> list[int]:
    """Greedy CTC collapse: merge repeats, drop blanks."""
    out, prev = [], None
    for t in frames:
        if t != prev and t != blank:
            out.append(int(t))
        prev = t
    return out


def detokenize(model, local_ids: list[int], lang: str) -> str:
    """Text of language-local token ids: lift to the aggregate id space by the language's vocabulary block."""
    off = list(model.tokenizer.langs).index(lang) * R.VOCAB_PER_LANG
    return model.tokenizer.ids_to_text([int(t) + off for t in local_ids])


def _record_emission(steps: list[int], n_tokens: int, step: int) -> None:
    """``steps[j]`` = index of the chunk after which token ``j`` first existed."""
    while len(steps) < n_tokens:
        steps.append(step)


def streaming_decode_both(model, rows: list[dict], lookahead: int, batch_size: int = 16) -> dict:
    """ONE cache-aware streaming pass that yields both heads' greedy hypotheses and per-token emission chunks.

    The RNNT hypotheses come from NeMo's own stream step. The CTC head reads the same per-chunk encoder output
    (captured after the language prompt is applied), so the encoder, by far the largest cost, runs once.
    Returns ``{"rnnt": [...], "ctc": [...]}``; each item has ``text``, ``token_ids``, ``emit_steps`` (chunk index per
    token) and ``n_steps``. Token-exact agreement with :func:`streaming_decode` is checked in the GPU smokes.
    """
    import torch
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    check_rows(rows)
    configure(model, "rnnt", lookahead)
    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    cap = {}
    orig_prompt = model._apply_prompt_to_encoded

    def _capture(encoded):
        cap["enc"] = orig_prompt(encoded)
        return cap["enc"]

    hook = model.encoder.register_forward_hook(lambda m, a, o: cap.__setitem__("len", o[1]))
    model._apply_prompt_to_encoded = _capture
    out = {"rnnt": [], "ctc": []}
    try:
        for batch in _batches(rows, batch_size):
            for r in batch:
                buf.append_audio_file(r["audio_filepath"], stream_id=-1)
            model.set_inference_prompt_langs([r["lang"] for r in batch], strict=True)
            ids = torch.tensor([R.LANGUAGES.index(r["lang"]) for r in batch], device=next(model.parameters()).device)
            cache_ch, cache_t, cache_len = model.encoder.get_initial_cache_state(batch_size=len(batch))
            prev_hyps = pred_out = texts = None
            frames = [[] for _ in batch]
            emit = {"rnnt": [[] for _ in batch], "ctc": [[] for _ in batch]}
            n_steps = 0
            for step, (chunk, chunk_len) in enumerate(iter(buf)):
                cap.clear()
                with torch.inference_mode():
                    pred_out, texts, cache_ch, cache_t, cache_len, prev_hyps = model.conformer_stream_step(
                        processed_signal=chunk.to(torch.float32), processed_signal_length=chunk_len,
                        cache_last_channel=cache_ch, cache_last_time=cache_t, cache_last_channel_len=cache_len,
                        keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyps, previous_pred_out=pred_out,
                        drop_extra_pre_encoded=0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                        return_transcription=True)
                    if "enc" not in cap or "len" not in cap:
                        raise RuntimeError("could not capture the per-chunk encoder output: this NeMo build's stream step "
                                           "is not the one the single-pass decode was written against")
                    pred = model.ctc_decoder(encoder_output=cap["enc"], language_ids=ids).argmax(dim=-1)
                n_steps = step + 1
                for i in range(len(batch)):
                    frames[i] += [int(x) for x in pred[i, : int(cap["len"][i])].tolist()]
                    _record_emission(emit["ctc"][i], len(fold_ctc(frames[i])), step)
                    _record_emission(emit["rnnt"][i], len(_hyp(texts[i])["token_ids"] or []), step)
            for i, r in enumerate(batch):
                h = _hyp(texts[i])
                out["rnnt"].append({**h, "emit_steps": emit["rnnt"][i][: len(h["token_ids"] or [])], "n_steps": n_steps})
                c = fold_ctc(frames[i])
                out["ctc"].append({"text": detokenize(model, c, r["lang"]), "token_ids": c,
                                   "emit_steps": emit["ctc"][i][: len(c)], "n_steps": n_steps})
            buf.reset_buffer()
    finally:
        hook.remove()
        del model._apply_prompt_to_encoded            # back to the class method
        model.clear_inference_state()
    return out


def transcribe_files(model, paths, lang: str, *, decoder: str = "rnnt", lookahead: int = R.LOOKAHEADS[0], streaming: bool = True,
                     batch_size: int = 8) -> list[str]:
    """Transcripts of 16 kHz audio files in ONE language (the model has no language identification).
    ``streaming=True`` decodes the way the model is served; ``False`` is a full-utterance decode at that lookahead."""
    rows = [{"id": str(i), "audio_filepath": str(p), "lang": lang} for i, p in enumerate(paths)]
    fn = streaming_decode if streaming else offline_decode
    return [h["text"].strip() for h in fn(model, rows, decoder, lookahead, batch_size=batch_size)]
