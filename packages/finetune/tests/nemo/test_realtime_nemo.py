"""Realtime checks that need NeMo, the overlay and the released model. Set ITF_RT_MODEL (the .nemo) and
ITF_RT_MANIFEST (JSONL: audio_filepath, lang or target_lang; a few 16 kHz clips in at least 2 languages)."""
import json
import os

import pytest

pytestmark = pytest.mark.nemo
MODEL, MANIFEST = os.environ.get("ITF_RT_MODEL"), os.environ.get("ITF_RT_MANIFEST")
if not (MODEL and MANIFEST):
    pytest.skip("ITF_RT_MODEL / ITF_RT_MANIFEST not set", allow_module_level=True)


@pytest.fixture(scope="module")
def model():
    from indic_transcribe_finetune.realtime import decode as D
    return D.load_model(MODEL)


@pytest.fixture(scope="module")
def rows():
    out = []
    for i, x in enumerate(open(MANIFEST, encoding="utf-8")):
        r = json.loads(x)
        out.append({"id": r.get("id", f"r{i}"), "audio_filepath": r["audio_filepath"], "lang": r.get("target_lang") or r["lang"]})
    return out[:8]


def test_overlay_probe_and_strict_restore(model):
    from indic_transcribe_finetune.compat import realtime as rtc
    from indic_transcribe_finetune.realtime.train import live_model_problems
    assert rtc.probe_overlay() == [] and live_model_problems(model) == []
    for alias, path in model._alias_pairs():
        assert getattr(model, alias) is model.get_submodule(path)


def test_fails_closed_without_language_context(model):
    import torch
    model.clear_inference_state()
    enc = torch.zeros(2, 1024, 5, device=next(model.parameters()).device)
    with pytest.raises(RuntimeError, match="without a language context"):
        model.ctc_decoder(encoder_output=enc)
    with pytest.raises(RuntimeError, match="without a language context"):
        model.joint.joint_net[-1](torch.zeros(2, 1, 1, 640, device=enc.device))
    model.ctc_decoder._active_language_ids = torch.tensor([1, 2, 3], device=enc.device)
    with pytest.raises(RuntimeError, match="3 language ids for a batch of 2|3 entries"):
        model.ctc_decoder(encoder_output=enc)
    model.clear_inference_state()


def test_streaming_leaves_no_language_state_behind(model, rows):
    from indic_transcribe_finetune.realtime import decode as D
    D.streaming_decode(model, rows[:2], "ctc", 0, batch_size=2)
    assert model.ctc_decoder._active_language_ids is None and model.joint._active_language_ids is None
    assert model._inference_prompt_indices is None and model.ctc_decoding._stream_ids is None


@pytest.mark.parametrize("k", [47, 0])
def test_single_pass_decode_equals_the_per_decoder_reference(model, rows, k):
    from indic_transcribe_finetune.realtime import decode as D
    both = D.streaming_decode_both(model, rows, k, batch_size=4)
    for dec in ("rnnt", "ctc"):
        ref = D.streaming_decode(model, rows, dec, k, batch_size=4)
        assert [h["text"] for h in both[dec]] == [h["text"] for h in ref], dec
        if ref[0]["token_ids"] is not None:
            assert [h["token_ids"] for h in both[dec]] == [h["token_ids"] for h in ref], dec
        assert all(len(h["emit_steps"]) == len(h["token_ids"]) and h["emit_steps"] == sorted(h["emit_steps"]) for h in both[dec])


def test_emission_shift_base_vs_base_is_zero(model, rows):
    from indic_transcribe_finetune.realtime import decode as D, emission as E, evaluate as EV
    base = [{**r, "reference": "", "duration": 1.0} for r in rows]
    a, b = D.streaming_decode_both(model, rows, 0, 4), D.streaming_decode_both(model, rows, 0, 4)
    ra = [x for d in ("rnnt", "ctc") for x in EV.condition_rows(base, d, 0, a[d])]
    rb = [x for d in ("rnnt", "ctc") for x in EV.condition_rows(base, d, 0, b[d])]
    g = E.emission_gate(ra, rb)
    assert g["state"] == "pass" and all(s["median_ms"] == 0 and s["p90_ms"] == 0 and s["n_matched_tokens"] > 0 for s in g["conditions"].values())


def test_prompt_index_and_vocabulary_block_are_different_spaces(model):
    from indic_transcribe_finetune.realtime import registry as R
    pd = model.cfg.model_defaults.prompt_dictionary
    assert list(model.tokenizer.langs) == list(R.LANGUAGES)
    assert all(int(pd[l]) == R.PROMPT_INDEX[l] for l in R.LANGUAGES)
    assert any(R.PROMPT_INDEX[l] != i for i, l in enumerate(R.LANGUAGES))


def test_d6_state_dict_is_full_while_sliced_and_checkpoint_resumes(model, tmp_path):
    import torch
    from indic_transcribe_finetune.realtime.rows import alias_problems
    model.set_inference_language("hi")
    try:
        sd = model.state_dict()
        assert alias_problems(sd) == [] and sd["joint.joint_net.2.weight"].shape[0] == 6913
        torch.save({k: v.cpu() for k, v in sd.items()}, tmp_path / "sliced.pt")
    finally:
        model.reset_inference_language()
    model.load_state_dict(torch.load(tmp_path / "sliced.pt"), strict=True)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    sd["_full_joint_out.weight"] = sd["_full_joint_out.weight"] + 1
    with pytest.raises(RuntimeError, match="inconsistent"):
        model.load_state_dict(sd)
    part = {k: v for k, v in model.state_dict().items() if not k.startswith("_full_")}
    model.load_state_dict(part, strict=True)                    # a de-duplicated state gets its twins filled in
    assert model._full_joint_out is model.joint.joint_net[-1]


def test_d6_transcribe_restores_the_previous_slice_state(model, rows, tmp_path):
    model.eval()
    assert model._active_inference_lang is None
    m = tmp_path / "one.jsonl"
    m.write_text(json.dumps({"audio_filepath": rows[0]["audio_filepath"], "duration": 5.0, "text": "", "target_lang": rows[0]["lang"]}))
    try:      # NeMo's own transcribe() path may raise in some builds; either way the slice must be undone
        model.transcribe(str(m), batch_size=1, target_lang=rows[0]["lang"], verbose=False)
    except Exception:  # noqa: BLE001
        pass
    assert model._active_inference_lang is None and model.joint.joint_net[-1] is model._full_joint_out
    # a failed stock transcribe must not leave dropout on (freshly rebuilt metric objects are not network modules)
    import torch
    assert not model.encoder.training and not any(m.training for m in model.modules() if isinstance(m, torch.nn.Dropout))


# ---------------------------------------------------------------- regression tests for the overlay defects D1 to D7
def _two_langs(rows):
    a = rows[0]["lang"]
    b = next(r["lang"] for r in rows if r["lang"] != a)
    return [r for r in rows if r["lang"] == a][:2], [r for r in rows if r["lang"] == b][:2]


def _offline_inputs(model, rows):
    import torch
    from indic_transcribe_finetune.realtime import decode as D
    dev = next(model.parameters()).device
    wavs = [D._load_audio(r["audio_filepath"], 16000) for r in rows]
    n = torch.tensor([len(w) for w in wavs])
    sig = torch.zeros(len(wavs), int(n.max()))
    for j, w in enumerate(wavs):
        sig[j, :len(w)] = torch.from_numpy(w)
    pd = model.cfg.model_defaults.prompt_dictionary
    return sig.to(dev), n.to(dev), torch.tensor([int(pd[r["lang"]]) for r in rows], device=dev)


def test_d1_null_bleu_serves_the_stock_validation_epoch_end(model):
    v = model.bleu._compute_bleu(None, None, None, None)
    assert float(v) == 0.0 and v.device == next(model.parameters()).device


def test_d2_streaming_after_a_slice_uses_each_streams_language(model, rows):
    from indic_transcribe_finetune.realtime import decode as D
    a, b = _two_langs(rows)
    clean = [h["token_ids"] for h in D.streaming_decode(model, b, "ctc", 47, batch_size=2)]
    model.set_inference_language(a[0]["lang"])
    assert [h["token_ids"] for h in D.streaming_decode(model, b, "ctc", 47, batch_size=2)] == clean
    assert model._active_inference_lang is None


def test_d3_stream_languages_never_outlive_a_stream_step(model, rows):
    import torch
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
    a, b = _two_langs(rows)
    model.clear_inference_state()
    model.encoder.set_default_att_context_size([96, 47])
    model.change_decoding_strategy(decoder_type="ctc", verbose=False)
    sig, n, prompt = _offline_inputs(model, b)
    with torch.inference_mode():
        enc_before, len_before = model.forward(input_signal=sig, input_signal_length=n, prompt_indices=prompt)
    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    for r in a:
        buf.append_audio_file(r["audio_filepath"], stream_id=-1)
    model.set_inference_prompt_langs([r["lang"] for r in a], strict=True)
    cache = model.encoder.get_initial_cache_state(batch_size=len(a))
    chunk, chunk_len = next(iter(buf))
    with torch.inference_mode():
        model.conformer_stream_step(processed_signal=chunk, processed_signal_length=chunk_len, cache_last_channel=cache[0],
                                    cache_last_time=cache[1], cache_last_channel_len=cache[2], keep_all_outputs=False,
                                    drop_extra_pre_encoded=0, return_transcription=True)
    # nothing is left installed after the step ...
    assert model.ctc_decoder._active_language_ids is None and model.joint._active_language_ids is None
    assert model.ctc_decoding._stream_ids is None and model.ctc_decoding._ctx_lang_ids is None
    # ... so D3a (same batch size, other language, offline, no context) and the residual case (encoder output computed
    # before the streaming batch, decoded afterwards with no context) raise instead of using language A's vocabulary
    with torch.inference_mode():
        enc, enc_len = model.forward(input_signal=sig, input_signal_length=n, prompt_indices=prompt)
        for e in (enc, enc_before):
            with pytest.raises(RuntimeError, match="without a language context"):
                model.ctc_decoder(encoder_output=e)
        # D3b: an explicit batch-of-1 decode in another language is not overridden by the stream languages
        ids = torch.tensor([list(model.tokenizer.langs).index(b[0]["lang"])], device=enc.device)
        logp = model.ctc_decoder(encoder_output=enc[:1], language_ids=ids)
        model._stream_lang_ids = [list(model.tokenizer.langs).index(r["lang"]) for r in a]     # stream languages still remembered
        model.ctc_decoding.set_lang_context(ids)
        hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(decoder_outputs=logp, decoder_lengths=enc_len[:1], return_hypotheses=True)
        hyp = hyp[0] if isinstance(hyp, tuple) else hyp
        assert model.ctc_decoding._ctx_lang_ids == [int(ids[0])]
    from indic_transcribe_finetune.realtime import decode as D
    got = D._hyp(hyp[0])["token_ids"]
    assert got == D.offline_decode(model, b, "ctc", 47, 2)[0]["token_ids"]      # same batch composition as `enc`
    # a NEW stream session of the same batch size without a new set_inference_prompt_langs() call is refused: the
    # languages of one call serve one session (the step above started it; later steps of it pass previous outputs)
    model._stream_lang_ids = [list(model.tokenizer.langs).index(r["lang"]) for r in a]
    model._stream_langs_fresh = False
    with pytest.raises(RuntimeError, match="new stream session"):
        model.conformer_stream_step(processed_signal=chunk, processed_signal_length=chunk_len, cache_last_channel=cache[0],
                                    cache_last_time=cache[1], cache_last_channel_len=cache[2], keep_all_outputs=False,
                                    drop_extra_pre_encoded=0, return_transcription=True)
    model.set_inference_prompt_langs([r["lang"] for r in a], strict=True)
    with torch.inference_mode():          # positional arguments are recognised as a session start too
        model.conformer_stream_step(chunk, chunk_len, cache[0], cache[1], cache[2], False, None, None, 0, True)
    with pytest.raises(RuntimeError, match="new stream session"):
        model.conformer_stream_step(chunk, chunk_len, cache[0], cache[1], cache[2], False, None, None, 0, True)
    # a stream step for a batch whose languages were not set is refused
    model.clear_inference_state()
    with pytest.raises(RuntimeError, match="set_inference_prompt_langs"):
        model.conformer_stream_step(processed_signal=chunk, processed_signal_length=chunk_len, cache_last_channel=cache[0],
                                    cache_last_time=cache[1], cache_last_channel_len=cache[2])


def _fake_batch(model, langs):
    import torch
    dev = next(model.parameters()).device
    b = len(langs)
    return (torch.zeros(b, 16000, device=dev), torch.full((b,), 16000, device=dev), torch.ones(b, 3, dtype=torch.long, device=dev),
            torch.full((b,), 3, device=dev), torch.zeros(b, dtype=torch.long, device=dev),
            torch.tensor([list(model.tokenizer.langs).index(l) for l in langs], device=dev))


@pytest.mark.parametrize("step", ["training_step", "validation_pass", "predict_step"])
def test_d4_d5_steps_take_the_six_element_batch_unsliced_and_under_a_language_context(model, monkeypatch, step):
    import indic_transcribe_rt_shim._model as M
    seen = {}

    def stub(self, batch, *a, **k):
        seen.update(n=len(batch), sliced=self._active_inference_lang, full=self.joint.joint_net[-1] is self._full_joint_out,
                    ctx=self.joint._active_language_ids.tolist())
        return "ok"
    monkeypatch.setattr(M.Stock, step, stub)
    model.set_inference_language("hi")                                     # D4: a model left sliced
    args = (0, 0) if step != "training_step" else (0,)
    assert getattr(model, step)(_fake_batch(model, ["hi", "ta"]), *args) == "ok"
    tl = list(model.tokenizer.langs)
    assert seen == {"n": 5, "sliced": None, "full": True, "ctx": [tl.index("hi"), tl.index("ta")]}
    assert model.joint._active_language_ids is None                       # and nothing stays installed
    with pytest.raises(ValueError, match="6-tuple"):
        getattr(model, step)(_fake_batch(model, ["hi"])[:5], *args)


def test_d7_dataloader_config_defaults_to_the_language_prompt(model):
    from omegaconf import OmegaConf
    cfg = model._ms_dataloader_config(OmegaConf.create({"use_lhotse": True, "manifest_filepath": "x.json"}))
    assert cfg.default_prompt_mode == "langID" and cfg.multisoftmax is True
    kept = model._ms_dataloader_config(OmegaConf.create({"default_prompt_mode": "unified"}))
    assert kept.default_prompt_mode == "unified"


def test_transcribe_refuses_inputs_it_would_decode_wrongly(model, rows, tmp_path):
    with pytest.raises(ValueError, match="does not take audio file paths"):
        model.transcribe([rows[0]["audio_filepath"]], target_lang=rows[0]["lang"])
    a, b = _two_langs(rows)
    m = tmp_path / "mixed.jsonl"
    m.write_text("\n".join(json.dumps({"audio_filepath": r["audio_filepath"], "duration": 1.0, "text": "", "target_lang": r["lang"]})
                           for r in a + b))
    with pytest.raises(ValueError, match="Split the manifest by language"):
        model.transcribe(str(m), target_lang=a[0]["lang"])
    assert model._active_inference_lang is None


def test_transcribe_files_entry_point(model, rows):
    from indic_transcribe_finetune.realtime import decode as D
    a, _ = _two_langs(rows)
    texts = D.transcribe_files(model, [r["audio_filepath"] for r in a], a[0]["lang"], lookahead=0, batch_size=2)
    assert len(texts) == 2 and all(isinstance(t, str) and t for t in texts)
