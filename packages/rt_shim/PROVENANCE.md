# Provenance of copied / derived code

All origin code is Apache-2.0, Copyright (c) NVIDIA CORPORATION (NeMo). The Indic-Transcribe fork only adds hooks to NeMo files.
The package started as a prototype overlay written against that fork; later changes are in this repository's history.
Each file below carries the NeMo Apache-2.0 header.

| shim file | origin | what was taken |
|---|---|---|
| `_modules.py` | fork `nemo/collections/asr/modules/{rnnt.py,conv_asr.py}` (NeMo 3.1.0 base) | multisoftmax constructor args + per-language gather logic (re-expressed as class-swapped final layers); `ConvASRDecoder.forward` body from stock 3.1.0 + fork gather |
| `_joint_forward.py` | stock NeMo 3.1.0 `rnnt.py` `RNNTJoint.forward` (lines 1477-1651) | whole method, + language-context edits from the fork (`sub_lang`, `_lang_ctx`); identical in 3.0.0 |
| `_decoding.py` | fork `parts/submodules/{rnnt,ctc}_decoding.py` | `RNNTBPEDecodingMultisoftmax`, `CTCBPEDecodingMultisoftmax` verbatim; stock `RNNTBPEDecoding/CTCBPEDecoding.__init__` bodies re-stated with `blank_id`; streaming per-sample CTC rotation from release `inference/ms_patch/sitecustomize.py` |
| `_wer.py` | fork `metrics/wer.py` | behaviour only (wrapper, no code copied) |
| `_dataset.py` | fork `data/audio_to_text_lhotse_prompt_index.py` | multisoftmax branch; stock `__getitem__` body re-stated |
| `_mixin.py` | fork `parts/mixins/mixins.py` | `prompt_index_for_lang`, `set_inference_prompt_langs`, per-stream `_apply_prompt_to_encoded` |
| `_model.py` | fork `models/hybrid_rnnt_ctc_bpe_models_prompt.py`, `rnnt_models.py`, `hybrid_rnnt_ctc_models.py` | `_build_decoding_objects`, `set/reset_inference_language`, loss `num_classes` |
