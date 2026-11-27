# indic_transcribe_rt_shim

Overlay that lets the released Indic-Transcribe Realtime `.nemo` load, decode (offline and cache-aware
streaming) and fine-tune on **stock NeMo** (3.0.0 / 3.1.0), without the private fork.

```python
import indic_transcribe_rt_shim            # installs on import; idempotent
from nemo.collections.asr.models import ASRModel
m = ASRModel.restore_from("indic_transcribe_rt.nemo")
m.encoder.set_default_att_context_size([96, 47])
m.set_inference_language("hi")             # optional: slice a plain 257-way single-language model
```

How it works: stock NeMo already ships the prompt model, prompt-index dataset and aggregate tokenizer.
Only "multisoftmax" is missing. The shim puts subclasses under the *stock dotted paths*
(`nemo.collections.asr.modules.{RNNTDecoder,RNNTJoint,ConvASRDecoder}`, the prompt model class, the prompt-index
dataset), so the `target`/`_target_` strings in the `.nemo` and in re-saved checkpoints are unchanged and the
saved file stays loadable by the fork.

Mixed-language batches: set a language context (`model.decoding.set_lang_context(ids)`,
`model.ctc_decoder(..., language_ids=ids)`) or use `set_inference_language`. Training/validation steps are the stock
ones, wrapped in a language-context manager; batches carry a 6th element `language_ids` (emitted by the shim's dataset
when `model.multisoftmax: true`). CUDA-graph RNNT decoding must stay off for mixed-language batches.

State hygiene: `transcribe(..., target_lang=...)` and `set_inference_language` leave the model sliced to one language,
and streaming decodes leave a per-stream language context. `training_step` / `validation_pass` clear both first;
call `model.clear_inference_state()` yourself before reusing a model for anything else. The CTC head raises when a
language context of the wrong batch size is active, instead of scoring all 27 vocabularies.

NeMo versions: the overlay re-states a few stock method bodies, so `install()` refuses any NeMo other than the
releases it was compared against (`TESTED_NEMO`), unless `INDIC_TRANSCRIBE_RT_SHIM_ALLOW_UNTESTED=1`.

Not ported from the fork: OOM / failed-batch skipping in `training_step`, the `MAX_TRANSCRIPT_TOKENS` sample drop in the
dataset, `predict_step` mixed-language plumbing, BLEU under multisoftmax (a null object is used, as in the fork's
validation). See PROVENANCE.md for copied code.
