# Fine-tuning the Realtime model

Indic-Transcribe Realtime is a cache-aware FastConformer with two heads (RNNT and CTC), a one-hot language prompt and
one 256-token vocabulary per language (27 languages). It is served in streaming mode at one of seven lookaheads.
This page covers what is specific to it. Everything here that was not measured is marked unverified; the status
table at the end is the authority.

## What is different from Core and Flex

| | Core / Flex | Realtime |
|---|---|---|
| Runtime | stock NeMo + small patches | stock NeMo + the overlay package `indic_transcribe_rt_shim` (`packages/rt_shim`) |
| Language | prompt tokens | `target_lang` on every manifest row; there is no language identification |
| Output text | punctuation, digits | letters only (see the data guide); out-of-vocabulary characters become the unknown token |
| Evaluation | offline transcribe | cache-aware streaming, both heads, several lookaheads |
| Model download | `itf fetch-model` | pass a local `.nemo` with `--model` (the Hub repository is not public at the time of this release) |

## Install

`scripts/setup.sh` creates a Python 3.12 virtualenv and installs the three packages, NeMo 3.0.0 from PyPI, the
overlay and the numba pins below (`scripts/install.sh --nemo` does the same inside a virtualenv you already have).
Python 3.12 is required by the pinned `constraints.txt`. The overlay checks, by source hash, that the NeMo functions
it re-states are the ones it was verified against (NeMo 3.0.0 from PyPI and a 3.1.0 source build) and refuses to
install on anything else. NeMo 3.1.0 is not on PyPI and its streaming code needs Python 3.11 or newer.

Training uses NeMo's numba RNNT loss on the GPU. It needs a matching numba, numba-cuda and NVVM: the installers add
the pins in `constraints-realtime.txt` (numba 0.65.1, numba-cuda 0.30.4, nvidia-cuda-nvcc-cu12 12.6.85). numba 0.67
and 0.68 fail in that loss. These pins need numpy below 2.5 (numba-cuda 0.30.4, the latest release, does not import
with numpy 2.5), so the realtime install replaces the numpy 2.5.5 of `constraints.txt` with 2.4.6. The data builder's
contracts and data test suites pass with numpy 2.4.6 as with 2.5.5 (every byte-level and hash-determinism test included).
The same realtime fixture built under both versions gives identical audio, packed shards, manifests, pack index and dataset
hash. The run's provenance records the numpy version (`dependencies.numpy` in each `stage.provenance.json`), so the stage
fingerprints, `FINAL.json` and the attestation's `final_json_sha256` differ between the two builds, as they should: the
attestation does not depend on the numpy version silently. `itf doctor --model <.nemo>` checks the overlay and runs one small RNNT
loss on the GPU, and says how to fix the install when it fails.

## Regimes

| Regime | Trains | Other languages |
|---|---|---|
| `adapter_lang_gated` (default) | encoder adapters that act only on rows of `data.languages`, plus those languages' output rows | **unchanged**: bit-identical outputs, measured by `itf rt-equality` |
| `adapter_linear` | encoder adapters for every language | affected (adapters fire for all languages) |
| `heads_only` | RNNT prediction network, joint, CTC head | affected (shared blank row, LSTM, joint projections) |
| `encoder_top_n` | last N encoder layers, language-prompt projection, heads | affected |
| `full_ft` | everything | affected |

For every regime except `adapter_lang_gated`, nothing may be claimed about the other 26 languages without evaluating
them (`itf certify --all-languages`). In `adapter_lang_gated` everything shared stays frozen, the adapter output is
discarded for rows of other languages, and the output rows of other languages and the shared blank row are restored
after every optimizer step. That restore matters: decoupled weight decay moves the rows of languages that receive no
gradient once learning rate times weight decay is large enough (measured: all 27 blocks moved within 6 steps at
learning rate 1e-4 and weight decay 0.01). At the end of training the run records whether any frozen parameter or
guarded row changed (`run_state.json`, `realtime.isolation`); certification needs that record and the equality
proof on the exported model.

No tokenizer, vocabulary or language-set changes are possible in this version.

## Training

```bash
itf train --regime adapter_lang_gated --preset quickstart_24gb --model indic_transcribe_rt.nemo \
  --set run.name=hi_adapters --set data.manifest_filepath=train.jsonl --set data.validation_manifest=dev.jsonl \
  --set 'data.languages=[hi]' --set data.gate.attestation_path=gate_attestation.json
```

- **Streaming-consistent.** One of the seven attention contexts is drawn per batch (uniform, as in the release) and
  applied to the encoder in both train and eval mode; `run_state.json` records how often each was used. Setting
  `realtime.att_context_probs` specialises the model and stamps the run `lookahead_specialised`.
- **Losses** stay as released: RNNT with FastEmit 0.005 plus CTC with weight 0.3. They cannot be overridden.
- **Validation** runs once per lookahead in `realtime.validation_lookaheads` (default 47 and 0) and the monitored
  `val_wer_avg` is the mean, so the 80 ms operating point takes part in checkpoint selection. This is a
  full-utterance decode under the chunked mask, a proxy: at 80 ms it differs from true streaming decoding, which is
  why the final evaluation is streaming.
- **Optimizer, `full_ft`: the training recipe that produced the released model; not a tuned optimum.** AdamW betas (0.9, 0.98),
  weight decay 0.001, gradient clip 0.5, bf16-mixed, nothing frozen, FastEmit 0.005 and CTC weight 0.3 (from the released model), and
  NeMo's `NoamAnnealing` schedule (inverse square root after warmup) with `optim.lr` as the PEAK rate, 1.5e-4, reached after 50 % of
  `train.max_steps`, then decaying to `optim.sched.min_lr` 1e-6. The toolkit hands NeMo `lr * sqrt(d_model * warmup_steps)` so the
  peak is exactly the stated value; `train.max_steps` is required (warmup is a share of it). The attention context is drawn uniformly
  over the seven released lookaheads per batch, as in the release (that support already existed; nothing changed there). The recipe is
  `calibrated: false`: no run here compared it with other settings, and its effect on held-out WER when fine-tuning on a small set
  has not been measured. Weight decay 0.001 and clip 0.5 are global to this model, so every mode already used the release values; no
  other mode changed.
- **The other modes keep their learning rates, labelled inferred starting value, not measured.** `configs/realtime/recipe/` uses the Core/Flex
  values of the same tier for the analogous regime: 5e-5 for both adapter regimes in the default `mid` tier (1e-4 `low`, 2e-5 `high`),
  the `decoder_only` values for `heads_only` and the `encoder_frozen` values for `encoder_top_n`, on a cosine schedule with warmup.
  None is validated for this model. The one related measurement is on Core, not on this model: at 5e-5, `adapter_linear` did not move dev WER in
  400 steps on a 38 h Kannada run (28.28 % to 28.30 %), most likely because that base model had already seen the data.
- **Averaging.** `itf export --average-top-k [K]` (off by default) exports the plain mean of the K (default 5) checkpoints with the lowest
  `val_wer_avg`, the release practice; see [export](export.md). Its benefit is not measured here.
- **Presets** (24, 48, 80 GB) are unverified on those card sizes.
- **Data sources**: a NeMo JSONL manifest or NeMo tarred shards. Rows need `audio_filepath`, `duration`, `text` and
  `target_lang`. Build them with the data builder (`docs/data/realtime_text.md`): targets are letters and spaces
  only, with the apostrophe kept in as, brx, doi, or, pa and en.
- **Several GPUs.** DDP works through `trainer.devices` (Lightning starts the other ranks) or `itf train --launch
  --cluster torchrun` (a launcher script); the run records the world size and a resume with another world size is
  refused. A flat manifest is read with one sampler seed on every rank (`run.seed`), so the ranks cut the same batch
  sequence and reach the end of an epoch together; tarred shards are per-rank streams and need `train.max_steps`.
  Bucketing (`model_overrides.train_ds.use_bucketing`) is set to non-concurrent on a flat manifest; no preset uses it
  and it is unverified on a GPU. On some clusters NCCL needs `NCCL_NVLS_ENABLE=0`, otherwise the run dies at the first
  broadcast with a CUDA error.
- **Precision.** Presets train in bf16-mixed. All evaluation and parity decoding is fp32: bf16 decoding does not give
  the same transcripts as fp32 (measured on the base model: 1604 of 2160 transcripts identical) and its accuracy
  has not been scored.

## Transcribing a few files

```bash
itf rt-transcribe --model indic_transcribe_rt.nemo --lang hi --lookahead 7 a.wav b.wav
```

16 kHz audio, one language per call (the model has no language identification), cache-aware streaming decode
unless `--offline`. From Python: `realtime.decode.load_model` and `realtime.decode.transcribe_files`.
NeMo's own `model.transcribe([paths])` does not work for this model and the overlay refuses it with this pointer;
`model.transcribe(manifest, target_lang=...)` is refused when the manifest holds other languages.

## Evaluation

```bash
itf eval --model base.nemo --manifest test_hi.jsonl --out eval_base
itf eval --model ft/model.nemo --manifest test_hi.jsonl --out eval_ft
```

One cache-aware streaming pass per lookahead gives both heads' hypotheses. The default lookaheads are 47, 7 and 0
(3840, 640 and 80 ms chunks); `--all-lookaheads` evaluates all seven. Cells are language x decoder x lookahead.
Normalised scores drop apostrophes from references and hypotheses alike; raw scores keep them.
The report also contains the unknown-symbol rate, the rate of hypotheses containing the literal `REDACTED` in any
letter case (it occurs in part of the model's training text), the CTC minus RNNT gap, per-token emission chunks, and a
steady-state check: the same utterances concatenated into streams of at least 60 s, at the largest and smallest
lookahead, because the attention cache holds 7.68 s and short clips never fill it.

Use the same manifest and batch size for the base and the fine-tuned model: batch composition changes padding.

## Certification

```bash
itf export --format nemo --model base.nemo --run-dir runs/hi_adapters --out ft
itf scan ft --gate-out gates_scan.json
itf parity --source base.nemo --exported ft/model.nemo --kind nemo --source-weights runs/hi_adapters/checkpoints/<last>.ckpt \
  --fixtures fixtures.jsonl --gate-out gates_parity.json
itf eval --model ft/model.nemo --manifest test_hi.jsonl --out eval_ft        # and the base into eval_base, as above
itf rt-equality --model base.nemo --ft-model ft/model.nemo --manifest any_clips.jsonl --target-lang hi --out equality.json
itf certify --base-results eval_base/utterances.jsonl --ft-results eval_ft/utterances.jsonl \
  --target-lang hi --run-dir runs/hi_adapters --export ft \
  --gate-file equality.json --gate-file gates_scan.json --gate-file gates_parity.json --gate-file declarations.json --out certify
```

Certification follows the same rules as Core and Flex: the evidence must be about this run and this export.
`--export` re-hashes the export against its `MODEL_PROVENANCE.json`, which must come from `--run-dir` (same `run_id`);
the `itf eval` results must be of the exported model and of its base (read from `eval_report.json`); the gate files of
`itf scan` / `itf parity --gate-out` must name the export, and `declarations.json` (`benchmark_usage_declared`,
`exact_overlap_zero`) must name the run (`"subject": {"run_id": "<run_id from run_state.json>"}`). A gate file cannot
supply a gate that certify computes (`forgetting`, `safety`, `run_manifest_valid`) or mark a gate `not_applicable`.
The `itf rt-equality` result is the one evidence file certify reads into the forgetting gate: it is accepted only as
written by `itf rt-equality` and only about the export being certified (`--ft-model <export>/model.nemo` or
`--ft-adapter-dir <adapter export>`). Without `--export`, or for a proof of a checkpoint or another export, it is
`insufficient_evidence` or `fail`, never a pass. A run stamped with any `*_unverified` flag (gate override, unpinned
model, resume from a checkpoint outside the run, weights from outside the run) never certifies as pass.

The forgetting gate passes only if all of these hold:

1. every target-language cell passes the paired-bootstrap margin test;
2. the other languages are either proven unchanged or all evaluated (`--all-languages`); otherwise the result is
   `insufficient_evidence`. For `adapter_lang_gated` (read from `--run-dir`) "proven unchanged" means both the
   end-of-training isolation record and a passing `itf rt-equality` on the exported model;
3. tokens are not emitted later than by the base model: median shift at most 80 ms and 90th percentile at most
   320 ms at the smallest evaluated lookahead (starting tolerances, not calibrated; base against base is 0);
4. a run with non-uniform lookahead sampling was evaluated at all seven lookaheads;
5. the `REDACTED` literal rate stays under the safety limit (with the other safety checks);
6. on the same long streams (utterances of one language concatenated to at least 60 s, `long_streams.jsonl` written by
   `itf eval` next to `utterances.jsonl`), the fine-tuned model's pooled WER is not worse than the base model's by more
   than the per-cell margin (max(1 pp, 5 % relative); null 0). Without these rows the gate is `insufficient_evidence`.
   The eval report also shows long-stream WER against the same utterances decoded singly; that difference describes the
   model (the released model is itself worse on concatenated clips) and has no null.

## Export and parity

`itf export --format nemo` writes a `.nemo`; `--format adapter` writes the adapters and, for the gated regime, the
trained output rows (`target_rows.safetensors`). Safetensors export is not available for this model.
`itf parity` reloads the export in a clean process and compares token ids and transcripts with the
pre-export checkpoint for RNNT and CTC, offline and streaming, at lookaheads 47 and 0 by default. Fixture rows are
`{"id", "audio_filepath", "lang"}`; at least 20 rows in 3 languages.

Licences: the Indic-Transcribe model weights are distributed under the Indic Open Model License, the same licence and
the same pinned text as the Core and Flex models. They derive from NVIDIA nemotron-3.5-asr-streaming-0.6b (OpenMDW-1.1).
Every export carries both texts separately: `LICENSES/INDIC_OPEN_MODEL_LICENSE.txt` and `LICENSES/OPENMDW_1.1.txt`
(both shipped with this toolkit, sha256 pinned), and a NOTICE with the origin notices. A `--license-dir` whose texts
are not byte-identical to the pinned ones leaves the export UNVERIFIED.

## Status: what was measured

Measured on one H100 node unless stated, with NeMo 3.0.0 from PyPI in a fresh Python 3.12 virtualenv built by
`scripts/setup.sh`, and with a NeMo 3.1.0 source build. "Smoke" means two optimizer steps on 40 utterances (DEV clips of
two languages): it shows the plumbing works, not that a regime improves accuracy.

| Claim | Status |
|---|---|
| `scripts/setup.sh` gives a working install | Measured: fresh Python 3.12 venv, NeMo 3.0.0, overlay, numba pins (numpy 2.4.6); both doctors pass and `itf doctor` ran the RNNT loss on the GPU |
| The released model loads on stock NeMo with the overlay, and decodes exactly like the training fork | Measured on the shipped overlay: streaming transcripts identical to the fork in 2160 of 2160 cases (lookaheads 47 and 0, both heads, 27 languages x 20 clips), on NeMo 3.1.0 and on NeMo 3.0.0, plus 40 of 40 in 4 further cells. A wider matrix (7 lookaheads, 7560 of 7560 identical) was run on the prototype overlay that preceded the shipped one, not on the shipped code; NeMo 3.0.0 was checked at lookaheads 47 and 0 only. Two of the 27 languages (bhb, bgc) have no benchmark audio and were run on Hindi audio under their prompt: mechanics only |
| The overlay computes the same training loss as the fork | Measured: identical at steps 0 and 1 on the same batch |
| Language state cannot leak between decodes (no language context raises; streaming languages last one stream session) | Measured: 18 of 18 NeMo-level regression tests passed on NeMo 3.0.0 and on 3.1.0 on an earlier tree (the first release build); they were not re-run on the final tree |
| Each of the five regimes trains, changes only what it says, exports, and the export decodes like the checkpoint | Smoke on NeMo 3.1.0 (earlier tree, not re-run on the final one), per regime: finite loss, only the expected parameters and rows changed, clean-process decode parity for both heads, offline and streaming, lookaheads 47 and 0, 24 clips in 8 languages. Repeated for all five on NeMo 3.0.0 in a fresh venv built by `scripts/setup.sh`, on the released tree: same result, and no buffer of the model changed (it has no BatchNorm) |
| `adapter_lang_gated` leaves other languages unchanged | Measured after the smoke, on both NeMo versions (3.1.0 on an earlier tree): outputs of the exported model bit-identical to the base for all 25 non-target languages (3 clips each); target languages changed |
| Multi-GPU training and resume | Smoke on NeMo 3.0.0 (fresh venv from `scripts/setup.sh`): `itf train --launch --cluster torchrun` on 2 and on 3 GPUs with `NCCL_NVLS_ENABLE=0`, 12 steps with validation and a checkpoint every 3, across epoch boundaries; every rank killed after the step-9 checkpoint, the same launcher resumed from it and completed, with the world size recorded. Earlier tree: plain `trainer.devices=2`, 8 steps, on both NeMo versions. More than 3 GPUs, several nodes and `--cluster slurm`: not run |
| Evaluation, emission-delay metric, certification run end to end | Measured on 36 DEV utterances (hi, ta), both NeMo versions (3.1.0 on an earlier tree). Emission shift of the smoke model against the base: median 0 ms at every lookahead |
| Certification of one export of one run | Smoke on NeMo 3.0.0: `itf export`, `itf scan --gate-out`, `itf parity --gate-out`, `itf eval` of base and export, `itf rt-equality` on the export and `itf certify --run-dir --export` with those gate files ran; the scan, parity and equality evidence was accepted as being about that export, and certification did not pass, as it must for a smoke run stamped with a gate override. A run that certifies as pass has not been produced |
| Long streams | **Checked on one earlier tree and a small sample; small drift, gate kept.** Run on NeMo 3.1.0 with the code of an earlier build (not the final tree), Hindi and Tamil only, 10 training steps. Other languages and longer runs were not tested. A larger check (Hindi and Tamil DEV rows, 20 streams of at least 60 s per language, 3 seeds per variant, 10 training steps, references are the human transcripts) measured fine-tuned minus base on the same streams (null 0). Default regime, mean over seeds (spread): RNNT +0.59 pp (0.52) at the largest lookahead and +0.98 pp (0.57) at the smallest; CTC +1.24 (0.46) and +1.79 (0.32). With `realtime.train_target_rows=false` (adapters only): RNNT +0.15 (0.42) and +0.32 (1.04); CTC +0.84 (0.19) and +1.08 (0.30). Per-utterance WER moved by less than 0.4 pp in both. The +3.3 to +6.8 pp seen earlier on three streams did not reproduce. Training the output rows adds about 0.4 to 0.7 pp on long streams, which three seeds do not resolve from zero for RNNT; CTC drifts on long streams with adapters only too. The default stays `train_target_rows: true`; `itf certify` gates every run on its own long streams against the base |
| Not verified at all | Tarred data and length bucketing on a GPU; the CI tokenizer job on GitHub Actions; `scripts/fetch_tokenizers.py` against the Hub; NeMo 3.1.0 on the final tree (its results above are from earlier code); the smokes are 2 steps each, so "only the expected tensors changed" says nothing about longer runs |
| Any regime improves word error rate | **Not measured.** No fine-tune has been run to convergence with this toolkit |
| Learning rates, step counts, memory presets | **Uncalibrated** (every recipe says `calibrated: false`): `full_ft` is the training recipe that produced the released model, not a tuned optimum; the other modes are inferred starting values, not measured. Peak memory in the final-tree smokes on NeMo 3.0.0 (at most 16 cuts per batch, bf16, `quickstart_80gb` profile): 3.66 GB heads only, 5.57 GB top 4 encoder layers, 9.51 to 10.19 GB adapters, 16.11 GB full. The `quickstart_24gb` and 48 GB presets were not run, on a 24 GB card or any other |
| Emission-delay tolerances (80 ms median, 320 ms p90) and the long-stream margin | **Not calibrated** |
| bf16 decoding accuracy | **Not scored**; evaluation is fp32 |
| NeMo versions other than 3.0.0 and the 3.1.0 build checked | Refused by the overlay's source-hash check |
| Licence closure of exports | **Same mechanism as Core and Flex.** Every export carries the Indic Open Model License (weights) and the OpenMDW-1.1 agreement with the NVIDIA origin notice, each byte-checked against a pinned sha256; the packaged texts close it. |
| Model download by name | Works only for accounts with access: the Hub repository is not public yet |
