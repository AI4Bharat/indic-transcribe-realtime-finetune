# indic-transcribe-realtime-finetune

Fine-tuning toolkit for **Indic-Transcribe Realtime**: a cache-aware FastConformer ASR model with RNNT and CTC
heads, 27 languages, one 256-token vocabulary per language, served in streaming mode at lookaheads from 80 ms to
3840 ms.

This is an early release. Read the status section before relying on anything: several parts are unverified, and no
fine-tune made with this toolkit has yet been shown to improve word error rate.

## What it does

- **Loads the released model on stock NVIDIA NeMo** through a small overlay package (`packages/rt_shim`), with a
  source-hash check of the NeMo functions it depends on.
- **Five fine-tuning regimes.** The default, `adapter_lang_gated`, changes the model only for the languages you
  train on: every other language keeps bit-identical outputs, and `itf rt-equality` measures that. The other four
  (`adapter_linear`, `heads_only`, `encoder_top_n`, `full_ft`) touch parameters shared by all languages.
- **Streaming-consistent training**: one of the seven lookaheads per batch, the released loss settings, validation
  at both the largest and the smallest lookahead.
- **Streaming evaluation**: per-language WER and CER for both heads in cache-aware streaming mode, per-token emission
  delay against the base model, and a long-stream check.
- **Certification** that refuses to pass without evidence for the languages you did not train on, and that compares
  the fine-tuned model with the base on long streams.
- **Export** to `.nemo` or an adapter package, with clean-process decode parity.

## Install

```bash
scripts/setup.sh                 # Python 3.12 venv in .venv: contracts, data builder, fine-tune runtime, overlay, NeMo 3.0.0
source .venv/bin/activate
itf doctor --model /path/to/indic_transcribe_rt.nemo
```

Python 3.12 (the pinned `constraints.txt` needs it). A CUDA GPU is needed for training and strongly recommended for
evaluation. Pass the model as a local file, `--model /path/to/indic_transcribe_rt.nemo`:
the model's Hub repository is not public at the time of this release, so downloading by name only works for
accounts that were given access.

To transcribe a few files: `itf rt-transcribe --model indic_transcribe_rt.nemo --lang hi a.wav b.wav`.

## Quickstart

```bash
# 1. build and check your data (letters-only text, one language code per row); see docs/data/
# 2. train adapters for Hindi only
itf train --regime adapter_lang_gated --preset quickstart_24gb --model indic_transcribe_rt.nemo \
  --set run.name=hi --set data.manifest_filepath=train.jsonl --set data.validation_manifest=dev.jsonl \
  --set 'data.languages=[hi]' --set data.gate.attestation_path=gate_attestation.json
# 3. export, then check the export: licence and path scan, and decode parity with the checkpoint
itf export --format nemo --model indic_transcribe_rt.nemo --run-dir runs/hi --out export
itf scan export --gate-out gates_scan.json
itf parity --source indic_transcribe_rt.nemo --exported export/model.nemo --kind nemo \
  --source-weights "$(ls runs/hi/checkpoints/*-last.ckpt)" --fixtures fixtures.jsonl \
  --gate-out gates_parity.json
# 4. evaluate base and fine-tuned in streaming mode on your TEST split, then certify this export of this run
itf eval --model indic_transcribe_rt.nemo --manifest test_hi.jsonl --out eval_base
itf eval --model export/model.nemo --manifest test_hi.jsonl --out eval_ft
itf rt-equality --model indic_transcribe_rt.nemo --ft-model export/model.nemo --manifest test_hi.jsonl \
  --target-lang hi --out equality.json
itf certify --base-results eval_base/utterances.jsonl --ft-results eval_ft/utterances.jsonl --target-lang hi \
  --run-dir runs/hi --export export --gate-file equality.json --gate-file gates_scan.json \
  --gate-file gates_parity.json --gate-file declarations.json --out certify
```

`declarations.json` holds your two declarations about the run, `benchmark_usage_declared` and `exact_overlap_zero`,
and names it: `"subject": {"run_id": "<run_id from runs/hi/run_state.json>"}`. Certification only passes on evidence
about this run and this export; see the guide for the rules.

The trainer names checkpoints `<run>--<monitor>=<value>-epoch=<n>-step=<n>[-last].ckpt`, so the parity step finds the file with `ls`.
`itf parity` reads the adapter settings from the run's `resolved_config.yaml`; the end-to-end run behind the status table below
passed no `--adapter-spec`. The option exists, but was not exercised, for an export whose run directory is not at hand.

The full guide is [docs/finetune/realtime.md](docs/finetune/realtime.md).

## Status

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

## Licences

Code: Apache-2.0 ([LICENSE](LICENSE)). The overlay package is derived from NVIDIA NeMo (Apache-2.0) with modifications.
The model weights are **not** covered by the code licence and are not part of this repository. The Indic-Transcribe
model weights are distributed under the Indic Open Model License; read the licence text published with the model release.
The Realtime model is a derivative of NVIDIA nemotron-3.5-asr-streaming-0.6b, which NVIDIA releases under OpenMDW-1.1:
that agreement and its origin notices are a separate notice, see [NOTICE](NOTICE). Exports carry both texts separately
(`LICENSES/`, `NOTICE`, `MODEL_PROVENANCE.json`). Dependency licence closure: [LICENSES/third_party.md](LICENSES/third_party.md)
(checked by `itdb doctor`).
