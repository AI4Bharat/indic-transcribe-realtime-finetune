# Hyperparameters

**Everything here is a conservative starting default, not a calibrated result.** The recipe carries
`recipe_status: starting_default` and the LRs below are unverified on this model. Treat the first run as a
calibration run and watch the macro validation metric.

**The default learning rate is 5e-5** (`--recipe mid`, the default tier, with `--regime adapter_linear`); the table
below gives the starting value for every tier and regime. All of them are uncalibrated (`calibrated: false`). One measurement
so far, made on Core: with 5e-5 and `adapter_linear` on a real 38 h Kannada training set, dev WER did not move in 400 optimizer
steps (28.28 % to 28.30 %). That is one language and one data size, and it does not show that the rate is too low: the base model
was most likely trained on data from the same source (IndicVoices), so there may have been little left to learn on that set.
Set `--set optim.lr=...` yourself and watch the validation metric.

**Full fine-tuning (`full_ft`) in the default tier starts at 5e-5**, the learning rate of the original training scripts this
toolkit is derived from (full-model post-training and mid-training of the released models). It is a starting value taken from
those scripts, not a value validated for fine-tuning on one language.

**Full fine-tuning on one language is not recommended without multilingual replay data.** Measured on Core with a 38 h
Kannada-only training set, one GPU, `quickstart_80gb`, 1,000 steps unless noted, held-out normalised WER (500 Kannada and 150 English
utterances, TEST data used only to measure):

| run | BatchNorm statistics | Kannada WER % | English WER % |
|---|---|---|---|
| base model | | 35.70 | 11.69 |
| `full_ft`, 3e-6, fix release 1 | drifting (bug) | 39.40 | 50.28 |
| `full_ft`, 1e-4, fix release 1 | drifting (bug) | 38.26 | 20.87 |
| `full_ft`, learning rate 1e-30 (weights unchanged), 200 steps | drifting (bug) | 38.50 | 22.58 |
| `full_ft`, learning rate 1e-30 (weights unchanged), 200 steps | frozen (fixed) | 35.70 | 11.69 |
| `full_ft`, 3e-6 | frozen (fixed) | 36.09 | 12.14 |
| `full_ft`, 5e-5 (default) | frozen (fixed) | 37.64 | 12.64 |
| `full_ft`, 1e-4 | frozen (fixed) | 38.04 | 13.05 |
| `full_ft`, 5e-5 (default), second run through `itf train` / `export` / `eval` | frozen (fixed) | 37.49 | 12.29 |

The rows with frozen statistics before the last one were run with the same logic injected around the toolkit; the last row and the
1e-30 row were re-run through the released code path (the 1e-30 export decodes all 1,550 held-out utterances exactly as the base
model does).

Most of the damage reported in fix release 1 was a bug, not the learning rate: the encoder's BatchNorm statistics drifted to those
of the last few Kannada batches whatever the learning rate (see [BatchNorm statistics](#batchnorm-statistics)), which is why 3e-6 did
no better than 1e-4. Fixed: with the statistics frozen, a run that changes no weight equals the base model in all 8 languages. What
remains is real: at the default 5e-5, even with the fix, held-out Kannada got about 1.8 to 1.9 points worse in two runs (95 %
intervals of the change +1.3 to +2.6 and +1.2 to +2.4, paired bootstrap over utterances), Kannada dev WER also rose (28.39 to
28.70), and in the second run Malayalam rose from 36.64 to 39.25; English stayed within about 1 point. `itf certify` fails that
run (the target-language rule: Kannada 5 % worse, relative). This comes from the weight
updates themselves. A longer warm-up (500 steps) or the original optimizer settings (constant rate, weight decay 1e-3, no
clipping) reduced the Kannada loss to about +1.3 and +1.1 points but did not remove it. The base model was most likely trained on
data from the same source (IndicVoices), and the original training used global batches of about 2,000 utterances from 22
languages plus English; a 38 h single-language run on one GPU reproduces neither. Nothing measured here shows that full
fine-tuning improves the model. Mix in replay of the other languages, and run the forgetting certification (`itf certify`,
[forgetting](forgetting.md)), which exists for this reason, before you use or publish such a model. The other tiers' `full_ft`
values (1e-6 `low`, 1e-5 `high`) are unchanged starting values, equally uncalibrated.

The English cells of damaged runs were dominated by runaway decodes: one English utterance that decodes as a word or a digit string
repeated for hundreds of tokens adds more than 10 points to a 150-utterance English WER. `itf eval` lists every such utterance
(`runaway_insertion`, [evaluation](evaluation.md#safety-metrics-each-next-to-its-null)) and `itf certify` fails when there are more
of them than for the base model. Read that list before reading an English WER difference.

### BatchNorm statistics

The Conformer encoder has one BatchNorm layer in the convolution module of each of its 32 layers (no other layer in Core or Flex keeps
running statistics; the decoder uses LayerNorm). Their running mean and variance are buffers, not parameters: in train mode every
forward pass moves them toward the statistics of the current batch (momentum 0.1, so they track roughly the last 10 to 20 batches),
whatever the learning rate. The released values were accumulated over the multilingual training mixture.

`train.batchnorm_stats: frozen` (the default) keeps every BatchNorm layer in eval mode for the whole run, through Lightning's switches
back to training after each validation, on every rank and across resume: the running statistics stay the released ones, and the
BatchNorm weight and bias still train. `train.batchnorm_stats: update` lets the BatchNorm layers that train update their statistics
from each batch, as stock NeMo training does; it is only sensible when every batch is a mixture as broad as the original training
data. In both modes a BatchNorm layer whose parameters are all frozen (the encoder in `adapter_linear`, `decoder_only` and
`encoder_frozen`) is kept in eval mode. The training log prints how many layers were pinned, and `run_state.json` records the mode
and the count.

Classify each **language** by post-QA transcribed hours (2 h of Santali inside a 200 h corpus is low-resource
for Santali) and pick `--recipe low|mid|high`.

| data per language | `--recipe` | LR adapter | decoder_only | encoder_frozen | full_ft | warm-up | max steps | validate every (steps) |
|---|---|---|---|---|---|---|---|---|
| 1-10 h | `low` | 1e-4 | 5e-6 | 3e-6 | 1e-6 | 10 % | 8,000 | 100 |
| 10-100 h | `mid` | 5e-5 | 1e-5 | 7e-6 | 5e-5 | 5 % | 25,000 | 250 |
| > 100 h | `high` | 2e-5 | 1e-5 | 1e-5 | 1e-5 | 3 % | 100,000 | 500 |

**Validation cadence.** The last column is counted in optimizer steps and capped at `max_steps // 10`, so a short run still validates
about ten times. Lightning counts an integer `train.val_check_interval` in training batches, one optimizer step being
`preset.accum_grad_batches` batches, so the default is converted: a 1,000-step run validates every 100 optimizer steps whatever the
preset. Before this was fixed the step cadence was handed over as batches, and a preset with 4 batches per step validated every 25
steps: the 1,000-step adapter runs of one test series took about 8.7 h against about 2 h for the other runs (the validation cadence is the likely cause; it was not isolated by a controlled run). A value you set yourself with `--set train.val_check_interval=N` is
still read as N batches (a float is a fraction of an epoch). Validation of a large dev set is not free: raise the interval for long runs.

Shared: AdamW betas (0.9, 0.98), eps 1e-8, weight decay 0.01, grad clip 1.0, cosine to 10 % of peak,
bf16-mixed, SpecAugment fixed at 2 freq / 2 time masks, ratio 0.05 for every recipe (override via `spec_augment.*`). Label
smoothing, target-length limits and activation checkpointing are those of the released model config (not exposed in v1).
The batch geometry is the preset's `batch_duration` x `accum_grad_batches`. No aggressive noise, speed or reverb augmentation by default.

Rules of thumb that are policy, not tuning: keep the encoder frozen unless you have evidence it helps the
language you target; mix replay of the original languages (and, for Flex, all three modes) into every
training set ([forgetting](forgetting.md)); validate on DEV only; never select on a TEST split.
