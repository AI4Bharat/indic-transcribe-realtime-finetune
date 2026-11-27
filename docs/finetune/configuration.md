# Configuration

Configs are YAML composed in this order (later wins): `config.yaml` < `base_model/*` < `regime/*` <
`preset/*` < `recipe/*` < `cluster/*` < your `--config` files < `--set key=value`. Unknown top-level keys are
rejected. `itf resolve` prints the redacted resolved config and its `resolved_config_sha256`.

```bash
itf resolve --regime adapter_linear --preset quickstart_24gb --recipe mid --set run.name=x \
             --set data.manifest_filepath=train.jsonl
itf validate --regime adapter_linear --preset quickstart_24gb --recipe mid --set run.name=x \
             --set data.manifest_filepath=train.jsonl --set data.validation_manifest=dev.jsonl   # every preflight rule, no GPU
```

## What you may change

Ordinary overrides can only touch `train_ds, validation_ds, test_ds, optim, spec_augment, decoding` of the
model config (`model_overrides`). `encoder`, `transf_decoder`, `head`, `prompt_format`, the tokenizer and the
vocabulary size come from the `.nemo` itself and cannot be overridden; tokenizer extension is v1.1
(`itf extend-tokenizer` prints a notice). `_target_` is resolved through a static in-package registry only;
unknown or dotted-import targets hard-fail. LoRA is not shipped (`lora.enabled=true` is an error).
Keys that make the dataloader read audio (`manifest_filepath`, `tarred_audio_filepaths`, `shar_path`, `input_cfg`, `cuts_path`,
and the augmentation sources `noise_path` and `rir_path`) are refused under `model_overrides.train_ds` / `validation_ds`: data
enters only through `data.*`, where the data gate binds it to the attestation.
Bucketing (`model_overrides.train_ds.use_bucketing=true`) is not part of any shipped preset and is unverified on a GPU. On a flat
(map-style) source itf forces `concurrent_bucketing=false` and refuses an explicit `true`, because lhotse's concurrent bucket filler
makes the batch sequence depend on thread timing and the DDP ranks would cut different sequences (the multi-GPU desync).

## Important keys

| key | meaning |
|---|---|
| `run.name`, `run.output_dir`, `run.seed`, `run.resume` | run directory `<output_dir>/<name>`; resume `auto`/`never`/path; a changed config hash is refused; a changed world size is refused when a checkpoint exists |
| `base_model.sha256`, `base_model.revision` | pin the release; required unless `base_model.allow_unpinned=true` (run stamped `model_unverified`) |
| `data.*` | one source, `languages`, `mode_share`, `validation_manifest`, `gate.*` |
| `flex.*` | mode-replay minimums and `preservation_exception` ([flex modes](flex_modes.md)) |
| `optim.*`, `train.*`, `spec_augment.*` | starting recipe ([hyperparameters](hyperparameters.md)) |
| `train.monitor` | `val_wer_avg` (default) or `val_macro_wer` (macro over `<lang>-<mode>` validation loaders) |
| `train.batchnorm_stats` | `frozen` (default): every BatchNorm layer stays in eval mode for the whole run, so its running statistics stay the released ones (its weight and bias still train); `update`: BatchNorm layers that train update their running statistics from each batch, as in stock NeMo training. Recorded in `run_state.json` with the number of pinned layers. See [hyperparameters](hyperparameters.md#batchnorm-statistics) |
| `cluster.*` | `local`, `torchrun`, `slurm` launchers |

## Batch size and memory knobs

There is no `train.batch_size`. The micro-batch is set by the preset: `preset.max_cuts` (examples per micro-batch), `preset.batch_duration`
(seconds of audio per micro-batch), `preset.max_duration` (longest clip kept) and `preset.accum_grad_batches` (micro-batches per optimizer step).
Values per preset are in the preset files of the config tree ([configs/](../../configs/README.md)): `quickstart_24gb` 4 cuts / 40 s / 20 s / accum 4,
`quickstart_48gb` 8 / 120 s / 30 s / accum 2, `quickstart_80gb` 16 / 240 s / 40 s / accum 2. An unknown batch key is refused with an error that names these four.

## Run directory

`run_manifest.json` (contract record, includes `resolved_config_sha256`), `run_state.json`,
`resolved_config.yaml` (redacted: keys that look like tokens/secrets are masked), `inputs.lock.json`,
`parameter_report.json`, `model_config.derived.yaml`, `checkpoints/`.
