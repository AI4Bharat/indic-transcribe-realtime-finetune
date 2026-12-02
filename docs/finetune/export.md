# Averaging and export

## Averaging

```bash
# selection scores, lower is better; keys are the checkpoint FILE NAMES in <run>/checkpoints/
echo '{"my-run--val_wer_avg=0.2983-epoch=0-step=120.ckpt": 0.2983, "my-run--val_wer_avg=0.2851-epoch=1-step=360.ckpt": 0.2851, ...}' > scores.json
itf average --run-dir runs/my-run --scores scores.json --model model.nemo --out avg.pt --k 5
```

Real checkpoint names are `<run>--val_wer_avg=0.2983-epoch=0-step=120.ckpt` for new runs (the monitored value, the epoch and the optimizer
step); checkpoints of older runs are named `...-epoch=0.ckpt` without a step, and their step is read from the file. Top-k (default 5)
finite-score checkpoints at least `--min-step-separation` steps apart (default 200; 0 turns the check and the step lookup off) are averaged in FP32.
The checkpoints are selected before any weights are loaded and accumulated one checkpoint at a time, so only one (about 5 GB) is in memory
besides the running mean. It refuses checkpoints whose parameter names, shapes, dtype families, tokenizer hash or prompt-schema hash differ,
drops `num_batches_tracked`, and loads through the same safe loader as export and parity (`weights_only` with the NeMo config containers
allow-listed). The sources and their hashes are written to `<out>.average.json`. No SLERP and no EMA in v1.
Status: tested on CPU with synthetic torch checkpoints; **not yet run on a real checkpoint of a real (5 GB) run**.

## Export formats

`itf export --format nemo|safetensors|adapter --model <base .nemo> --weights <.ckpt or averaged> --run-dir RUN --out OUT`

`--run-dir` is required (it pins revision, adapter spec, flags and publish state). With `--run-dir`, `--weights` must be a checkpoint in
`RUN/checkpoints/` or an `itf average` output of that run (its `.average.json` names the run's `run_id` and the averaged file's sha256);
any other file is exported but stamped `weights_external_unverified` (UNVERIFIED), because the run's provenance would not describe it.
`--average-top-k [K]` (opt-in, needs `--run-dir`, not with `--weights`) exports the plain mean of the K (default 5) checkpoints of the run with
the lowest monitored `val_wer`, the release practice: the average is written to `RUN/averaged/topK.ckpt` (with its `.average.json`, so the run's
provenance stays) and the sources and its sha256 are recorded under `run.averaged_checkpoints` in `MODEL_PROVENANCE.json`. Without the flag
the last checkpoint is exported, as before. Run `itf parity --source-weights RUN/averaged/topK.ckpt` on the result like on any export; the
benefit of averaging over the best single checkpoint is not measured here.
A bare checkpoint needs `--weights W --no-provenance`, which stamps the export UNVERIFIED. `--license-dir` defaults to the licence texts
packaged with `itf` (`licenses/`); it overrides them, and anything not byte-identical to the approved texts leaves the export UNVERIFIED.

**Verification level:** see "Verification status" below. `.nemo` exports are decode-verified; for `safetensors` and `adapter` packages the
reload-and-decode procedure was verified on a GPU with a standalone script, and the `itf parity` path that automates it has not yet been run under NeMo.

- **`nemo`** (canonical): the base archive with only `model_weights.ckpt` replaced, written deterministically.
  Config, tokenizers and prompt metadata are byte-identical to the base, so contract hashes cannot drift.
- **`safetensors`** (not Transformers-native; `config.json` has `model_type: indic_transcribe_canary_aed`,
  `transformers_native: false`, no `trust_remote_code`): sharded weights (<= 5 GB) + index, `nemo_config.yaml`,
  both tokenizer files, `generation_config.json`, `training_args.yaml`, `metrics.json`, model card, `hashes.json`. For a model trained
  with adapters, `config.json` and `nemo_config.yaml` carry `itf_adapters` (`dim`, `norm`, `dropout`, `locations`), so the package can be
  rebuilt without the run directory; every format refuses adapter tensors it has no spec for.
- **`adapter`**: `adapter_model.safetensors` (names containing `adapter`), `adapter_config.json`,
  `base_model.json` (immutable base revision + SHA-256 + tokenizer/prompt hashes). `tokenizer_delta/` and
  `new_embedding_rows.safetensors` are reserved for v1.1. `--format adapter` is refused for a run whose regime is not
  `adapter_linear` (it would silently drop every other trained weight); without `--run-dir` the regime is unknown and the command only warns.

**Loading a package.** Neither package is a standalone model; both are weights for the released base `.nemo`:

```python
from indic_transcribe_finetune.export.load import load_package
model = load_package("indic_transcribe_rt.nemo", "export_dir")     # the kind is read from the package; needs NeMo and torch
```

The base must be the one the package names (sha256 in `config.json` / `base_model.json`); anything else is refused. An adapter package
reproduces the fine-tuned model only if nothing but the adapters was trained.

Every export also carries `NOTICE`, `LICENSES/` and `MODEL_PROVENANCE.json`. The two licence texts
(`INDIC_OPEN_MODEL_LICENSE.txt`, `NVIDIA_CC_BY_4.0.txt`) ship in this package (`licenses/`), their sha256 are
registered as approved in `export/provenance.py`, and they are copied verbatim; this toolkit does not generate,
merge or edit them. The Indic Open Model License is the released core licence file; the CC-BY-4.0 file is the
official Creative Commons legal code. Any other bytes in `--license-dir` leave the export UNVERIFIED (or abort
without `--allow-missing-licenses`). Counsel approval is required before publication; nothing here is legal advice.

## Round-trip parity

```bash
itf parity --source base.nemo --exported OUT/model.nemo --kind nemo [--fixtures fx.jsonl]
itf parity --source base.nemo --source-weights runs/my-run/checkpoints/<ckpt> --exported OUT --kind safetensors|adapter \
 --fixtures fx.jsonl [--no-base-null] [--gate-out gates_parity.json]
```

The exported artefact is fingerprinted in a **fresh interpreter** (`python -s -B` in an empty directory, not `-I`): config, tokenizer and
prompt-schema hashes, parameter inventory with per-tensor SHA-256 (a missing, altered or reordered parameter
or tokenizer fails), and the contract tokenizer lock. For `--kind safetensors|adapter` with `--source-weights` (the pre-export checkpoint) the
tensors are compared (dtype names are normalised between checkpoint and safetensors); for `adapter` the adapter tensors are compared and every
other source tensor must equal the base. `--adapter-spec` is optional when the checkpoint sits in its run directory (the spec is read from
`resolved_config.yaml`).

With `--fixtures` (>= 20 rows over >= 3 languages; for Flex across modes; needs NeMo, uses a GPU when present) it also decodes the
pre-export model (base plus `--source-weights`) and the reloaded export (a `.nemo` is restored, a package is loaded onto the base with
`load_package`) in clean processes and requires identical token ids and transcripts. Logits are **not** compared (the decode step returns
none) and `--precision` does not change what is compared. The report has a `decode` block with `differs_from_base`: how many fixtures the
fine-tune changes relative to the untouched base, so an export whose decoding equals the base's is visible as a parity check with no power;
`--no-base-null` skips the extra decode of the base. Without fixtures the result is at best `insufficient_evidence`.
`--gate-out` writes the result as a gate file for `itf certify` ([forgetting](forgetting.md)).

## Verification status

* `.nemo` exports are decode-verified on NeMo 3.1.0 / H100 (Core and Flex, 8/8 fixtures, Flex in 3 modes).
* **safetensors and adapter packages:** the reload-and-decode **procedure** was verified token-exact on an H100 with a standalone
  script, on 2-step and on 20-step adapters:
* The `itf parity` code path that automates this for packages is covered by CPU unit tests with a stand-in decoder and has **not yet
  been run under NeMo** (`pytest -m nemo tests/nemo/test_eval_export_nemo.py -k package` is the check).
