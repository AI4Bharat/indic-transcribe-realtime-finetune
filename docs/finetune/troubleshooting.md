# Troubleshooting

| symptom | cause / fix |
|---|---|
| `UntestedRuntimeError` | NeMo version is not 3.0.0 / 3.1.0. Install the supported version, or `--allow-untested` (not contract-valid) |
| `CapabilityError` naming a flag | a shim patch or probe failed on this NeMo build; `itf doctor` shows which |
| `exactly one data source must be set` | set one of `manifest_filepath` / `tarred` / `shar_path` / `input_cfg` |
| `schema: contracts_dependency: 'indic-transcribe-contracts==X' was expected` | the attestation was written by a data builder with another contracts version than the one installed; re-issue it by re-running the data builder's back half (`itdb backhalf`) with this version |
| `attestation is stale` / hash mismatch | the attestation is older than `data.gate.max_age_hours` (default 168 h; also checked when resuming): re-issue it by re-running the data builder, or raise the limit on purpose. A hash mismatch: the manifest changed after QA, or is the wrong split (training must be the attested `train` split, validation the `dev` split) |
| `native-only ... of Flex would erase the ITN/romanized modes` | add mode replay ([flex modes](flex_modes.md)) or the documented exception |
| `base_model.sha256 is not set` | pin the release hash and revision, or `base_model.allow_unpinned=true` (stamps `model_unverified`) |
| `tokenizer does not match the contract lock` | wrong or modified `.nemo`; never edit the tokenizer files |
| `model_overrides may not change [...]` | architecture/tokenizer changes need tokenizer extension (v1.1) |
| `unsafe member path in .nemo archive` | refused on purpose (traversal/symlink); obtain the release again |
| `run ... exists with a different resolved config` | resume needs the identical config; use a new `run.name` or restore the original config (`run.resume=never` starts fresh) |
| `licence closure incomplete` | the licence texts packaged with `itf` are the default, so this means the files in the `--license-dir` you passed are missing or not byte-identical to the approved texts: drop `--license-dir`, or pass the verbatim texts |
| a multi-GPU run hangs at a step although every rank is alive | untested edge, not reproduced: NeMo 3.0.0's AED `training_step` returns a zero loss for a batch that is `None` (every clip of that rank's batch failed to load) and skips the backward pass, so the other ranks wait for it in DDP. Look for audio-loading errors in the rank logs; NeMo 3.0.0 has no out-of-memory batch skipping either |
| averaging `parameter names differ` | checkpoints from different regimes or architectures; average within one run only |
| `certify` says `insufficient_evidence` | read `reasons`: cell too small (need 500 utt and 60 min), CI straddles the margin, silence rows absent, or a gate not evaluated |
| CUDA out of memory | lower `preset.batch_duration` / `max_duration`, raise `accum_grad_batches`, use `adapter_linear`; a memory profiler is not shipped in v1 |
| WER spikes after a few steps | LR too high: lower `optim.lr` directly (the tiers are not ordered by LR for every regime: for `adapter_linear` the `low` recipe starts higher than `mid`), check warm-up, confirm bf16 loss is finite |
| output in the wrong script or language | check `source_lang == target_lang`, the safety block (`wrong_script`), and Hindi-belt confusion in the per-cell table |
| `scan` finds a path or token | remove it; never allow-list a real secret |
| `resume refused: world size changed A -> B` | a checkpoint exists from a run with another number of ranks. Launch with the same layout, or start a new `run.name`. (A run with no checkpoint yet is not refused.) `run.allow_world_size_change=true` is only for a resharding path you have tested |
| `audio_filepath ... is relative and ... does not exist` | `itdb` manifests name audio relative to the manifest; use `packed/flat/` in place, copy or symlink its `audio/` next to a copied manifest, or write absolute paths |
| `data.mode_share does not describe the training data` | Flex: the declared mode shares differ from the manifest by more than 0.02 absolute; use the `--set data.mode_share.*` line the message prints |
| `unknown language code 'kan'` (`itf eval`) | use the model's codes: two-letter ISO 639-1 where one exists (`kn`), three-letter ISO 639-3 otherwise (`brx doi kok mai mni sat bho bhb hne bgc`) |
| `gate ... is computed by itf certify` | a `--gate-file` may only supply `licence_closure`, `secret_path_scan`, `benchmark_usage_declared`, `exact_overlap_zero`, `tokenizer_parity`, `export_roundtrip`; the others come from the evaluation results and the run directory ([forgetting](forgetting.md)) |
| `error: broken environment: ...` from `itf doctor` (exit 1) | the venv is inconsistent (interrupted or backtracked `pip install`); delete it and re-run `scripts/setup.sh`, `python -m pip check` lists the conflicts |
| multi-GPU run dies at a validation or checkpoint point with `SymIntArrayRef expected to contain only concrete integers` (raised from `broadcast_object_list` in NeMo's checkpoint callback) or a CUDA out-of-memory error asking for more than 1 EB | the ranks were out of step: with a flat manifest every rank must use the same sampler seed, or the ranks get epochs of different lengths (shown by per-rank traces; that this produces exactly these messages is inferred). `itf` sets `train_ds.shard_seed` to `run.seed` for flat sources and turns off concurrent bucketing on them; do not override `model_overrides.train_ds.shard_seed` with `trng` / `randomized` for them. The fix was verified for Core with 2 and 3 ranks on one node (Flex multi-GPU is unverified) |
| `CUDA error 401` when NCCL initialises (multi-GPU) | some multi-GPU nodes (seen on our H100 nodes, at the NVLS multicast bind) need `export NCCL_NVLS_ENABLE=0`, in the shell or in `cluster.extra_env` |
| `--launch needs --cluster` | `itf train --launch` needs `--cluster local\|torchrun\|slurm` |
| `cluster.extra_env [...]: credentials ... are not written` | export credentials in the shell that runs `sbatch` / `torchrun`, not in `cluster.extra_env` |
| no space left / free-space error at `itf train` start | the model is unpacked (about 4.9 GB) and each checkpoint is 3.7 to 4.5 GB: free about 35 to 40 GB, or `--set train.save_top_k=1` (about 15 to 20 GB) |
| `Error getting class at nemo.collections.asr.modules.transformer.get_nemo_transformer: Located non-class of type 'function'` printed on every model load | harmless; seen in every passing run |
