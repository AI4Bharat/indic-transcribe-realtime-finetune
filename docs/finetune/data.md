# Data

Training data comes from the data builder (`itdb`, [docs/data](../data/)); the fine-tuning toolkit consumes it, it does not rebuild it.

## Exactly one source

Set exactly one of `data.manifest_filepath`, `data.tarred` (`tarred_audio_filepaths` + `manifest_filepath`),
`data.shar_path`, `data.input_cfg`. Zero or several is a `ConfigError` before any GPU is touched.

Manifest rows are NeMo AED rows: `audio_filepath`, `duration`, `text`, `source_lang`, `target_lang`, `taskname: asr`,
`pnc`, `itn`, `romanized` (`"true"`/`"false"` strings). `source_lang == target_lang` always.

## Which sources are verified

| source | data gate | training |
|---|---|---|
| flat JSONL (`packed/flat/train.jsonl` + `dev.jsonl`) | passes | **verified route** (the fresh-user runs in the README) |

`itf` reads an `input_cfg` YAML in both shapes (a bare list, or a mapping with an `input_cfg` list) and resolves its relative paths
against the YAML's own directory before handing NeMo the list. Through `itf`, give `data.input_cfg=<backhalf>/input_cfg.nemo_tar.yaml` (the relative file whose hash the pack index records): `itf` resolves the paths itself, so any working directory works. The `input_cfg.<fmt>.abs.yaml` file next to it is for feeding NeMo directly.

## Relative audio paths

`itdb` manifests in `packed/flat/` name audio relative to the manifest file. Use them where the builder wrote them; or copy or
symlink the `audio/` directory next to a copied manifest; or write absolute paths. `itf validate` and the training preflight refuse a
copied manifest whose audio no longer resolves (`audio_filepath ... is relative and ... does not exist`) instead of failing at the first batch.
`itf eval` resolves relative audio against the manifest that names it.

## The data gate

`data.gate.attestation_path` must point at the PASS attestation emitted by the data builder (`itdb`). Training
refuses unless it is schema-valid, `status == PASS`, fresh (`data.gate.max_age_hours`, default 168), for the same model
family, and bound to the model's tokenizer hash and prompt-schema hash. Every source the run consumes is then bound to the attestation:

* **Flat manifests are bound by role.** The training manifest must be the attested `train` split and the validation manifest the
  attested `dev` split; a test split is refused in either role. `data.gate.manifest_files` (`train=`, `dev=`) is optional extra checking.
* **Tarred / SHAR / `data.input_cfg` sources are bound through `pack_index_sha256`.** The attestation carries the hash of
  `packed/pack_index.json`; `itf` finds the pack root (the nearest parent holding `pack_index.json`), requires the index to match the
  attestation, maps each consumed directory to one family of the index (a training source must be a `train` family), and re-hashes the
  cheap parts: the sharded manifests of a NeMo-tar family (the shard set must be complete and their concatenation must match the indexed
  hash) and the `cuts` files of a SHAR family (no stale `cuts.*` / `recording.*` files may be present). The tar contents themselves are
  covered by `itdb verify-attestation`, not re-hashed at every training start. The emitted relative `input_cfg.<fmt>.yaml` is also checked against the hash recorded in
  `pack_index.json` when present, so editing its weights after QA is refused (use a copy under another name for a deliberate change). Other `input_cfg` files, such as the `.abs.yaml` copy or a hand-written mix, are not hash-checked: every path in them is bound as above, their sampling weights are yours.
* **An attestation from an older builder has no `pack_index_sha256`** and cannot bind a packed source: the gate then reports that once
  and the run is UNVERIFIED (or refused when the gate is required). Re-run the data builder's back half (`itdb backhalf`) on the same
  run directory to issue a current attestation.
* **What the gate does not re-hash.** Audio bytes: the tar members of a NeMo-tar family, the `recording` tars of a SHAR family and the
  audio files a flat manifest names are not hashed at training start (that would read the whole corpus every time). Run
  `itdb verify-attestation <backhalf>/gate_attestation.json <backhalf>/packed` (it re-hashes every packed file) before a run when the
  data could have changed since QA.
* **Data sources go through `data.*` only.** `model_overrides.train_ds` / `validation_ds` may not set `manifest_filepath`,
  `tarred_audio_filepaths`, `shar_path`, `input_cfg` or `cuts_path` (they would reach NeMo without passing the gate).

```bash
itf data-gate gate_attestation.json [--family realtime] [--model realtime] [--manifest train=PATH --manifest dev=PATH]
```

`itf data-gate` prints the verdict with two lists, `checked` and `not_checked`, and exits 0 only when every check it ran passed.
Without flags it checks the schema, status, age and contract version only; the model family, the tokenizer / prompt-schema hashes
(`--model`) and the manifest hashes (`--manifest`) are checked only when you pass them. It does not bind tarred / SHAR sources. The full
check is what `itf train` does at every start.

**Age limit, also on resume.** The age limit is checked at every `itf train` start, including a resume. A run resumed after more than
`data.gate.max_age_hours` (168 h = 7 days by default) is refused with `attestation is stale`. Two ways out: re-issue the attestation by
re-running the data builder's back half (a plain `itdb run` of an unchanged recipe reuses the cached back-half stage and, from reading
the runner code, does not write a new timestamp; this has not been run), or raise `data.gate.max_age_hours` deliberately, which
weakens the freshness guarantee for that run.

`data.gate.override_unverified=true` lets a run proceed but stamps `attestation_status: UNVERIFIED` in the run
manifest and the flag `data_gate_unverified`; such a run can never reach a `pass` publish state.

## Validation and test splits

Use DEV data for validation. **Never** point `data.validation_manifest` at a TEST split: selection must not
see the ruler. `itf eval` records a `--ruler-status` string in the report so this is auditable.

## What is not here

No data is shipped and none is generated: no pseudo-labels, no automatic ITN or romanization of targets (you
supply human or imported-verified targets), no public stability pack. Certification needs a pack you are
licensed to use ([forgetting](forgetting.md)).
