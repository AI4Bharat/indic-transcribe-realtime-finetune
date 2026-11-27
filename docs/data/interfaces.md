# Front-half output interface: the run directory (`itdb.rundir/v1`)

This is the contract between the data front half (`itdb run`: ingest, audio, text, QA) and the
back half (dedup, splits, mixing, packing, report, attestation) plus the long-form/flex work
package. Everything is plain files; every row conforms to the schemas in
`packages/contracts` (`itdb.canonical/v1.0`, `itdb.qa/v1.0`, reason codes from `reason_codes`).

## Layout

```
<run_dir>/
  run.snapshot.yaml            # the resolved, validated recipe (canonical YAML)
  recipe.hash                  # sha256 of the canonical-JSON recipe
  audio/<xx>/<recording_id>.flac   # canonical 16 kHz mono s16 FLAC, one per recording (xx = first 2 hex of sha)
  stages/<NN>_<stage_id>/      # one dir per stage, see "Stage directory"
  final/                       # <<< THE INTERFACE FOR OTHER WORK PACKAGES >>>
    canonical.parquet          # every row that survived to the end with decision pass|warn|review
    quarantine.parquet         # rows with decision quarantine|fail (never training-eligible) + reasons
    rejects.parquet            # items that never became a row (missing audio, decode failure, ...)
    qa_sidecar.parquet         # one QA sidecar per row (canonical and quarantine)
    edit_traces.parquet        # text edit traces (referenced by text.edit_trace_ref)
    FINAL.json                 # counts, sha256 of each file above, tokenizer hash, qa_config_hash, fingerprints
    metrics.json  stage.provenance.json  _SUCCESS.json   # `final/` is also the commit dir of the last (reduce) stage
```

All Parquet files are written with a fixed schema, zstd level 3, sorted by `example_id` (rejects by
`item_id`), no pandas metadata: identical inputs give byte-identical files regardless of input order or
worker count. Other packages should locate everything through `final/FINAL.json`.

### `final/canonical.parquet` and `final/quarantine.parquet`

| column | type | content |
|---|---|---|
| `example_id` | string | `<segment_id>.<mode>`, the primary key |
| `segment_id`, `recording_id` | string | content-derived ids (never from paths): `rec-<sha256(source bytes)[:24]>`, `seg-<sha256(f"{source_sha}:{start}:{n}:{source_id}:{source_record_id}")[:24]>`; the record id is part of the segment id so the same audio listed under two record ids gives two rows with equal `canonical_pcm_sha256` (exact-duplicate handling belongs to the back half); the same (source, record id) twice is `duplicate_id` |
| `output_mode` | string | `native`, `itn`, `romanized` |
| `lang` | string | language code |
| `script` | string | ISO 15924 of the row (`Latn` for romanized) |
| `duration` | double | seconds |
| `decision` | string | `pass`, `warn`, `review` (canonical) or `quarantine`, `fail` (quarantine file) |
| `reason_codes` | list<string> | every reason code that fired (registry in contracts) |
| `source_id`, `speaker_id`, `document_id` | string (nullable) | grouping keys for the split stage |
| `canonical_pcm_sha256`, `segment_pcm_sha256` | string | hashes of the s16le PCM (exact-dup retrieval) |
| `predither_pcm_sha256` | string (nullable; additive) | stable hash of the audio BEFORE the float->s16 TPDF dither (`f64:`/`i16:` prefixed). The dither stream is seeded from this hash (never from an item id), so identical decoded audio gives identical canonical PCM anywhere; dedup may use it as a resample-stable exact key. Null only for rows of stages that do not set it (long-form segments inherit nothing) |
| `audio_uri` | string | relative to run dir; `start_sample`, `num_samples` (int64) cut the segment out of it |
| `text` | string | `text.canonical` of the selected target (what training uses) |
| `row_json` | string | the full canonical row, canonical JSON (sorted keys, UTF-8), validates against `canonical_manifest_row.json`; **authoritative** |

The back half fills `grouping.*` (the front half writes the placeholders `duplicate_cluster_id = dup-<segment_id>`,
`split_group_id = grp-<recording_id>`, `split = "train"`; these are *not* decisions) by rewriting
`row_json`. `source.source_record_id` is pseudonymised (`srec-<sha256(source_id:record_id)[:20]>`); `speaker_id`/`document_id` are kept
when they match the contract id pattern, else replaced by `spk-`/`doc-` + a hash. `provenance.stage_fingerprint` is the sha256 stage key of the last front-half stage;
`final_fingerprint` is the hash of the previous fingerprint plus the row's own content hash.

Row semantics:
* One row per (segment, mode). Short clips have `start_sample = 0` and `num_samples` = whole recording.
* `label.kind = "human"`, `reviewed = false` unless the source says otherwise. Targets in `itn`/`romanized`
  must be user-supplied with `derivation` `human` or `imported_verified`; nothing is generated.
* Rows with a `hard_fail` reason never reach `canonical.parquet`. `run.hard_fail_policy`: `quarantine_rows` (default) turns row-level
  TEXT hard-fails (`native_residual_digit`, `banned_token`, `unexpected_control_chars`, `tokenizer_unk`, `tokenizer_roundtrip_failed`,
  `token_length_exceeded`) into quarantined rows (`decision: fail`, original text kept, reason in `quarantine.parquet` and the QA
  sidecar, listed in the HTML report under "Rows to fix"); the run continues. Structural failures (undecodable/missing audio, duplicate
  ids, bad mode) still stop the run. `abort` stops the run with exit code 3 on any hard fail after writing the offending items to
  `rejects.parquet`; `quarantine` records every hard-fail item in `rejects.parquet` and completes (status `HAS_HARD_FAILS`).
  A downstream gate must refuse in that status.
* `warn` rows are kept and annotated; warning budgets are evaluated per stratum in `FINAL.json`. **`FINAL.json.budget_exceeded`
  (bool) is true iff any stratum exceeds any budget; `budget_exceedances` lists them. `status` stays `OK` (it is about hard fails):
  the back-half gate MUST fail when `budget_exceeded` is true.**
* ZWJ (U+200D) / ZWNJ (U+200C) are never deleted. If the tokenizer cannot encode them the row is quarantined (original text and edit
  trace intact; reason `text_join_control_unrepresentable` when the contracts registry has it, else `script_purity_quarantine` with
  sidecar detail `join_control_unrepresentable_by_tokenizer`); a corrected target must be supplied explicitly to pack it.

### `final/rejects.parquet`

`item_id`, `stage`, `reason_code`, `severity`, `detail` (string, no absolute paths), `lang`, `source_id`,
`source_record_id` (as given by the source, pseudonymise on export). Items with no usable audio hash use
`item_id = "item-<sha256(source_id:source_record_id)[:24]>"`.

### `final/qa_sidecar.parquet`

`segment_id`, `example_id`, `decision`, `health_score` (double, advisory), `sidecar_json` (an `itdb.qa/v1.0`
document, authoritative), and the flat measurements the back half's report plots: `rms_dbfs`, `peak_dbfs`, `lufs`,
`dc_offset`, `clip_fraction_hard`, `clip_fraction_near`, `snr_wada_db`, `speech_ratio`, `leading_silence_sec`,
`trailing_silence_sec`, `bandwidth_hz`, `chars_per_sec`, `words_per_sec`, `tokens_per_sec`, `script_purity`,
`n_unk`, `n_tokens`, `stratum` (`<lang>|<mode>|<source_id>`).

### `final/edit_traces.parquet`

`edit_trace_ref`, `example_id`, `profile` (e.g. `hi-Deva`), `normalizer_revision`, `ops_json` (list of
`{op, start, end, before, after, rule}` over the raw string, codepoint offsets).

### `final/FINAL.json`

```json
{"schema_version": "itdb.rundir/v1", "contract_version": "itcontracts/1.0", "status": "OK|HAS_HARD_FAILS",
 "counts": {"canonical": 0, "quarantine": 0, "rejects": 0},
 "files": {"canonical.parquet": "<sha256>", "...": "..."},
 "tokenizer": {"model": "core|flex", "tokenizer_hash": "<sha256>"},
 "qa_config_hash": "<sha256>", "recipe_hash": "<sha256>", "code_revision": "<str>",
 "contracts_lock_sha256": "<sha256>", "git_commit": "<sha or empty; informational>",
 "max_tokens": null, "max_tokens_unset": true,   # unset = rows were NOT length-filtered against the decoder budget
 "budget_exceeded": false, "budget_exceedances": [{"stratum": "", "check": "", "rows": 0, "flagged": 0, "fraction": 0.0, "budget": 0.0}],
 "warning_budgets": {"<stratum>": {"rows": 0, "<check>": {"warn": 0, "fraction": 0.0, "budget": 0.0, "exceeded": false}}},
 "health": {"mean": 0.0, "advisory_only": true}}
```

## Stage directory

```
stages/<NN>_<id>/
  part-00000.parquet ...   # stage output rows (column `record_json` + `item_id`), sorted by item_id, <= part_rows per part
  rejects.parquet          # stage rejects (may be empty)
  metrics.json             # counts and stage metrics
  stage.provenance.json    # code revision, package versions (soxr/soundfile/numpy), input digests, config
  _SUCCESS.json            # commit marker, written last: stage_key, output file sha256s, counts
  .work/<stage_key16>/chunk-*.json   # per-chunk checkpoints (deleted on commit unless --keep-work)
```

`stage_key = sha256(canonical_json({stage, stage_version, params, sorted input digests, code_revision, asset
digests, dep versions}))`. `code_revision` = package version + hash of the package source (core sub-packages + the stage's own) +
optional `run.code_revision` label; dep versions include contracts, numpy, scipy, pyarrow, soundfile, soxr, pyloudnorm, webrtcvad,
regex, pydantic, PyYAML, sentencepiece, lhotse, libsndfile/libsoxr, ffmpeg and the sha256 of `contracts.lock.json`. The ingest
input digest includes every resolved source setting and each source audio file's full sha256 (`run.verify_sources: false` opts out to
size+mtime+sampled hash; the audio stage still verifies the full hash). A stage is reused iff `_SUCCESS.json` exists with the same `stage_key` and all listed
output digests verify. Chunk checkpoints make a killed stage resume at chunk granularity; the final bytes are
independent of when/where it was killed.

## Mode / language notes consumed downstream

* Sindhi (`sd`): see `docs/data/known_limitations.md`. `sd` rows are Devanagari (`script = Deva`); Arabic-script `sd` is
  quarantined (`quarantine.parquet`, reason `script_purity_quarantine`, sidecar detail `sd_arabic_unsupported_by_tokenizer`).
* Decisions: `pass` (no codes), `warn`, `review` (canonical.parquet) and `quarantine` (quarantine.parquet). A QA measurement
  without a registered reason code is an `ADVISORY` check + `advisory_flags` entry only (docs/data/known_limitations.md item 5).
* Edit-trace ops are sequential: each op's offsets index the input of its step (`invisible`, `nfc`, `punct`, `space`,
  `profile`), so replaying the steps in order reproduces `text.canonical` from `text.raw`.
* `final/` is the only thing downstream packages may read; `stages/` layout may change within a minor version.
