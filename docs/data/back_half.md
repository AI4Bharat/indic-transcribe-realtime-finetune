# Data back half: dedup, splits, mixing, packing, report, attestation

Input: the front half's `<run_dir>/final/` (see `interfaces.md`). One command does everything:

```bash
itdb backhalf <run_dir> <out_dir> --registry splits.json [--tokenizer-dir DIR] [--lhotse-readback] [--split-ratios TRAIN,DEV,TEST] [--resplit]
itdb readback <out_dir>/packed
itdb verify-attestation <out_dir>/gate_attestation.json <out_dir>/packed
itdb input-cfg <out_dir>      # write input_cfg.<fmt>.abs.yaml again after moving <out_dir>
itdb doctor --repo .
```

Exit codes of `backhalf`: 0 PASS, 1 FAIL, 2 UNVERIFIED, 3 refused (front half not OK, no row eligible for training, an empty train or dev split, or split ratios changed without `resplit`). UNVERIFIED means insufficient evidence, for example no tokenizer directory.
The model is taken from `FINAL.json`; `--model core|flex` is optional and a value that contradicts `FINAL.json` is refused, so drop the flag. Keep `--registry` between runs: it freezes every published segment and group so appending data never moves an
existing item between splits.

## Stages (each is a plain function; Parquet/rows in, rows out)

| Stage | Module | Notes |
|---|---|---|
| dedup | `dedup.run_dedup` | exact PCM / span / interval edges; deterministic log-mel fingerprint (33 bands x 32-bit sub-fingerprints, vote-then-verify) for near duplicates: candidates are pairs with at least 8 frames at one time offset that agree in three of the four bytes of the 32-bit sub-fingerprint, and every candidate is confirmed by bit similarity. Keys shared by more than 2,000 frames (silence) are skipped and reported in `dedup.json` (`stats.near_index`, `stats.near_index_warnings`); thresholds are fixed in the code; connected components -> `grouping.duplicate_cluster_id`; non-representative near-duplicates get `review` + `near_duplicate_review` and are never deleted; text duplicates are reported, never merged |
| split | `split.assign_splits`, `check_leakage` | atomic groups = closure of recording, speaker, document and duplicate cluster; hash assignment until frozen by the registry; bridging segments are quarantined (`*_split_leakage`), never moved |
| mix | `mix.build_mix`, `simulate`, `emit_input_cfg` | hours mass, temperature on language (alpha 0.5), source cap, flex mode fractions; Lhotse weights are utterance-draw probabilities (audio share / mean duration); `simulate` checks the realised audio shares |
| pack | `pack.pack_dataset`, `readback` | flat JSONL, NeMo tar, Lhotse SHAR; members named `audio/<h2>/<segment_id>.flac` (SHAR: `<example_id>`); shards close at 1 GiB or 5,000 examples |
| report | `report.build_report` | one static HTML file, no scripts or external resources; flagged rows link into the canonical FLAC with `#t=start,end` |
| attest | `attest.build_attestation`, `verify_attestation` | PASS / FAIL / UNVERIFIED with per-invariant evidence in `attestation_evidence.json`; the health score is displayed, never used |

## Build time

One measured build before the near-duplicate fix took about 2.8 h for 18k clips (38 h of audio) at 32 workers, nearly all of it in the back half.
This is a single measurement, not a benchmark. The near-duplicate search was the part that grew with the square of the clip count. After the fix,
the whole dedup step on synthetic random fingerprints takes 41 s for 18,900 clips (47 h) (before: 193 s for 2,100 clips). On the same real 18k
Kannada clips at 32 workers, on a node shared with other jobs, the whole back half took 624 s (dedup about 104 s) against 10,274 s with the old
code, and found the same near-duplicate pairs (none) as the old code. One measurement each. Fingerprints are still computed in one process, and
the search holds all fingerprints in memory (about 50 bytes per 16 ms frame, an estimate: roughly 0.5 GB for 40 h of audio).

**What near-duplicate detection catches.** Near-duplicate detection was measured on real speech with planted copies of 18k Kannada clips: it found gain changes, -20 dB copies, 64 kbps mp3 and 44.1 kHz resamples, but not copies shifted by 100-300 ms, 32 kbps mp3, 12-24 kbps opus, added white noise (30/20 dB) or 8 kHz resamples (255 of 950 planted copies found). Do not rely on it to catch re-encoded or shifted copies of the same recording; group by recording or speaker to keep such copies in one split.


## Output layout

```
<out>/canonical.parquet quarantine.parquet dedup.json split_report.json split_registry.json leakage.json
      eval_adequacy.json mix.json mix_simulation.json readback.json input_cfg.{shar,nemo_tar}.yaml input_cfg.{shar,nemo_tar}.abs.yaml
      split_registry.json.replaced (after a re-split) refused.json (only when the back half refuses)
      gate_attestation.json attestation_evidence.json report/index.html
      packed/pack_index.json examples.jsonl
             flat/<split>.jsonl  flat/audio/<h2>/<segment_id>.flac
             nemo_tar/<split>/<lang>/<mode>/<source-slug>/audio_<k>.tar sharded_manifests/manifest_<k>.json manifest.jsonl shards.json
             shar/<same family dirs>/cuts.<k>.jsonl.gz recording.<k>.tar
```

`input_cfg.<fmt>.yaml` is a bare YAML list of dataset groups (NeMo iterates the file as that list) with paths relative to the file; its hash is
recorded in `packed/pack_index.json`. `input_cfg.<fmt>.abs.yaml` is the same list with absolute paths for feeding NeMo directly (not hashed).
`flat` must stay in `formats`: without it there is no `dev.jsonl`, and the fine-tune gate binds validation only to a flat dev manifest.
The packer clears an earlier pack from `packed/` before writing and refuses a `packed/` directory that holds anything that is not part of a pack.
SHAR cuts carry `source_lang`, `target_lang`, `lang`, `taskname`, `pnc`, `itn` and `romanized` in `custom`, with the same values as the NeMo-tar manifest rows.

`examples.jsonl` is derived from the canonical rows and is the read-back oracle: every format must reproduce its ids,
text, sample counts and PCM hashes, and the three formats must agree with each other.

## Verification that needs the cluster

* `pack.readback_nemo`: real NeMo 3.x dataloader batches and the Canary frontend over the packed families.
* NeMo 3.1's tarred reader groups manifest rows by an INTEGER `shard_id` (and derives the shard id from `audio_<k>.tar` /
  `manifest_<k>.json`): NeMo-tar manifests carry `shard_id: <k>` (int); the string id (`shard-000000`) and `nemo_shard_id` live in
  our own `shards.json`. The `input_cfg` leaf key is `tarred_audio_filepaths` (PLURAL): verified against NeMo 3.1.0 source
  (`cutset.py::read_nemo_manifest` reads `tarred_audio_filepaths`; the singular form in its docstring is silently treated as
  non-tarred and fails to load audio).
* **NeMo read-back is required for a NeMo-tar PASS**: used automatically when NeMo is importable in the running interpreter; otherwise set `ITDB_NEMO_PYTHON` (or `--nemo-python`) to a NeMo 3.x interpreter.
  Without it the attestation is UNVERIFIED (`shard_counts_match`), never PASS.
* `itdb backhalf` and the BackHalf stage share `load_verified_final`: FINAL.json status must be OK, every listed hash must match,
  the model is taken from FINAL.json (a contradicting `--model` is refused, exit 3).
* The attestation binds `pack_index.json` and a hash closure of every packed file; `verify-attestation` re-hashes all of them, fails on files the index does not name, and checks the `input_cfg` files beside the pack against the hashes in `pack_index.json`; exit code 0 for PASS, 2 for a matching UNVERIFIED attestation, 1 otherwise.
  Front-half budget exceedances (FINAL.json) are copied in as `front:<stratum>:<bucket>` entries and fail the gate.
* `--export-profile public` fails closed unless every source has `redistribution_allowed: true` and a registered licence.
* The split registry is committed only on a PASS attestation (`split_registry.candidate.json` otherwise). The registry records the split ratios and salt: other ratios are refused (exit 3) until `resplit` is set, and the old registry is then kept as `<registry>.replaced`. On a small corpus one whole group per language can be moved into an empty split (listed in `split_report.json`, `rebalanced`); if train or dev is still empty the back half writes `refused.json` and stops.
* The tokenizer zero-unk gate needs the released tokenizer files (`--tokenizer-dir`); without them the attestation is UNVERIFIED.
