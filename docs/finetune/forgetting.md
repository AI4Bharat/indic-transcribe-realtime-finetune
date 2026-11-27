# Forgetting certification

`itf certify` answers one question: *did fine-tuning hurt what it should not have hurt?* It never says
"pass" on thin evidence.

## Inputs

`itf eval` output (`utterances.jsonl`) for the **base** and the **fine-tuned** model, on the **same**
utterances (paired by `id`). The pack should cover every language you want to certify and, for Flex, all
three modes. Minimum per language x mode cell: **500 utterances and 60 minutes**; the repository ships no
audio for this, you supply a licensed pack. Below the minimum the cell is `insufficient_evidence`.

## Retained-language evidence

Forgetting is a claim about what was **not** fine-tuned. If only the fine-tuned language is evaluated, no cell that could regress
is present and `pass` would be the default outcome, so the forgetting gate then returns `insufficient_evidence`:

* with `--target-lang L` (repeatable): at least one evaluated language must not be a target language;
* with no `--target-lang`: at least two languages must be evaluated (nothing says which one was fine-tuned);
* `--retained-lang L` (repeatable) makes `L` mandatory in **every mode of the model**; a missing cell is `insufficient_evidence`.

`forgetting.json` has a `coverage` block (evaluated, target and retained languages, and the supported languages that were not
evaluated) and `itf certify` warns which languages the certification says nothing about. A `pass` covers only the languages in the pack.

## Rule (per language x mode cell, normalised WER)

```
margin = max(1.0 pp, 5 % of the base WER)        delta = WER_finetuned - WER_base
95 % paired bootstrap CI over utterances (seeded, 1000 resamples by default)

pass                   CI upper bound <= margin          (non-inferiority shown)
fail                   CI lower bound >  margin          (regression beyond the margin shown)
insufficient_evidence  CI straddles the margin, cell too small, or cell missing on either side
```

A cell is never `pass` on a point estimate. Macro limits are **warnings only** (retained-language macro
+0.50 pp; Flex per-mode macro +0.75 pp). `--target-lang` adds the target-improvement rule (relative macro
improvement >= 2 %); `--new-language` waives it when the base has no score.

## Safety gate

Silence hallucination <= 0.01 and no more than +0.5 pp over base; literal `REDACTED` rate <= 0.001; zero
`<unk>`/U+FFFD in hypotheses; wrong-script excess no more than +0.5 pp over base; no more runaway-insertion rows than the base model on the same suite
([evaluation](evaluation.md#safety-metrics-each-next-to-its-null)). Silence hallucination is measured on rows with
`is_silence: true` or an empty reference: a suite with no such rows leaves it unmeasured, so the safety gate is
`insufficient_evidence`, not `pass`.

## Publish state

`itf certify` writes `forgetting.json` and `publish_state.json` and exits 0 only on `pass` (2 otherwise).
The state is the conjunction of ten gates. `itf certify` **computes** four from its inputs: `run_manifest_valid` (needs `--run-dir`),
`forgetting`, `flex_modes` (not applicable for Core) and `safety`. The other six must be **supplied** with `--gate-file`:
`licence_closure`, `secret_path_scan`, `benchmark_usage_declared`, `exact_overlap_zero`, `tokenizer_parity`, `export_roundtrip`.
Without gate files those six are `insufficient_evidence` ("gate not evaluated"), so `itf certify` can at best exit 2.
`--override "<reason>"` stamps the state `unverified` with a model-card warning; it never becomes `pass`.

### Gate files

A gate file is a JSON object `{gate: {"state": "pass|fail|insufficient_evidence", "reasons": [..]}}`, `--gate-file` is repeatable.
`not_applicable` is refused in a gate file: every supplied gate applies to every model, and only `itf certify` decides that a
gate does not apply (`flex_modes` for Core).

* Only the six supplied gates may appear. A computed gate (`run_manifest_valid`, `forgetting`, `flex_modes`, `safety`) is refused
  (`is computed by itf certify`): a file can never replace a computed `fail`. An unknown key or a bad shape is an error, not ignored.
* When two files give the same gate, the worse state stands. The file name and its sha256 are recorded in `publish_state.json`.
* **Evidence is bound to one run and one export.** A gate file carries a `"subject"`: `itf scan|parity --gate-out` write the sha256 of
  the export's `MODEL_PROVENANCE.json` (which lists the sha256 of every exported file) and the `run_id` of the run it was exported from.
  `itf certify --export <export dir>` checks that:
  * the export's files still have the sha256 recorded at export time, the directory holds nothing else, and the export is not stamped
    UNVERIFIED (else `export_roundtrip` fails);
  * the export was made from `--run-dir` (same `run_id`, else `run_manifest_valid` fails; a run prepared by an older itf has no `run_id`
    and cannot be certified);
  * `licence_closure`, `secret_path_scan`, `tokenizer_parity` and `export_roundtrip` files name this export (another export: `fail`;
    none, e.g. hand-written: `insufficient_evidence`);
  * the two declarations name this run (`"subject": {"run_id": "..."}`) or this export;
  * `--ft-results` come from an `itf eval` of a file of the export (`model.nemo`) and `--base-results` from its base model, read from the
    `eval_report.json` next to each `utterances.jsonl` (another model: `forgetting` / `safety` fail; no report: `insufficient_evidence`).
  Without `--export` the four export gates stay `insufficient_evidence`, so certify cannot pass. Certification is of a `--format nemo`
  export; a safetensors or adapter package of the same run is checked by its own `itf parity`, not certified.
* Writers: `itf scan <export dir> --gate-out gates_scan.json` writes `secret_path_scan` (and `licence_closure` when the directory is an
  export); `itf parity ... --gate-out gates_parity.json` writes `export_roundtrip` and `tokenizer_parity`.
* `benchmark_usage_declared` and `exact_overlap_zero` are statements only you can make; write them by hand, after you have done the
  checks they name (a gate file is not evidence by itself, and the file is recorded with its hash so the claim is auditable).
  `run_id` is in `runs/my-run/run_state.json`:

```json
{
  "subject": {"run_id": "<run_id of runs/my-run>"},
  "benchmark_usage_declared": {"state": "pass", "reasons": ["held-out pack = <name and version>; used only as the ruler, never for training, selection or tuning"]},
  "exact_overlap_zero":       {"state": "pass", "reasons": ["exact-duplicate check of training audio and text against the held-out pack: 0 matches (<how it was checked>)"]}
}
```

```bash
itf scan export --gate-out gates_scan.json
itf parity --source <base .nemo> --source-weights runs/my-run/checkpoints/<ckpt> --exported export/model.nemo --kind nemo \
    --family realtime --fixtures parity_fixtures.jsonl --gate-out gates_parity.json
itf certify --base-results eval/base/utterances.jsonl --ft-results eval/ft/utterances.jsonl --family realtime \
    --target-lang hi --run-dir runs/my-run --export export --out eval/cert \
    --gate-file gates_scan.json --gate-file gates_parity.json --gate-file gates_declared.json
```

## Checkpoint selection

Selection score = unweighted mean over (language, mode) cells of normalised WER, `inf` if the point-estimate
regression guard trips. Use `train.monitor=val_macro_wer` with validation loaders named `<lang>-<mode>`
(e.g. `hi-native`); the callback is implemented but **unverified inside a real training run**.
`itf average` then averages the top-5 guarded checkpoints ([export](export.md)).
