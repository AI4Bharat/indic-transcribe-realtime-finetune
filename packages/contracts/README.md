# indic-transcribe-contracts

Shared, versioned contracts for the `indic-transcribe-data` (data builder) and `indic-transcribe-finetune`
(fine-tuning) repositories. Both pin this exact wheel (`indic-transcribe-contracts==1.0.4`, plus its SHA-256), so the
language inventory, prompt tuples, tokenizer identity and manifest schemas cannot drift between producer and consumer.

* contract version: `itcontracts/1.0` (schemas are additive-only within a major version)
* runtime dependency: `jsonschema`; the tokenizer gate additionally needs `sentencepiece` (`pip install .[tokenizer]`)
* nothing here touches audio, GPUs, the network, or the released model weights

## What is in the package

| Module | Purpose |
|---|---|
| `languages` | Core 25, flex 27 and realtime 27 inventories (exact order), name, ISO 639-3, scripts, digit sets, family group |
| `realtime` | Realtime family (1.0.4): prompt indices, per-language tokenizer lock (27 SentencePiece models), `RealtimeTokenizerGate`, text-contract rules |
| `scripts` | Script profiles (Unicode ranges, native digit ranges), `script_purity`, `residual_digits` |
| `modes` | `native` / `itn` / `romanized` registry, prompt-slot tuples, 10-token prompt layout, per-model mode support |
| `tokenizer_lock` | SHA-256 lock of the released tokenizer files, vocab-size check (7152), `TokenizerGate` |
| `schema_defs`, `schemas/*.json` | Versioned JSON Schemas (draft 2020-12), generated from code and checked in |
| `validators` | Schema validation plus cross-field contract rules; `validate(name, doc, model=...)` |
| `reason_codes` | Reason-code enum with severity (`hard_fail`, `quarantine`, `review`, `warn`) |
| `text_checks` | Deterministic target-text checks: NFC, controls, banned tokens, native digits, script purity |
| `policy` | Frozen v1 numeric policy (durations, clipping, purity, shards, verifier bands) |
| `targets` | Static `_target_` registry, namespace `itdb.processors.*` only |
| `lockgen`, `contracts.lock.json` | The lock other packages pin; `itcontracts verify-lock` |
| `testing.fixtures`, `testing.mutations` | Golden rows and a deterministic mutation generator |
| `examples/` | Golden manifests that validate against the schemas |

## Language registries

```python
from indic_transcribe_contracts import CORE_LANGUAGES, FLEX_LANGUAGES, get_language
CORE_LANGUAGES   # as bn brx doi gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur en bho bhb   (25)
FLEX_LANGUAGES   # CORE + hne bgc                                                                      (27)
get_language("ks").scripts      # ("Arab",)  -- Kashmiri marks are preserved, never stripped
```

Accepted orthographies in v1: `kok-Deva`, `ks-Arab`, `sd-Deva` (primary; `sd-Arab` stays readable but the released tokenizer cannot encode it), `mni-Mtei`, `sat-Olck`; every code must have a
`<|xx|>` token in the model's released `tokenizer_spl_tokens.model` (core has no `hne`/`bgc` token; this is tested).

## Modes and prompt tuples

| mode | itn | romanized | prompt slots 6, 7 | core | flex |
|---|---|---|---|---|---|
| `native` | `"false"` | `"false"` | `<\|noitn\|>` `<\|noromanized\|>` | yes | yes |
| `itn` (mixed script) | `"true"` | `"false"` | `<\|itn\|>` `<\|noromanized\|>` | no | yes |
| `romanized` | `"false"` | `"true"` | `<\|noitn\|>` `<\|romanized\|>` | no | yes |

`(true, true)` is invalid everywhere. `mixed_itn` is a documentation/search alias (`resolve_doc_alias`) and is never valid
stored data. The prompt is always the fixed ten tokens
`<|startofcontext|><|startoftranscript|><|emo:undefined|><|LANG|><|LANG|><|pnc|><|noitn|/|itn|><|noromanized|/|romanized|><|notimestamp|><|nodiarize|>`;
tests compare the derived native ids with the ids stored in the released `tokenizer_config.json`.

## Tokenizer lock and gate

```python
from indic_transcribe_contracts import TokenizerGate
gate = TokenizerGate("path/to/indic-transcribe-flex", "flex")   # refuses files that differ from the locked SHA-256
res = gate.check("आज मौसम बहुत अच्छा है.", "hi", "native")
res.ok, res.n_unk, res.reasons                                   # encode -> ids -> decode round trip, zero <unk>
```

Layout: ids `[0,1152)` come from the per-model spl tokenizer, `[1152,7152)` from the shared multilingual model; decode is
piece-join exactly as in the released `tokenization_indic_canary.py`. A round trip that is not identical (for example
because SentencePiece's NFKC folds a ligature) is reported as `tokenizer_roundtrip_failed`.

### Tokenizer findings (measured on the released files)

* U+0964 danda, U+0965, U+06D4, curly quotes, en/em dashes and the rupee sign encode to `<unk>`. Use ASCII `.`, `,`, `?`.
* Standard Sindhi implosive and retroflex letters (for example the letters for ڄ ڏ ڻ ٺ ٿ ڪ ڳ) are `<unk>`, so ordinary
  Sindhi text fails the zero-unk gate. The gate surfaces this; it does not repair it.
* Sample sentences used in the tests are in `tests/samples.py`; entries marked LOW were written by a non-native author
  and only exercise script and tokenizer coverage.

## Realtime family (added in 1.0.4)

```python
from indic_transcribe_contracts import REALTIME_LANGUAGES, tokenizer_gate, check_realtime_text
REALTIME_LANGUAGES                      # core 25 + bgc hne: the order of the model's vocabulary offsets, never reorder
gate = tokenizer_gate("path/to/realtime-tokenizers", "realtime")   # <dir>/<lang>/tokenizer.model, 27 files, SHA-256 locked
gate.check("आज मौसम बहुत अच्छा है", "hi").ok                         # zero <unk> and an exact round trip, in hi's own vocabulary
check_realtime_text("आज 5 बजे", "hi").reasons                       # ['native_residual_digit']
```

One SentencePiece model per language (256 pieces, `<unk>` = 0), no prompt tokens: the manifest field `target_lang`
selects the tokenizer and the prompt index (`realtime.PROMPT_INDEX`). `hub.extract_tokenizer(nemo, "realtime")` writes
the per-language layout from the released `.nemo`. Targets follow the model's output convention (letters and spaces,
apostrophe in `as brx doi or pa en`).
The rules and the measurements behind them are in `docs/data/realtime_text.md`.
Manifest rows use `realtime_manifest_row.json` (`itdb.nemo-rnnt-prompt/v1.0`: no `itn` / `romanized` / `pnc`). The gate
attestation gains optional `survival`, `unk_rates` and `transliterated_rows`; the run manifest accepts family
`realtime` and the regimes `heads_only` and `encoder_top_n`.

## Schemas (`src/indic_transcribe_contracts/schemas/`)

| Schema file | Version string | Used for |
|---|---|---|
| `canonical_manifest_row.json` | `itdb.canonical/v1.0` | canonical row incl. provenance, label, quality, grouping |
| `nemo_manifest_row.json` | `itdb.nemo-aed/v1.0` | NeMo AED training row: `audio_filepath duration text lang source_lang target_lang taskname itn romanized pnc` + ids |
| `qa_sidecar.json` | `itdb.qa/v1.0` | per-segment QA checks and decision |
| `reason_codes.json` | enum | reason codes |
| `gate_attestation.json` | `itdb.attestation/v1.0` | data gate result consumed by the fine-tuner |
| `run_manifest.json` | `itf.run-manifest/v1.0` | training run record; all runtime pins mandatory, no extras |
| `license_registry.json` | `itcontracts.license-registry/v1.0` | allowlist-only licence closure |

Rules: unknown properties are errors, there is no type coercion (`itn`/`romanized` are the strings `"true"`/`"false"`,
`pnc` is `"yes"`), non-finite numbers are rejected, patterns use a true end-of-input assertion (a trailing newline never
passes). Canonical-row rules beyond JSON Schema: language/script/mode consistency, `duration == num_samples/16000`,
the selected `output_mode` target must exist, hard-fail text defects are only allowed as an explicitly recorded
`decision=fail`, quarantine/review defects must be listed in `quality.reason_codes`, pseudo-labelled rows are train-only.
Learned QA checks can never `fail`. `PASS` attestations require every invariant true and every warning budget met.
Health scores are advisory.

```python
from indic_transcribe_contracts import validate, assert_valid
validate("nemo_manifest_row", row, model="core")   # [] when valid, else a list of error strings
assert_valid("gate_attestation", doc)               # raises ContractError
```

CLI: `itcontracts validate nemo_manifest_row manifest.jsonl --model flex`, `itcontracts verify-lock`,
`itcontracts build-schemas | build-examples | build-lock` (release process).

## Versioning

`itcontracts/<major>.<minor>`. Within a major version schemas only gain optional properties and enum values;
`is_compatible(row_version, supported)` accepts same-major rows with a minor not newer than the reader. Consumers pin
`indic-transcribe-contracts==1.0.4` and the wheel SHA-256 and compare `contracts.lock.json` hashes.

## Tests

```bash
pip install -e ".[test]"
export INDIC_TRANSCRIBE_TOKENIZER_DIR=/path/containing/core-and-flex   # OPTIONAL: each with the released tokenizer files (default: extracted from the fetched .nemo, see hub.py)
pytest
```

Tokenizer tests need the released `tokenizer_spl_tokens.model` / `tokenizer_multilingual.model` of each model in
`<dir>/core` and `<dir>/flex` (they are not redistributed here); without them those tests skip.
The mutation suite generates at least 10,000 distinct invalid NeMo rows and 10,000 invalid canonical rows plus per-schema
mutants for the other documents and asserts every one is rejected (`testing.mutations.generate`).
