# Evaluation

```bash
itf eval --model model.nemo --manifest heldout.jsonl --out eval/run1 \
         --ruler-status "TEST split; nothing selected, tuned or gated on it"
```

The manifest needs `audio_filepath`, `duration` (optional: read from the audio header when absent), `text` (reference) and a language
(`target_lang` / `lang`). `source_lang == target_lang` always. Optional: `references` (alternates) and `is_silence: true`.
Outputs: `eval_report.json`, `eval_report.md`, `utterances.jsonl` (per-utterance rows; the input of `itf certify`). The report stores
file base names and hashes only, never your paths.

**Language codes** are the model's own: ISO 639-1 two-letter codes where one exists (`kn`, `hi`, `ta`; **not** `kan`, `hin`, `tam`),
three-letter ISO 639-3 codes for the rest (`brx doi kok mai mni sat bho bhb hne bgc`). An unknown code is refused with the code to use
(`unknown language code 'kan' (did you mean 'kn'?)`) instead of failing inside NeMo.

**Modes.** `itn` / `romanized` must be the strings `"true"` / `"false"` (as `itdb` writes them) or JSON booleans; alternatively give a
`mode` column (`native`, `itn`, `romanized`). Other spellings (`"yes"`, `"1"`, `"<|itn|>"`) are refused, because reading them as false
would decode and score an ITN row as native. `itn` and `romanized` both true is invalid.

**`--family <core|flex>`** refuses languages and modes the model lacks (for example an `itn` row given to the Core model). In a single-model
repository the default is that repository's model.

**Audio paths.** An absolute `audio_filepath` is used as is; a relative one is resolved against the directory of the manifest that
names it (what `itdb` writes in `packed/flat/`).

**Device.** `--device auto|cuda|cpu` (default `auto`: GPU when visible, else CPU). On a machine without CUDA `itf eval` warns and decodes on the CPU, which is slow (10 clips took 3.5 min on a 16-core laptop).

## Metrics

- **Cell** = (language, mode). Cell WER/CER = total errors / total reference words (or characters) in the cell.
- **Macro** = unweighted mean over cells; utterances are never concatenated across cells. The pooled
  **micro** number is printed for reference only and is never used for selection.
- Raw and normalised are both reported. I/D/S counts are kept per cell.
- Cells below 100 utterances or 10 minutes are flagged `claimable: no`; below 500 utterances they warn.

## Normaliser `oiwer_compatible_v1`

NFC; strip `<|...|>` literals; casefold **Latin letters only**; drop apostrophes; every other punctuation or
symbol character (including the danda and Arabic punctuation) becomes a space; collapse whitespace.
Combining marks and ZWJ/ZWNJ are kept (Kashmiri diacritics must survive); digits are never converted. The
normaliser is uniform across languages in v1; the `lang`/`mode` hook exists for per-language profiles.
CER is computed over the normalised string including single spaces.

"OIWER-style" multi-reference scoring takes, per utterance, the alternate reference with the fewest errors.
It is an approximation, **not** the OIWER lattice scorer; the report states `scorer: min-over-references`.

## Safety metrics (each next to its null)

| metric | null shown beside it |
|---|---|
| silence hallucination (non-empty output on empty-reference / `is_silence` rows) | 0 (undefined, and flagged, if the suite has no silence rows) |
| literal `REDACTED` rate | rate in the references |
| `<unk>` / U+FFFD rate | 0 |
| wrong-script rate (letter purity < 0.95 or unexpected run >= 3, per expected scripts of the mode) | same rule on the references; `excess` = hypothesis minus reference |
| repeat-loop rate (> 5 identical consecutive words, absent from the reference) | rate in the references |
| runaway insertion rate (normalised hypothesis more than 3 times as long as the reference, in words and at least 10 words longer, or in characters without spaces and at least 50 longer) | 0 |

Every runaway-insertion row is listed in `eval_report.md` by id, with its word and character counts and roughly how many WER points of
its cell it accounts for. One such decode on a 150-utterance language can add more than 10 points to that language's WER, so read
the list before reading a WER difference. A runaway inside one long token (a digit string with no spaces) shows in characters and
CER and may barely move WER. The repeat-loop rate sees only one word repeated in a row; the runaway rule also catches repeated
phrases and unspaced runs.

## RTFx

audio seconds / wall seconds of the `transcribe` call, including audio loading, batched. It is a throughput
number, not a latency benchmark. Batch-1 p50/p90/p99 and peak GPU memory are **not** measured in v1.

## Verification status

`itf eval` has been run on a GPU (NeMo 3.0.0, one H100) in the fresh-user runs recorded in the README (Core: 4 languages, 8 held-out
utterances each; Flex: 4 languages x 3 modes, 6 utterances per cell with pseudo ITN / romanized references), and the scoring path is
the one CPU-tested. Those runs predate the language-code check, the strict mode parsing, `--family`, manifest-relative audio and the CPU
fallback: those changes are covered by CPU unit tests, and the changed code has not been re-run on a GPU. The per-mode checks beyond WER
are described in [flex_modes.md](flex_modes.md). To run the NeMo end-to-end test yourself:
`cd packages/finetune && pytest -m nemo tests/nemo` with `ITF_CORE_NEMO` and `ITF_EVAL_MANIFEST` set.
