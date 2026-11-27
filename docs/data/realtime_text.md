# Realtime: the text contract

This page is for the `realtime` family (Indic-Transcribe Realtime: streaming FastConformer, RNNT + CTC, 27 languages,
native script only). Audio handling, QA, dedup, splits, packing and the attestation are the same as for the other
families ([front_half.md](front_half.md), [back_half.md](back_half.md)). What differs is the transcript.

```bash
itdb make-fixture /tmp/rt-fixture --n 24 --model realtime      # synthetic corpus + recipe
itdb run recipes/short_clips_realtime.yaml --run-dir work/realtime-example --workers 8
```

## The rule

**A training target must be what the released model would write for that audio.** Not what its tokenizer could encode.

The released model writes letters and spaces: English in lower case, every other language in its own script, and the
apostrophe in six languages where it is part of spelling. It writes no other punctuation, no digits and no Latin letters
in a non-English language. Fine-tuning on targets that break this teaches the model a new output habit on a few hours
of data, and the result looks like forgetting.

| Measured on | Result |
|---|---|
| Model output (58,127 utterances of an internal 15-language Indic evaluation set, RNNT, 3840 ms lookahead) | 0.00 % of hypotheses contain a digit, a Latin letter or `<unk>`. Across all our stored hypotheses at that lookahead (405,903 utterances, 25 languages) the only non-letter characters are the apostrophe (next row) and 7 danda. |
| Model output, apostrophe | emitted in `as` (29 % of hypotheses), `brx`, `doi`, `or`, `pa`, `en`; in no other language |
| References of the same evaluation set (human transcripts) | 48.7 % of Indic utterances contain Latin letters (Hindi 73.3 %, lowest language 31.7 %); 6.9 % contain digits (Hindi 21.1 %). The references are lattices with spelling alternatives, so the Latin share is an upper bound. |
| The released tokenizers (27 SentencePiece models, 256 pieces each) | In 23 languages nothing but letters is encodable. `en`, `bho` and `bhb` can encode digits, `en`/`bho`/`hi` some punctuation, `bhb` Latin. The model emits none of it, so the contract does not allow it either. |

These numbers were measured by us on internal data that is not published; they are quoted to explain the rules, not as
a benchmark.

## What the text stage does (`itdb.processors.RealtimeTextNormalizer`)

Two kinds of action, never mixed: **edits that cannot change the spoken words** are applied and recorded in the edit
trace; **anything that would change the words** quarantines the row with a reason code and leaves the text as it was.

Applied automatically, in this order (`text/realtime.py`, revision `itdb-rt-v2+1dfc4ae5dfb7ddb3`):

| Step | Edit |
|---|---|
| invisible | BOM, bidi controls, zero-width space, word joiner, soft hyphen, variation selectors removed |
| apostrophe | look-alikes U+02BC, U+00B4 and the full-width apostrophe become `'`; double primes (`″`) become `"` |
| nfkc | NFKC per word (the tokenizer applies NFKC itself; the stored target is made its fixed point). A sign that NFKC would spell out in letters (`™` to `tm`, `㎏` to `kg`) is left alone and the row is quarantined |
| case | English only: lower case |
| punct | every punctuation mark, and every symbol that is not read aloud, becomes a space, **in every language**: `. , ? ! ; : - " । ॥ ، ؟ ۔`, ellipsis, en and em dashes, quotes, pipes, emoji. This includes marks a tokenizer could encode (danda in Hindi, commas in English). |
| | apostrophe between two letters: kept as `'` in `as brx doi or pa en`; **deleted** in every other language, so the word stays one word (Bengali `ক'রে` becomes `করে`, not `ক রে`). Every single-quote-like mark counts as an apostrophe there: `’ ‘ ‛ ‚ ′ ‵ ❛ ❜ ׳ ՚ ՛ ՜ ‹ ›` and the grave accent (Bengali `ক‘রে` also becomes `করে`). An opening one inside a word that a closing mark follows later (`কহা‘হাঁ’`) may be a quotation typed without its space: that row is quarantined (`ambiguous_apostrophe`) instead of guessed. Apostrophe at the end of a word: kept in those six languages unless it closes a quotation, a space elsewhere. Only these marks join; every other mark separates. |
| settle | a ZWJ or ZWNJ that no longer stands between two letters (what an emoji sequence or a stripped mark leaves behind) is removed, then NFKC is applied again per word (a deleted apostrophe or joiner can leave two combining marks side by side). After this step a second pass changes nothing: tested on 108,000 seeded hostile strings in all 27 languages and both ZWNJ modes |
| space | white space collapsed and trimmed |

Never edited; the row is quarantined instead:

| Found in the transcript | Reason code | What to do |
|---|---|---|
| the literal placeholder `REDACTED` (any case, as a word) | `redacted_token` | drop the row: the words were removed from the transcript but are still in the audio |
| a digit, any script, any language (also `en`, `bho`, `bhb`) | `native_residual_digit` | write the number in words, as it was spoken. This is your job: "2024" can be a year or a count, and only the audio knows. |
| Latin letters in a non-English row | `latin_in_native_target` | supply the native-script spelling (next section) |
| a symbol that is read aloud: currency, `%` (also the Arabic `٪`), maths, `&`, `@`, `#`, `°`, and signs NFKC would spell out (`™`, `№`, `㎏`) | `symbol_needs_verbalisation` | write it in words, or delete the sign if it was not spoken |
| brackets of any kind: `( ) [ ] { } < >`, every other Unicode opening or closing bracket (`⟨⟩ 【】 「」 ⸨⸩ ﴾﴿` ...), and `*` | `annotation_markup` | remove the tag, or the brackets if the words were spoken. The row is never unwrapped for you: `(laughs) okay` would become the spoken words `laughs okay`. |
| a quotation that contains more than one word-final apostrophe (`'the dogs' bones'`) in an apostrophe language, or an opening single quote inside a word with a closing one after it, in any language | `ambiguous_apostrophe` | remove the quotation marks, or write the apostrophe as `'` |
| ZWNJ (any language), or ZWJ outside `bn hi kn ml mr or te` | `text_join_control_unrepresentable` | the tokenizer turns ZWNJ into a space, which would split the word; supply a corrected spelling, or opt into `text.zwnj: delete` (below) |
| any character the language's tokenizer cannot encode | `tokenizer_unk` (detail lists the code points) | fix the spelling or the language label. `<unk>` is a real output class; training on it teaches the model to print `⁇`. |
| text the tokenizer would change | `tokenizer_roundtrip_failed` | report it: the normaliser should have produced a fixed point |
| more tokens (plus adjacent repeats) than 80 ms frames | `ctc_infeasible` | the text is longer than the audio, or the clip is cut; the CTC head cannot align it. `text.ctc_infeasible: warn` keeps the row (below) |
| more than `text.max_tokens` tokens (1000) | `token_length_exceeded` | split the clip |
| only punctuation | `empty_target` | drop the row |
| a second normaliser pass would still change the target (a normaliser defect; none is known) | `normalizer_not_idempotent` | report the text. The run goes on; only that row is held back |

Quarantined rows are written to `final/quarantine.parquet` with the original text, the reason codes and a detail
string, and are listed in the HTML report. They are never packed.

Notes per language: Sindhi is Devanagari (the realtime Sindhi vocabulary has no Perso-Arabic letters; such rows fail
with `tokenizer_unk` and script-purity codes). Kashmiri and Urdu are Perso-Arabic, Manipuri is Meetei Mayek, Santali is
Ol Chiki. A transcript is encoded only with the tokenizer of its own `language`.

## The apostrophe: where the model writes it

Share of the released model's hypotheses that contain `'` (our stored RNNT output at 3840 ms lookahead, 405,903
utterances, 25 languages; `bgc` and `bhb` were not in that set). Null expectation if the apostrophe were noise: about
the same small rate in every language.

| Language | Hypotheses | With `'` | Share |
|---|---|---|---|
| as | 18,266 | 5,338 | 29.2 % |
| brx | 2,277 | 495 | 21.7 % |
| pa | 24,191 | 4,192 | 17.3 % |
| doi | 356 | 54 | 15.2 % |
| or | 19,043 | 2,493 | 13.1 % |
| en | 12,215 | 938 | 7.7 % |
| the other 19 languages | 329,555 | 0 | 0 % |

So the apostrophe is kept in those six languages and removed everywhere else, including Hindi and Bhojpuri, whose
tokenizers could encode it.

## Two opt-in switches

```yaml
text:
  zwnj: delete            # default: quarantine
  ctc_infeasible: warn    # default: quarantine
```

Both are off by default, and both are written into the attestation (`text_policy`) with the number of rows they
touched. Rates below are from a sample of the released model's own training text (up to 20,000 rows per source).

**`zwnj: delete`.** Removes U+200C and joins its neighbours (traced as `zwnj_deleted`). The default quarantines the
row, because deleting a ZWNJ can change how a conjunct is drawn. Rows affected in the training sample: Kannada 2.1 %
(475 of 22,623), Telugu 0.8 % (275 of 33,050), Odia 0.4 %, below 0.1 % elsewhere. Note that the released model saw such
rows with the ZWNJ turned into a space by its tokenizer, which is a third spelling; deleting is the closest of the two
options offered here to ordinary orthography without the joiner, and we have not measured its effect on accuracy.

**`ctc_infeasible: warn`.** A row with more tokens (plus adjacent repeats) than 80 ms encoder frames has an infinite
CTC loss; training frameworks usually zero it, so the row trains the RNNT head only. The default quarantines it. With
`warn` the row is packed and carries `ctc_infeasible_warn`. Rows affected in the training sample:

| ml | te | kn | ks | mr | en | ta | or | bn | all other languages |
|---|---|---|---|---|---|---|---|---|---|
| 6.0 % | 3.4 % | 1.8 % | 2.1 % | 1.9 % | 1.9 % | 1.6 % | 1.2 % | 1.0 % | below 1 % |

## A known property of the released model: `REDACTED`

In the sample of the released model's training text, the literal word `REDACTED` stands in 8.2 % of Haryanvi (`bgc`,
658 of 8,000) and 4.6 % of Chhattisgarhi (`hne`, 281 of 6,109) rows, and the vocabularies of exactly those two
languages hold the Latin letters `a c d e r t`. The released model may therefore print that word for these two
languages. Fine-tuning data must not reinforce it: any row containing the placeholder is quarantined
(`redacted_token`), in every language, and there is no switch for this.

## Latin words: supply a transliteration

The model writes English-origin words in the native script ("ऑफिस", not "office"). Real transcripts often keep them in
Latin, so the default (quarantine) can remove a large part of a corpus, and the part that is left is not representative.
Words are never deleted. Nothing is transliterated for you and no transliteration model is bundled in this version.
You can supply the native-script text in two ways:

1. **A manifest column** with the whole transcript, Latin words already written in the language's script:

   ```json
   {"id": "u1", "audio_filepath": "a/u1.wav", "text": "कल office में meeting है", "text_native": "कल ऑफिस में मीटिंग है"}
   ```

   Default column names are `text_native` and `text_transliterated`; any other name: `columns: {transliterated: <name>}`
   on the source. The column is used only for rows whose `text` has Latin letters.

2. **Your own program**, `text.transliteration.command` (an argv list). It receives one JSON line per row that needs
   it, `{"id": ..., "lang": ..., "text": ...}` (the normalised text), and must answer exactly one JSON line
   `{"id": <the same id>, "text": ...}` per request, in order, flushing after each, and print nothing else on stdout
   (logs go to stderr). It can be a lexicon, a service call or a model. With a command you must also set
   `text.transliteration.version`, your own label for the transliterator (for example `mytranslit 1.3, lexicon
   2026-11`). Change it whenever anything about the transliterator changes. Replies are never matched to rows by position: a missing or different `id`, a line that is not JSON
   or not UTF-8, an extra line, an exit, or no reply within `text.transliteration.timeout_sec` (default 60) stops the
   stage with an error and nothing is packed. A request the program does not read within that time (it stopped
   reading its input) stops the stage the same way. The program is started again for every chunk of rows, so the
   first reply of each chunk includes the program's start-up (loading a model, say) and must also arrive within
   `timeout_sec`: raise it if your start-up is slow. The program must exit when its input ends (end of file): when a
   worker stops on an error elsewhere, closing the input is how its program is told to stop.

   ```yaml
   text:
     transliteration:
       command: [python, tools/my_transliterator.py, tables/hi_lexicon.tsv]
       version: "my_transliterator 1.3, hi lexicon 2026-11"
   ```

   **What is and is not detected when your transliterator changes.** The text stage is re-run (its cached output is
   not reused) when `version`, the argv, or the bytes of a file named in the argv change. It is NOT re-run when only
   something else changes: a module the program imports, a program found on `PATH` (`python -m pkg`, a bare executable
   name), or a model or table loaded from a default location or through an environment variable. Bump `version` for
   those. The attestation records `transliteration_version` and `transliteration_provenance_sha256` (a digest of the
   argv and of the files named in it). Both are provenance: recorded, not verified. The fine-tuning gate cannot check
   them against anything, and a consumer only learns what you declared.

Either way the supplied text goes through the same normaliser and the same gates, and is accepted only if no Latin
letter is left, every word that had no Latin is still there in order, and words appear only where a Latin word stood
(one or two per Latin word; one per letter for an all-capital acronym, so `IIT` may become `आई आई टी`). The bound cannot
tell a real transliteration from an invented extra word (`hello` to `हैलो दोस्त` passes), and several Latin words may
not be merged into fewer words (`face book` to `फेसबुक` is rejected). Otherwise the row is quarantined with
`transliteration_rejected` and the original text. Accepted rows carry `scheme: user_transliteration` in the canonical
row, the substitution is in the edit trace, and the attestation records `transliterated_rows`. These targets are
yours, not ground truth: review a sample before you trust an evaluation split that contains them.

## The survival gate

If more than 20 % of the rows of a language, or of all rows pooled, end in quarantine, the build fails: the
attestation is `FAIL`, `itdb run` exits 1 and prints the share, the top reason codes and a pointer to this page. A
language (or a whole corpus) with fewer than 20 rows cannot fail the build this way, but if it is over the limit the
attestation is `UNVERIFIED`, never `PASS`, and the same message is printed.

```yaml
text:
  survival: {max_quarantine_fraction: 0.20, min_rows: 20}
```

If the model repository cannot be reached (it may not be public yet, or you are offline), the error tells you how to
point the recipe at tokenizer files you already have: `models.tokenizer.path`, or `INDIC_TRANSCRIBE_TOKENIZER_DIR`.

The attestation also records `normalizer_revision`, the revision of the normaliser rules the targets were made with
(and, with a transliteration command, your `transliteration_version` and the provenance digest; see above). The revision is a readable
version plus a fingerprint that the builder computes from the normaliser's source and rule tables (apostrophe
languages, markup and spoken-symbol tables included); the builder refuses a realtime recipe when that fingerprint
differs from the one the contracts package pins, so changed rules cannot produce data under the old revision. An
attestation made under another revision is refused: rebuild the dataset. Not covered by the fingerprint: the Unicode
database of the Python that runs the builder (NFKC and character classes come from it).

Both values, the per-language counts and the top reason codes are written into `gate_attestation.json` (`survival`),
so a raised threshold is visible to whoever consumes the dataset. The attestation also carries the per-language
`<unk>` rate measured after normalisation over all rows that reached the text stage (`unk_rates`); packed rows always
have zero `<unk>`.

`text.max_tokens` cannot be set above 1000 for this family: the training dataset drops longer rows without a message.

## What is packed

`formats: [flat, nemo_tar]` (SHAR is not emitted for this family). Rows of `itdb.nemo-rnnt-prompt/v1.0`:

```json
{"audio_filepath": "audio/ef/seg-….flac", "duration": 3.78, "text": "यह किताब मेरे दोस्त ने मुझे दी थी",
 "lang": "hi", "source_lang": "hi", "target_lang": "hi", "taskname": "asr",
 "id": "…", "segment_id": "…", "shard_id": 0, "provenance_ref": "…", "schema_version": "itdb.nemo-rnnt-prompt/v1.0"}
```

`target_lang` is the field the model's training configuration reads (`lang_field: target_lang`): it selects the
language's tokenizer and its prompt index. `input_cfg.nemo_tar.yaml` has paths relative to the back-half directory;
`input_cfg.nemo_tar.abs.yaml` beside it has the same entries with absolute paths, usable from any working directory
(`itdb input-cfg <backhalf dir>` writes it again after the directory is moved). There are no `itn`, `romanized` or `pnc` fields. The attestation binds the
pack to the hash of the 27 tokenizer files and to the hash of the language order, prompt indices and vocabulary layout.

## Verified and not verified

Verified by tests in this repository, with real SentencePiece encodes against the released tokenizer files: the
per-language tables (apostrophe, ZWJ, digit and Latin coverage), that a punctuated sample of each of the 27 languages
normalises to a zero-`<unk>` target that round-trips exactly, every reason code above, the transliteration paths, the
survival gate, and that packed rows validate and pass the gate again.

Verified on internal data: on a sample of the released model's own training text (up to 20,000 rows per source, 27
languages, 550,000 rows) 91.6 % to 100 % of rows per language pass the contract unchanged or after punctuation
removal; no row produced `<unk>`.

Verified once by hand: a 60-clip synthetic pack (11 language families) was read back with NeMo 3.1.0's own tarred
loader (`pack/nemo_check.py`): 60 of 60 examples, text, language and PCM identical. In your own runs the attestation
stays `UNVERIFIED` until a NeMo interpreter is supplied (`nemo_python`), as for the other families.

Tests that need the released tokenizer files skip when the files are absent (they are not committed here: they
belong to the model release). Set `INDIC_TRANSCRIBE_REQUIRE_TOKENIZERS=1` to turn every such skip into a failure. The
`tokenizer-tests` CI job fetches the files (`scripts/fetch_tokenizers.py`) and runs all suites that way, but only in a
repository that has the `HF_TOKEN` secret; elsewhere it is skipped.

Not verified here: how the released model spells abbreviations with dots (`a.m.` becomes `a m` here); the long-form review workflow with the realtime
tokenizers, and any effect of this contract on fine-tuned accuracy.
