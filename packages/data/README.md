# indic-transcribe-data

The `itdb` data builder (ingest, audio canonicalisation, text normalisation, QA, dedup, splits, packing, HTML report, PASS attestation).
Part of the `indic-transcribe-finetune` repository: see the [root README](../../README.md) and [docs/data](../../docs/data/).

```bash
pip install -c ../../constraints.txt -e ../contracts -e ".[tokenizer,hub,test]"     # contracts first (exact ==1.0.4)
python -m pytest -q
```

**Realtime family.** `models: {tokenizer: realtime}` with the text stage `itdb.processors.RealtimeTextNormalizer`
(recipe: `recipes/short_clips_realtime.yaml`). Targets follow what the released model writes: all punctuation is
removed, rows with digits or Latin words in a non-English language are quarantined with a reason code (or take a
transliteration you supply), and the build fails when a language loses more than 20 % of its rows. See
`docs/data/realtime_text.md`.
