# Data front half: recipes, stage runner, ingest, audio, text, QA

```bash
itdb validate-recipe recipes/short_clips_realtime.yaml
itdb run recipes/short_clips_realtime.yaml --run-dir work/realtime-example --workers 8 [--from text_normalize] [--to qa_score] [--verify-sources]
itdb make-fixture /tmp/fx --n 12 && itdb run /tmp/fx/recipe.yaml --run-dir /tmp/fx/run   # TTS-free synthetic smoke corpus
```
A reversed or unknown `--from` / `--to` stage prints one `error:` line that lists the stages. A run that ends with hard-fail items prints `[stage] hard-fail items by reason: <code> x<n>, ...`.
Exit codes: 0 ok (PASS), 1 recipe/usage error or FAIL, 2 UNVERIFIED, 3 hard-fail items (`run.hard_fail_policy: abort`, or status `HAS_HARD_FAILS`).
Recipe `models.tokenizer.path` is resolved relative to the recipe file; `itdb validate-recipe` also runs the tokenizer-lock check.
Output layout and columns: `interfaces.md`. Limitations: `known_limitations.md`. Contract change requests: `contracts_requests.md`.

## Long-form aligners
No aligner is bundled. An aligner is registered through an `itdb.aligners` entry point (a zero-argument callable returning an aligner or a list of them) of an installed package,
or by calling `indic_transcribe_data.longform.stage.register_aligner(...)` before the run (see the header of `recipes/longform_review.yaml`); the recipe names it by
`aligner_id`. An unregistered aligner is a hard-fail reject (`alignment_unregistered_aligner`). With the `itdb` command line the entry point is the route that applies.

## Recipe
Strict YAML (`extra=forbid`, no type coercion, duplicate keys and YAML 1.1 booleans rejected). Processors are SDP-style
`{id, _target_, <params>}`; `_target_` resolves only through the static registry `itdb.processors.*`; the back half and the long-form / Flex stages register
additional processors with `config.register_processor`. `processors_to_run: [first, last]` or `--from/--to` select a range;
earlier stages must already be up to date.

## Stages
| id | target | does |
|---|---|---|
| ingest | `Ingest` | jsonl/csv/tsv/Kaldi/HF-folder readers; path confined below `audio_root`; immutable source SHA-256; language/mode/tuple gates; duplicate record ids rejected (all copies) |
| audio_canonicalize | `AudioCanonicalizer` | decode once (libsndfile, ffmpeg fallback), truncation/NaN/Inf/zero/zero-length detection, explicit channel policy, one libsoxr VHQ resample, TPDF dither only on float->s16, FLAC, PCM hashes, duration bounds |
| text_normalize | `ScriptAwareNormalizer` | NFC-only + per-(language, script) profile, sequential edit trace, raw kept, banned/digit/control/script gates, TokenizerGate (zero `<unk>`, round trip, prompt tuple) |
| qa_score | `QualityGate` | T0/T1 checks below on the canonical FLAC, advisory health score |
| finalize | `Finalize` | validates every row and sidecar against the contracts, writes `final/` |

Determinism: every stage sorts by `item_id`; ids and seeds derive from content (`util.item_seed`), never order or workers; stage key =
sha256(stage, version, params, config sections, seed, input digest, code revision, asset digests, dependency versions incl. libsndfile/libsoxr);
chunk checkpoints under `.work/` make kill/resume exact (tests kill at 10/50/90% of each stage and compare file hashes).

## QA checks and thresholds (defaults; all in `QACfg`)
Decision-bearing: **duration** structural <0.30 s / >40 s reject, >30 s quarantine, <2 s warn (8-22 s warn only when `warn_outside_ideal_duration`);
**hard clipping** |x|>=0.999: warn >=0.01%, quarantine >=0.5%; **clipping runs** flat |x|>=0.98 run >=10 samples or >=2% affected 20 ms frames -> quarantine;
**script purity** warn <0.99, quarantine <0.95 or unexpected run >=3 graphemes (unless `code_switch_allowlist`); **rate** chars/s, words/s, tokens/s
warn/review bands (never reject); native digits, banned tokens, controls, empty, NFC, tokenizer `<unk>`/round-trip/mismatch reject.
Recorded as advisory (no registered code yet): sample peak (warn >-0.1 / <-25, bad <-40 dBFS), active RMS ([-35,-12] / [-45,-6]), LUFS ([-32,-14] / [-40,-9],
low confidence <3 s), DC offset (warn >0.01 or DC/RMS >-25 dB, bad >0.03), WADA-style SNR (warn <8 dB), VAD speech ratio (warn <0.5, bad <0.15 or <0.3 s),
leading/trailing silence (warn >0.8 s or 20%, bad >2 s or 40%), effective bandwidth (warn <5.5 kHz; upsampled-telephony tag when high/low <-35 dB and cliff >20 dB),
source rate <16 kHz, effective bit depth <=8, channel ambiguity, source channels/polarity. Soft clipping and T2 checks (LID, CTC) are recorded as `skip` with reason.
Warning budgets per `lang|mode|source` stratum are in `FINAL.json`. Profile `qa.budgets.profile: default` (audio quality 0.70, clipping 0.35, low SNR 0.25, low speech 0.10,
boundary silence 0.15, text rate 0.10, script purity 0.06; gate `hard_clipping_warn` 0.05) was verified on 290 real, clean benchmark clips, where real audio is
telephony/clipping heavy and the old tight values failed clean data. Profile `strict` restores the original tight budgets (0.15 / 0.01 / 0.15 / 0.02 / 0.02 / 0.02 / 0.02;
gate `hard_clipping_warn` 0.01); `qa.warning_budgets` overrides single keys of either profile; the health score is advisory and never gates.

## Decision enablement (`qa.decisions`)
Signal measurements whose thresholds are uncalibrated (peak, levels, DC, SNR, VAD speech ratio, boundary silence, bandwidth, source rate,
bit depth, channel policy) are ADVISORY by default: recorded in the sidecar and `advisory_flags`, counted in warning budgets, never a reason
code or decision. A recipe opts a flag in explicitly and versioned: `qa: {decisions: {version: "1", enabled: [snr_low, ...]}}`
(names = `qa/checks.py::PROPOSED_CODES`). VAD-derived flags (`speech_ratio_*`, `boundary_silence_*`, `rms_active_*`) need a per-language/domain
audit first. A reason code appearing in a newer contracts package never promotes a flag.
