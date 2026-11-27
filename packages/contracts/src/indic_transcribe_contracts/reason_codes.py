"""Reason-code registry. Severity: hard_fail (training must not start), quarantine,
review (human), warn (kept, counted against a budget)."""
from __future__ import annotations

SEVERITIES = ("hard_fail", "quarantine", "review", "warn")

_RC: dict[str, tuple[str, str]] = {
    # schema / identity
    "schema_invalid": ("hard_fail", "Row does not validate against its JSON Schema."),
    "contract_version_mismatch": ("hard_fail", "Row contract_version is not readable by this reader."),
    "duplicate_id": ("hard_fail", "segment_id or example_id occurs more than once."),
    "invalid_mode": ("hard_fail", "output_mode is not one of native, itn, romanized."),
    "mode_tuple_invalid": ("hard_fail", "itn/romanized flags are not a registered tuple (true,true is forbidden)."),
    "mode_unsupported_for_model": ("hard_fail", "Mode is not supported by the target model (core is native-only)."),
    "language_unsupported_for_model": ("hard_fail", "Language is not in the target model's inventory."),
    "lang_mismatch": ("hard_fail", "source_lang, target_lang and lang disagree for an ASR row."),
    # audio structural
    "audio_missing": ("hard_fail", "Audio object is missing."),
    "audio_decode_failure": ("hard_fail", "Audio could not be decoded."),
    "audio_nonfinite": ("hard_fail", "Audio contains NaN or Inf."),
    "audio_zero": ("hard_fail", "Audio is all zeros."),
    "audio_wrong_sample_rate": ("hard_fail", "Canonical audio is not 16 kHz."),
    "audio_not_mono": ("hard_fail", "Canonical audio is not mono."),
    "duration_mismatch": ("hard_fail", "duration differs from num_samples/sample_rate."),
    "duration_below_structural_min": ("hard_fail", "Shorter than the structural minimum (0.30 s)."),
    "duration_above_absolute_max": ("hard_fail", "Longer than the absolute maximum (40 s)."),
    "duration_above_hard_max": ("quarantine", "Longer than the default hard maximum (30 s)."),
    "duration_below_soft_min": ("warn", "Shorter than the soft minimum (2 s)."),
    "duration_outside_ideal": ("warn", "Outside the preferred 8-22 s range."),
    "hard_clipping_quarantine": ("quarantine", "Hard-clipped sample fraction at or above 0.5%."),
    "hard_clipping_warn": ("warn", "Hard-clipped sample fraction at or above 0.01%."),
    "clipping_run_fail": ("quarantine", "Sustained clipping run or affected-frame fraction exceeded."),
    # text structural
    "empty_target": ("hard_fail", "Target text is empty after normalisation."),
    "banned_token": ("hard_fail", "Target contains a banned token (e.g. REDACTED, special-token markup)."),
    "unexpected_control_chars": ("hard_fail", "Target contains control or non-character code points."),
    "not_nfc": ("hard_fail", "Canonical text is not NFC-normalised."),
    "native_residual_digit": ("hard_fail", "Native-mode target contains a Unicode decimal digit."),
    "native_source_digit_review": ("review", "Source text had digits that could not be verbalised unambiguously."),
    "script_mismatch_hard": ("hard_fail", "Row script/mode inconsistent with the language profile."),
    "script_purity_warn": ("warn", "Expected-script fraction below 0.99."),
    "script_purity_quarantine": ("quarantine", "Expected-script fraction below 0.95."),
    "unexpected_script_run": ("quarantine", "Run of 3 or more graphemes in an unexpected script."),
    # tokenizer
    "tokenizer_unk": ("hard_fail", "Encoding produced an <unk> token."),
    "tokenizer_roundtrip_failed": ("hard_fail", "encode->decode did not reproduce the text."),
    "tokenizer_mismatch": ("hard_fail", "Tokenizer fingerprint differs from the locked release."),
    "tokenizer_vocab_size_mismatch": ("hard_fail", "Vocabulary size is not 7152."),
    "tokenizer_lang_token_missing": ("hard_fail", "Language token missing from the model's spl tokenizer."),
    "token_length_exceeded": ("hard_fail", "Target exceeds the maximum token length."),
    # learned / statistical (never reject on their own: D-4, D-7, D-14)
    "teacher_cer_warn": ("warn", "Teacher CER at or above 0.35."),
    "teacher_wer_warn": ("warn", "Teacher WER at or above 0.50."),
    "teacher_cer_review": ("review", "Teacher CER at or above 0.60."),
    "teacher_wer_review": ("review", "Teacher WER at or above 0.80."),
    "rate_warn": ("warn", "Speaking/graphemic rate outside the warning band."),
    "rate_review": ("review", "Speaking/graphemic rate outside the review band."),
    "lid_mismatch_review": ("review", "Learned LID disagrees with the declared language."),
    "learned_metric_review": ("review", "A learned metric flagged this row (annotation only)."),
    "alignment_low_confidence": ("review", "Long-form alignment confidence below the provisional band."),
    "alignment_low_coverage": ("review", "Long-form alignment coverage below the provisional band."),
    "alignment_unregistered_aligner": ("hard_fail", "Aligner not in the external registry."),
    # dedup / leakage / packaging
    "exact_cross_split_duplicate": ("hard_fail", "Identical PCM appears in more than one split."),
    "near_duplicate_review": ("review", "Near-duplicate audio candidate; needs review."),
    "speaker_split_leakage": ("hard_fail", "Speaker appears in more than one split."),
    "recording_split_leakage": ("hard_fail", "Recording appears in more than one split."),
    "parent_split_leakage": ("hard_fail", "Parent/document group appears in more than one split."),
    "pseudo_label_in_eval_split": ("hard_fail", "Pseudo-labelled row outside the train split."),
    "shard_count_mismatch": ("hard_fail", "Tar/SHAR/manifest member counts disagree."),
    "shard_over_cap": ("hard_fail", "Shard exceeds 1 GiB or 5,000 examples."),
    "shar_manifest_conflict": ("hard_fail", "shar_path conflicts with manifest precedence."),
    "attestation_stale": ("hard_fail", "Attestation hashes differ from the dataset on disk."),
    "attestation_missing": ("hard_fail", "No gate attestation present."),
    "attestation_not_pass": ("hard_fail", "Attestation status is not PASS."),
    # licensing / provenance
    "license_unregistered": ("hard_fail", "licence_id is not in the licence registry."),
    "provenance_missing": ("quarantine", "Provenance or licence fields missing (public-export profile)."),
    "target_untrusted_derivation": ("hard_fail", "Target derivation is not human/imported_verified (D-11)."),
    "unregistered_target": ("hard_fail", "_target_ is not in the static processor registry (D-24)."),
    # added in 1.0.2 (additive): deterministic audio-signal checks
    "audio_peak_warn": ("warn", "Sample peak outside the advisory band (too hot or too quiet)."),
    "audio_level_warn": ("warn", "Active RMS or loudness outside the preferred band."),
    "audio_level_review": ("review", "Active RMS or loudness far outside the band; needs a listen."),
    "dc_offset_warn": ("warn", "DC offset above 0.01 (or DC/RMS above -25 dB)."),
    "dc_offset_quarantine": ("quarantine", "DC offset above 0.03."),
    "snr_low_warn": ("warn", "Estimated SNR below 8 dB (advisory; never a sole reject)."),
    "speech_ratio_low_warn": ("warn", "Voiced fraction below 0.5."),
    "speech_ratio_low_quarantine": ("quarantine", "Voiced fraction below 0.15 or less than 0.3 s of speech."),
    "boundary_silence_warn": ("warn", "Leading/trailing silence above 0.8 s or 20% of the clip."),
    "boundary_silence_quarantine": ("quarantine", "Leading/trailing silence above 2 s or 40% of the clip."),
    "bandwidth_narrow_warn": ("warn", "Effective bandwidth below 5.5 kHz."),
    "upsampled_telephony_warn": ("warn", "Spectrum looks like upsampled narrow-band telephony."),
    "source_rate_warn": ("warn", "Source sample rate below 16 kHz."),
    "bit_depth_warn": ("warn", "Effective source bit depth of 8 bits or less."),
    "channel_policy_review": ("review", "Channels could not be averaged safely (polarity/phase); needs review."),
    # added in 1.0.2: text normalisation edits
    "text_join_control_removed": ("warn", "ZWJ/ZWNJ removed because the tokenizer cannot represent it."),
    "rupee_sign_review": ("review", "Rupee sign removed (unencodable); the spoken form needs review."),
    "text_join_control_unrepresentable": ("quarantine", "Target contains ZWJ/ZWNJ the tokenizer cannot represent; needs an approved corrected target."),
    # added in 1.0.2: flex sibling-target consistency (itn / romanized vs native)
    "flex_itn_native_length_warn": ("warn", "ITN/native word-count ratio outside the warn band."),
    "flex_itn_native_length_review": ("review", "ITN/native word-count ratio outside the review band."),
    "flex_romanized_native_length_warn": ("warn", "Romanized/native word or letter ratio outside the warn band."),
    "flex_romanized_native_length_review": ("review", "Romanized/native word or letter ratio outside the review band."),
    "flex_itn_native_content_warn": ("warn", "Native-script ITN tokens missing from the native target (warn band)."),
    "flex_itn_native_content_review": ("review", "Native-script ITN tokens missing from the native target (review band)."),
    "flex_itn_romanized_content_warn": ("warn", "Latin ITN tokens missing from the romanized target (warn band)."),
    "flex_itn_romanized_content_review": ("review", "Latin ITN tokens missing from the romanized target (review band)."),
    "flex_number_mismatch_review": ("review", "Numbers disagree between sibling targets (ITN vs native or romanized)."),
    # added in 1.0.4 (additive): realtime text contract (letters-only targets, one 256-piece vocabulary per language)
    "latin_in_native_target": ("quarantine", "Latin letters in a non-English realtime target (script-pure contract); transliterate or drop the row."),
    "symbol_needs_verbalisation": ("quarantine", "Target has a symbol that is read aloud (currency, percent, maths, &, @, #); write it as words."),
    "annotation_markup": ("quarantine", "Target has annotation markup ([..], <..>, {..}, (..), *, or any other bracket such as ⟨..⟩ 【..】 ⸨..⸩); remove the tag from the transcript."),
    "punctuation_in_realtime_target": ("hard_fail", "Realtime target contains punctuation (the released model emits none; the normaliser removes it)."),
    "transliteration_rejected": ("quarantine", "Supplied transliteration is unusable (still has Latin, or changed the non-Latin words)."),
    "ctc_infeasible": ("quarantine", "More tokens (plus adjacent repeats) than 80 ms encoder frames: text is longer than its audio."),
    "ambiguous_apostrophe": ("quarantine", "A quotation contains more than one word-final apostrophe candidate: which one closes the quote cannot be decided."),
    "ctc_infeasible_warn": ("warn", "As ctc_infeasible, downgraded by the recipe (text.ctc_infeasible: warn): the CTC loss of this row is infinite."),
    "redacted_token": ("quarantine", "Target contains the literal REDACTED placeholder: the words were removed from the transcript, the audio still has them."),
    "normalizer_not_idempotent": ("quarantine", "Normalising the normalised realtime target changed it again (a normaliser defect): the row is held back, never packed; report the text."),
    "survival_below_threshold": ("hard_fail", "Too large a share of a language's rows was quarantined: the surviving set is not representative."),
}

REASON_CODES: dict[str, dict[str, str]] = {k: {"severity": s, "description": d} for k, (s, d) in _RC.items()}
REASON_CODE_ENUM: tuple[str, ...] = tuple(sorted(REASON_CODES))


def severity(code: str) -> str:
    try:
        return REASON_CODES[code]["severity"]
    except KeyError:
        raise ValueError(f"unknown reason code {code!r}") from None


def worst_severity(codes) -> str | None:
    order = {s: i for i, s in enumerate(SEVERITIES)}
    worst = None
    for c in codes:
        s = severity(c)
        if worst is None or order[s] < order[worst]:
            worst = s
    return worst
