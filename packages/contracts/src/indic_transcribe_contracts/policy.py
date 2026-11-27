"""Frozen v1 policy constants from DECISIONS (D-3, D-5, D-7, D-8, D-9, D-12, D-14, D-24)."""
from __future__ import annotations

SAMPLE_RATE = 16000

DURATION = {
    "target_sec": 16.0, "ideal_range_sec": (8.0, 22.0), "soft_min_sec": 2.0, "hard_max_sec": 30.0,
    "overflow_max_sec": 38.0, "absolute_max_sec": 40.0, "structural_min_sec": 0.30,
    "strict_gold_min_sec": 0.8, "allow_overflow": False,
}
CLIPPING = {
    "hard_clip_amplitude": 0.999, "near_clip_amplitude": 0.98, "warn_fraction": 0.0001,
    "quarantine_fraction": 0.005, "fail_run_samples": 10, "fail_affected_frame_fraction": 0.02,
}
SCRIPT_PURITY = {"warn_fraction": 0.99, "quarantine_fraction": 0.95, "unexpected_run_graphemes": 3}
NATIVE_DIGITS = {"allow_native_digits": False, "residual_digit_action": "reject"}
TEACHER = {"cer_warn": 0.35, "cer_review": 0.60, "wer_warn": 0.50, "wer_review": 0.80, "reject_enabled": False}
SHARDS = {"target_shard_bytes": 1 << 30, "max_examples_per_shard": 5000, "minimum_shards_per_rank": 8}
TOKENIZER = {"expected_vocab_size": 7152, "require_zero_unk": True, "extension_enabled": False}
TARGET_DERIVATIONS_ALLOWED = ("human", "imported_verified")
HYDRA_TARGET_NAMESPACE = "itdb.processors."

# Text that must never appear in a training target.
BANNED_LITERALS = ("REDACTED", "<unk>", "<pad>", "�", "[noise]", "<noise>", "[inaudible]", "[PII]")
