"""Exact and near-duplicate audio detection with connected-component clustering (D-22)."""
from .cluster import DedupConfig, DedupResult, UnionFind, run_dedup
from .fingerprint import (fingerprint_pcm, match_fingerprints, FingerprintIndex, FP_PARAMS)

__all__ = ["DedupConfig", "DedupResult", "UnionFind", "run_dedup", "fingerprint_pcm", "match_fingerprints",
           "FingerprintIndex", "FP_PARAMS"]
