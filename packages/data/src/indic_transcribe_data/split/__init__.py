"""Group-aware append-stable splits and cross-split leakage checks."""
from .assign import SplitConfig, SplitRegistry, SplitResult, assign_splits, hash_split
from .eval_size import eval_adequacy
from .leakage import LeakageReport, check_leakage

__all__ = ["SplitConfig", "SplitRegistry", "SplitResult", "assign_splits", "hash_split", "eval_adequacy",
           "LeakageReport", "check_leakage"]
