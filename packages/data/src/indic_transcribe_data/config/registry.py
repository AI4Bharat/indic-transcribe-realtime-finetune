"""Static `_target_` registry (D-24). Names resolve ONLY through this table; nothing is imported by string.

Built-ins are registered when `indic_transcribe_data.processors` is imported. Sibling packages (WP3/WP4) register
their processors from their own import time with `register_processor`; every name must live in `itdb.processors.*`
(syntax enforced by `indic_transcribe_contracts.targets`). Unknown names and dotted external imports hard-fail with
reason `unregistered_target`.
"""
from __future__ import annotations

from indic_transcribe_contracts.targets import TargetError, TargetRegistry, check_target_name

PROCESSORS = TargetRegistry()
_BUILTINS_LOADED = False


def register_processor(name: str, cls) -> None:
    PROCESSORS.register(name, cls)


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        from .. import processors  # noqa: F401  (side effect: registers built-ins)


def resolve_processor(name: str):
    check_target_name(name)
    _load_builtins()
    return PROCESSORS.resolve(name)


__all__ = ["PROCESSORS", "register_processor", "resolve_processor", "TargetError"]
