"""NeMo plugin. Importing this module has NO side effects; call :func:`apply` once, explicitly, after the
command/config policy (``allow_untested``) is known.

Policy (D-2): NeMo 3.1.0 canonical, 3.0.0 compatible, anything else raises unless ``allow_untested``.

    from indic_transcribe_finetune.compat import plugin
    report = plugin.apply(allow_untested=False)   # idempotent
"""
from __future__ import annotations


from . import capabilities as cap
from .patches import APPLIERS

_REPORT: cap.RuntimeReport | None = None


def apply(allow_untested: bool = False, flags=cap.FLAGS, canonical=cap.CANONICAL_NEMO,
          compatible=cap.COMPATIBLE_NEMO) -> cap.RuntimeReport:
    global _REPORT
    version = cap.installed_nemo_version()
    status = cap.check_runtime_version(version, canonical, compatible, allow_untested)
    errors = {}
    for name in flags:
        try:
            APPLIERS[name]()
        except Exception as e:  # noqa: BLE001
            errors[name] = f"{type(e).__name__}: {e}"
    if "multisoftmax_overlay" not in flags:      # the realtime applier patches its own model class
        try:
            from ..models import itf_adapters
            itf_adapters.apply_init_patch()
        except Exception as e:  # noqa: BLE001
            errors['itf_adapters'] = f"{type(e).__name__}: {e}"
    probes = cap.run_probes(flags)
    for name, err in errors.items():
        probes[name] = cap.ProbeResult(name, False, f"patch failed: {err}")
    report = cap.RuntimeReport(version, status, probes)
    cap.require(report, flags)  # fails loudly (also when allow_untested: a missing capability is fatal)
    _REPORT = report
    return report


def report() -> cap.RuntimeReport | None:
    return _REPORT

