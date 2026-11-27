"""NeMo runtime policy and capability probes (D-2).

The five behaviours of the lab's NeMo fork are exposed as capability flags. A flag is only
"on" after its patch has been applied AND its probe passed; probes check behaviour or patch
markers, never only a version string.
"""
from __future__ import annotations

import importlib.metadata as md
import logging
from dataclasses import dataclass, field

from ..errors import CapabilityError, UntestedRuntimeError

log = logging.getLogger(__name__)

CANONICAL_NEMO = "3.1.0"
COMPATIBLE_NEMO = ("3.0.0",)
FLAGS = (
    "aggregate_tokenizer",
    "romanized_prompt_slot",
    "lang_fallback",
    "max_token_len_filter",
    "casefold_validation_wer",
)


@dataclass
class ProbeResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class RuntimeReport:
    nemo_version: str | None
    status: str  # canonical | compatible | untested-allowed
    probes: dict[str, ProbeResult] = field(default_factory=dict)

    def flags(self) -> dict[str, bool]:
        return {k: v.ok for k, v in self.probes.items()}


def installed_nemo_version() -> str | None:
    for dist in ("nemo_toolkit", "nemo-toolkit"):
        try:
            return md.version(dist)
        except md.PackageNotFoundError:
            continue
    return None


def check_runtime_version(version: str | None, canonical: str = CANONICAL_NEMO,
                          compatible=COMPATIBLE_NEMO, allow_untested: bool = False) -> str:
    """Return 'canonical' | 'compatible' | 'untested-allowed'; raise otherwise."""
    if version is None:
        raise UntestedRuntimeError(
            "NeMo is not installed. Install the tested runtime: pip install 'nemo_toolkit[asr]==%s' "
            "(or run scripts/setup.sh); the CPU-only commands (itdb, itf resolve/validate/data-gate/scan) work without it."
            % compatible[0])
    base = version.split("+")[0]
    if base == canonical:
        return "canonical"
    if base in tuple(compatible):
        return "compatible"
    msg = (f"NeMo {version} is not a tested runtime (canonical {canonical}, compatible "
           f"{list(compatible)}). 2.8.0rc0 and the historical fork are unsupported. "
           f"Wrong NeMo version: fix with `pip install 'nemo_toolkit[asr]=={compatible[0]}'`, or pass --allow-untested / set "
           "runtime.allow_untested=true to proceed at your own risk.")
    if allow_untested:
        log.warning(msg)
        return "untested-allowed"
    raise UntestedRuntimeError(msg)


def require(report: RuntimeReport, required=FLAGS) -> None:
    bad = [f"{k}: {report.probes[k].detail}" if k in report.probes else f"{k}: not probed"
           for k in required if k not in report.probes or not report.probes[k].ok]
    if bad:
        raise CapabilityError("required NeMo capabilities missing -> " + "; ".join(bad) +
                              ". Unsupported NeMo layout? Set runtime.allow_untested only after reviewing.")


# ---------------------------------------------------------------- probes (need NeMo)
def _probe_aggregate_tokenizer() -> ProbeResult:
    import sys
    from .patches import CMT_MODULE
    mod = sys.modules.get(CMT_MODULE)
    if mod is None or not hasattr(mod, "CanaryMultilingualTokenizer"):
        return ProbeResult("aggregate_tokenizer", False, f"{CMT_MODULE} not registered")
    from nemo.collections.common.tokenizers.canary_tokenizer import CanaryTokenizer
    ok = issubclass(mod.CanaryMultilingualTokenizer, CanaryTokenizer)
    return ProbeResult("aggregate_tokenizer", ok, "" if ok else "class does not subclass CanaryTokenizer")


def _probe_romanized() -> ProbeResult:
    from nemo.collections.common.prompts.canary2 import Canary2PromptFormatter as F
    tmpl = F.get_template("user")
    slots = F.get_slots("user")
    ok = "romanized" in slots and "|itn||romanized||timestamp|" in tmpl
    return ProbeResult("romanized_prompt_slot", ok, "" if ok else f"template={tmpl!r}")


def _marker(modpath: str, attr: str, flag: str) -> ProbeResult:
    import importlib
    obj = getattr(importlib.import_module(modpath), attr, None)
    ok = bool(getattr(obj, "__itf_patched__", False))
    return ProbeResult(flag, ok, "" if ok else f"{modpath}.{attr} not patched")


def _probe_casefold() -> ProbeResult:
    from nemo.collections.asr.metrics import wer
    ok = wer.edit_distance(["Ab"], ["ab"])["total"] == 0
    return ProbeResult("casefold_validation_wer", ok, "" if ok else "edit_distance is case-sensitive")


def _probe_multisoftmax_overlay() -> ProbeResult:
    from .realtime import probe_overlay
    problems = probe_overlay()
    return ProbeResult("multisoftmax_overlay", not problems, "; ".join(problems))


def run_probes(names=FLAGS) -> dict[str, ProbeResult]:
    """Probe the capabilities in ``names`` (default: the Core/Flex set)."""
    probes = {}
    fns = {
        "multisoftmax_overlay": _probe_multisoftmax_overlay,
        "aggregate_tokenizer": _probe_aggregate_tokenizer,
        "romanized_prompt_slot": _probe_romanized,
        "lang_fallback": lambda: _marker("nemo.collections.common.data.lhotse.dataloader", "tokenize", "lang_fallback"),
        "max_token_len_filter": lambda: _marker(
            "nemo.collections.asr.data.audio_to_text_lhotse_prompted",
            "PromptedAudioToTextLhotseDataset", "max_token_len_filter"),
        "casefold_validation_wer": _probe_casefold,
    }
    for name in names:
        fn = fns.get(name)
        if fn is None:
            probes[name] = ProbeResult(name, False, "unknown capability")
            continue
        try:
            probes[name] = fn()
        except Exception as e:  # noqa: BLE001  (probe failure == capability absent)
            probes[name] = ProbeResult(name, False, f"{type(e).__name__}: {e}")
    return probes
