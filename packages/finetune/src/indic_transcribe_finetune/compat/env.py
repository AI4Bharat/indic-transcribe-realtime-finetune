"""Friendly environment checks run before the expensive commands (GPU present, NeMo version)."""
from __future__ import annotations

from typing import Callable

from ..errors import PreflightError
from . import capabilities as cap


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def require_gpu(what: str, probe: Callable[[], bool] = cuda_available) -> None:
    if not probe():
        raise PreflightError(
            f"no CUDA GPU is visible, and {what} needs one. Check `nvidia-smi` and that torch has CUDA "
            "(`python -c 'import torch; print(torch.cuda.is_available())'`; on a cluster, request a GPU node). "
            "Without a GPU you can still run `itdb`, `itf resolve|validate|data-gate|scan` and `itf train --dry-run`.")


def require_nemo(allow_untested: bool = False, version_probe: Callable[[], str | None] = cap.installed_nemo_version) -> str:
    """Raise a clear UntestedRuntimeError when NeMo is missing or not a tested version."""
    return cap.check_runtime_version(version_probe(), allow_untested=allow_untested)


def _default_import(name: str) -> None:
    import importlib
    importlib.import_module(name)


def _default_version(dist: str) -> str | None:
    import importlib.metadata as md
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def environment_problems(importer: Callable[[str], None] = _default_import,
                         version: Callable[[str], str | None] = _default_version) -> list[str]:
    """Problems of a NeMo environment that only show up when training starts. Seen in practice: pip back-tracked
    tensorboard to 2.4 next to protobuf 7 after a package-index page failed to load; the install "succeeded" and
    every run then died with ``TypeError: Descriptors cannot be created directly``.

    Imports the modules training needs (so any such breakage is caught, whatever its cause) and names the known
    tensorboard / protobuf mismatch explicitly."""
    out = []
    tb, pb = version("tensorboard"), version("protobuf")

    def major_minor(v):
        try:
            return tuple(int(x) for x in v.split(".")[:2])
        except (AttributeError, ValueError):
            return None
    if tb and pb and major_minor(tb) and major_minor(pb) and major_minor(pb) >= (4, 0) and major_minor(tb) < (2, 12):
        out.append(f"tensorboard {tb} cannot work with protobuf {pb} (tensorboard older than 2.12 needs protobuf 3.x)")
    for mod in ("torch.utils.tensorboard", "nemo.collections.asr"):
        try:
            importer(mod)
        except Exception as e:  # noqa: BLE001   any import-time failure is the finding
            out.append(f"`import {mod}` fails: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
    return out
