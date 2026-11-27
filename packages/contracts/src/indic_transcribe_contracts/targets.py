"""Static ``_target_`` registry (D-24): SDP-style syntax, no arbitrary imports."""
from __future__ import annotations

import re

from . import policy

_TARGET_RE = re.compile(r"^itdb\.processors\.[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


class TargetError(ValueError):
    pass


class TargetRegistry:
    """Names map to callables registered in-package; resolution never imports by string."""

    def __init__(self):
        self._items: dict[str, object] = {}
        self._frozen = False

    def register(self, name: str, obj: object) -> None:
        if self._frozen:
            raise TargetError("registry is frozen")
        check_target_name(name)
        if name in self._items:
            raise TargetError(f"duplicate target {name!r}")
        self._items[name] = obj

    def freeze(self) -> None:
        self._frozen = True

    def names(self) -> list[str]:
        return sorted(self._items)

    def resolve(self, name: str):
        check_target_name(name)
        try:
            return self._items[name]
        except KeyError:
            raise TargetError(f"unknown _target_ {name!r}: not in the static registry") from None


def check_target_name(name) -> str:
    """Syntax check: must live in the ``itdb.processors.*`` namespace; anything else
    (other namespaces, dotted external imports, non-strings) hard-fails."""
    if not isinstance(name, str) or not name.startswith(policy.HYDRA_TARGET_NAMESPACE) or not _TARGET_RE.match(name):
        raise TargetError(f"_target_ {name!r} is outside the {policy.HYDRA_TARGET_NAMESPACE}* namespace")
    return name
