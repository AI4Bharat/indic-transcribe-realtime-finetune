"""Collision-proof, traversal-proof naming for packed members and shard families."""
from __future__ import annotations

import hashlib
import re

_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,255}$")


class NameError_(ValueError):
    pass


def check_id(x: str, what: str = "id") -> str:
    if not isinstance(x, str) or not _ID_OK.match(x) or ".." in x:
        raise NameError_(f"unsafe {what}: {x!r}")
    return x


def bucket2(segment_id: str) -> str:
    """Two hex chars (balanced fan-out); ids themselves are not uniformly distributed."""
    return hashlib.sha256(segment_id.encode()).hexdigest()[:2]


def member_name(segment_id: str, ext: str = "flac") -> str:
    """``audio/<h2>/<segment_id>.flac`` - named by id, never by an original path or basename."""
    check_id(segment_id, "segment_id")
    return f"audio/{bucket2(segment_id)}/{segment_id}.{ext}"


def slug(x: str) -> str:
    """Directory-safe, collision-proof name: readable prefix + 8 hex of the exact value's hash."""
    pre = re.sub(r"[^A-Za-z0-9._-]", "_", x)[:40].lstrip(".") or "x"
    return f"{pre}-{hashlib.sha256(x.encode()).hexdigest()[:8]}"


def family_key(split: str, lang: str, mode: str, source: str) -> str:
    return f"{split}/{lang}/{mode}/{slug(source)}"


def assert_no_collisions(names, what: str) -> None:
    seen: dict[str, str] = {}
    for n in names:
        k = n.casefold()
        if k in seen:
            raise NameError_(f"{what}: {n!r} collides with {seen[k]!r} (case-insensitive)")
        seen[k] = n
