"""Minimal dependency-free safetensors reader/writer (the format is an 8-byte little-endian header
length, a JSON header, then raw tensor bytes) plus size-based sharding.

``RawTensor`` lets CPU tests and tooling build real, standard files without torch. Torch tensors are
written through ``safetensors.torch`` (imported lazily) when present in a state dict.
No pickle is involved anywhere in this module: files can be inspected without executing code.
"""
from __future__ import annotations

import hashlib
import json
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

from ..errors import ItfError

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
MAX_HEADER = 64 * 1024 * 1024


class SafetensorsError(ItfError):
    pass


@dataclass
class RawTensor:
    dtype: str
    shape: tuple
    data: bytes

    def __post_init__(self):
        n = 1
        for s in self.shape:
            n *= s
        if self.dtype not in DTYPE_BYTES:
            raise SafetensorsError(f"unsupported dtype {self.dtype}")
        if n * DTYPE_BYTES[self.dtype] != len(self.data):
            raise SafetensorsError(f"data length {len(self.data)} != shape {self.shape} x {self.dtype}")

    @property
    def nbytes(self) -> int:
        return len(self.data)

    @classmethod
    def f32(cls, values, shape=None):
        shape = tuple(shape) if shape is not None else (len(values),)
        return cls("F32", shape, struct.pack(f"<{len(values)}f", *values))

    def floats(self) -> list[float]:
        if self.dtype != "F32":
            raise SafetensorsError("floats() supports F32 only")
        return list(struct.unpack(f"<{len(self.data)//4}f", self.data))


def tensor_nbytes(t) -> int:
    return t.nbytes if isinstance(t, RawTensor) else int(t.numel() * t.element_size())


def save_state(path: str | Path, state: dict, metadata: dict | None = None) -> None:
    """Write ``state`` (name -> RawTensor | torch.Tensor) to one safetensors file."""
    path = Path(path)
    if state and not all(isinstance(v, RawTensor) for v in state.values()):
        from safetensors.torch import save_file   # lazy; torch-backed state
        seen, out = set(), {}
        for k, v in state.items():          # tied weights share storage; safetensors refuses shared tensors
            v = v.detach().contiguous()
            ptr = v.untyped_storage().data_ptr() if v.numel() else None
            if ptr is not None and ptr in seen:
                v = v.clone()
            elif ptr is not None:
                seen.add(ptr)
            out[k] = v
        save_file(out, str(path), metadata=metadata)
        return
    header, off = {}, 0
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    for k in sorted(state):
        t = state[k]
        header[k] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [off, off + t.nbytes]}
        off += t.nbytes
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")     # unique: never shared with another writer
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for k in sorted(state):
                f.write(state[k].data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_header(path: str | Path) -> dict:
    """Header dict (tensor name -> {dtype, shape, data_offsets}, plus ``__metadata__``); validates bounds."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise SafetensorsError(f"{path.name}: truncated file")
        n = struct.unpack("<Q", raw)[0]
        if n > MAX_HEADER or 8 + n > size:
            raise SafetensorsError(f"{path.name}: invalid header length {n}")
        header = json.loads(f.read(n))
    body = size - 8 - n
    for k, v in header.items():
        if k == "__metadata__":
            continue
        lo, hi = v["data_offsets"]
        cnt = 1
        for s in v["shape"]:
            cnt *= s
        if not (0 <= lo <= hi <= body) or v["dtype"] not in DTYPE_BYTES or cnt * DTYPE_BYTES[v["dtype"]] != hi - lo:
            raise SafetensorsError(f"{path.name}: tensor {k} has inconsistent offsets/shape/dtype")
    return header


def read_state(path: str | Path) -> dict[str, RawTensor]:
    path = Path(path)
    header = read_header(path)
    n = struct.unpack("<Q", open(path, "rb").read(8))[0]
    out = {}
    with open(path, "rb") as f:
        for k, v in header.items():
            if k == "__metadata__":
                continue
            f.seek(8 + n + v["data_offsets"][0])
            out[k] = RawTensor(v["dtype"], tuple(v["shape"]), f.read(v["data_offsets"][1] - v["data_offsets"][0]))
    return out


def tensor_hashes(path: str | Path) -> dict[str, dict]:
    """name -> {dtype, shape, sha256 of raw bytes}. Streams; never builds tensors."""
    path = Path(path)
    header = read_header(path)
    n = struct.unpack("<Q", open(path, "rb").read(8))[0]
    out = {}
    with open(path, "rb") as f:
        for k, v in header.items():
            if k == "__metadata__":
                continue
            f.seek(8 + n + v["data_offsets"][0])
            out[k] = {"dtype": v["dtype"], "shape": v["shape"],
                      "sha256": hashlib.sha256(f.read(v["data_offsets"][1] - v["data_offsets"][0])).hexdigest()}
    return out


def plan_shards(sizes: dict[str, int], max_bytes: int = 5 * 1024**3) -> list[list[str]]:
    """Greedy, deterministic (sorted-name) packing into shards of at most ``max_bytes`` (a single larger
    tensor gets its own shard)."""
    shards, cur, used = [], [], 0
    for k in sorted(sizes):
        if cur and used + sizes[k] > max_bytes:
            shards.append(cur)
            cur, used = [], 0
        cur.append(k)
        used += sizes[k]
    if cur:
        shards.append(cur)
    return shards


def save_sharded(out_dir: str | Path, state: dict, max_shard_bytes: int = 5 * 1024**3, metadata: dict | None = None,
                 stem: str = "model") -> dict:
    """Write ``<stem>-00001-of-0000N.safetensors`` files and ``<stem>.safetensors.index.json``. Returns the index."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    shards = plan_shards({k: tensor_nbytes(v) for k, v in state.items()}, max_shard_bytes)
    n = max(1, len(shards))
    wm, total = {}, sum(tensor_nbytes(v) for v in state.values())
    if len(shards) == 1:
        names = [f"{stem}.safetensors"]
    else:
        names = [f"{stem}-{i+1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    for fn, keys in zip(names, shards):
        save_state(d / fn, {k: state[k] for k in keys}, metadata={**(metadata or {}), "format": "pt"})
        wm.update({k: fn for k in keys})
    index = {"metadata": {"total_size": total}, "weight_map": wm}
    (d / f"{stem}.safetensors.index.json").write_text(json.dumps(index, indent=2, sort_keys=True))
    return index
