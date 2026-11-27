"""Emit a Lhotse/NeMo ``input_cfg`` from the resolved mix and the pack index.

One entry per shard family (split=train, language, mode, source). ``weight`` is the *utterance-draw*
probability (``weight_per_utterance`` of the mix) so that sampling by utterance realises the intended
audio-time shares (see ``simulate``). Exactly one input type is emitted per file: mixing ``shar_path``
and manifest sources in one config is the silent-override trap, so it is not generated.

File shape. NeMo (3.0.0 and 3.1.0, ``parse_and_combine_datasets``) loads a path given as ``input_cfg`` with
``OmegaConf.create(load_yaml(path))`` and iterates the result as the list of dataset groups, so the file is a bare
top-level YAML list; the mix metadata travels in comment lines. Two renderings are written per format:

``input_cfg.<fmt>.yaml``      paths relative to the file's own directory. Portable (the output directory can be moved or
                              mounted elsewhere), deterministic, and its sha256 is recorded in ``packed/pack_index.json``,
                              which the attestation binds through ``pack_index_sha256``. ``itf`` resolves the paths.
``input_cfg.<fmt>.abs.yaml``  the same list with absolute paths: NeMo loads it from any working directory. It names this
                              machine's paths, so it is not hashed; ``itdb input-cfg <dir>`` writes it again after a move.

What is bound. The sampling weights (and tags) are bound only while training reads ``input_cfg.<fmt>.yaml`` itself under
that name: ``itdb verify-attestation`` and the ``itf`` data gate compare that file with the hash in the pack index. The
``.abs.yaml`` file and any copy under another name are not hash-checked: the gate binds every path in them to the
attested pack, but their weights and tags are whatever the file says.

NeMo compatibility (verified against ``LazyNeMoTarredIterator`` / ``read_nemo_manifest``): the ``nemo_tarred`` entry uses
``manifest_filepath`` + ``tarred_audio_filepaths`` (PLURAL: with the singular key NeMo treats the entry as not tarred) with
the YAML-safe ``_OP_0..N_CL_`` brace escapes; NeMo derives the integer shard id from ``audio_<k>.tar`` /
``manifest_<k>.json`` and, for a single-shard family, groups manifest rows by an INTEGER ``shard_id`` equal to the tar id.
The packer therefore writes ``shard_id: <k>`` (int) in the NeMo-tar manifests and keeps the string id (``shard-000000``)
in ``shards.json``/``pack_index.json`` only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from ..pack import names

FORMATS = ("shar", "nemo_tar")
PATH_KEYS = ("manifest_filepath", "tarred_audio_filepaths", "shar_path")     # entry keys that hold a path
_HEADER = "# itdb input_cfg v2"


def _index(pack) -> dict:
    return pack if isinstance(pack, dict) else json.loads((Path(pack) / "pack_index.json").read_text(encoding="utf-8"))


def emit_input_cfg(mix: dict, pack, fmt: str = "shar", *, split: str = "train", root_prefix: str | None = None) -> list[dict]:
    """The list of dataset entries NeMo reads. ``pack``: a pack directory or its index document; ``root_prefix``: what the
    paths start with (default ``.``, the pack directory itself)."""
    if fmt not in FORMATS:
        raise ValueError("fmt must be shar or nemo_tar")
    idx = _index(pack)
    prefix = root_prefix if root_prefix is not None else "."
    entries = []
    missing = []
    for b in mix["buckets"]:
        key = names.family_key(split, b["language"], b["mode"], b["source"])
        fam = idx["families"].get(key)
        if fam is None or fmt not in fam:
            missing.append(key)
            continue
        d = f"{prefix}/{fam[fmt]['dir']}"
        tags = {"lang": b["language"], "mode": b["mode"], "source": b["source"], "label_kind": b["label_kind"]}
        if fmt == "shar":
            e = {"type": "lhotse_shar", "shar_path": d, "weight": round(b["weight_per_utterance"], 12), "tags": tags}
        else:
            n = fam["nemo_tar"]["n_shards"]
            e = {"type": "nemo_tarred",
                 "manifest_filepath": f"{d}/sharded_manifests/manifest__OP_0..{n - 1}_CL_.json",
                 "tarred_audio_filepaths": f"{d}/audio__OP_0..{n - 1}_CL_.tar",
                 "weight": round(b["weight_per_utterance"], 12), "tags": tags}
        entries.append(e)
    if missing:
        raise ValueError(f"mix buckets without a packed {fmt} family: {missing[:3]}")
    return entries


def input_cfg_metadata(mix: dict, pack) -> dict:
    return {"weight_semantics": "utterance_draw_probability", "mass_unit": mix["config"]["mass_unit"],
            "alpha": mix["config"]["alpha"], "dataset_hash": _index(pack)["dataset_hash"]}


def render_input_cfg(entries: list[dict], *, fmt: str, metadata: dict | None = None, absolute: bool = False) -> str:
    """YAML text: comment header + bare list. Byte-stable for the same entries and metadata."""
    other = f"input_cfg.{fmt}.yaml" if absolute else f"input_cfg.{fmt}.abs.yaml"
    head = [f"{_HEADER} ({fmt}): a bare list, as NeMo reads `input_cfg: <path to this file>`."]
    if absolute:
        head += ["# Absolute paths of the machine that wrote it: NeMo loads this file from any working directory.",
                 f"# Not hashed. After moving the data run `itdb input-cfg <directory of this file>` to write it again from {other}.",
                 f"# Paths in it are checked against the attested pack; its sampling weights and tags are not (only {other}'s are)."]
    else:
        head += ["# Paths are relative to the directory of this file. `itf` resolves them; NeMo itself resolves relative paths",
                 f"# against the working directory, so give NeMo {other} (absolute paths) or start it in this directory.",
                 "# The sha256 of this file is recorded in packed/pack_index.json (key input_cfg), which the attestation binds.",
                 f"# Its sampling weights are bound only under this name: {other} and copies are not hash-checked."]
    if metadata:
        head.append("# " + "; ".join(f"{k}={v}" for k, v in metadata.items()))
    return "\n".join(head) + "\n" + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True)


def write_input_cfg(entries: list[dict], path, *, fmt: str, metadata: dict | None = None, absolute: bool = False) -> str:
    """Write the file and return its text."""
    text = render_input_cfg(entries, fmt=fmt, metadata=metadata, absolute=absolute)
    Path(path).write_text(text, encoding="utf-8")
    return text


def load_input_cfg(path) -> list[dict]:
    """Entries of an emitted file (also accepts the pre-v2 ``{input_cfg: [...], metadata: {...}}`` mapping)."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, dict):
        doc = doc.get("input_cfg")
    if not isinstance(doc, list) or not all(isinstance(e, dict) for e in doc):
        raise ValueError(f"{path}: not an input_cfg list")
    return doc


def absolute_entries(entries: list[dict], base_dir) -> list[dict]:
    """Copies of ``entries`` whose relative paths are resolved against ``base_dir``."""
    base = Path(base_dir).resolve()
    out = []
    for e in entries:
        e = dict(e)
        for k in PATH_KEYS:
            if isinstance(e.get(k), str) and not os.path.isabs(e[k]):
                e[k] = os.path.normpath(str(base / e[k]))
        out.append(e)
    return out


def _metadata_line(path) -> dict | None:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# weight_semantics="):
            return dict(kv.split("=", 1) for kv in line[2:].split("; "))
    return None


def write_absolute_input_cfgs(out_dir) -> list[Path]:
    """(Re)write ``input_cfg.<fmt>.abs.yaml`` from every ``input_cfg.<fmt>.yaml`` in ``out_dir``."""
    out_dir = Path(out_dir)
    written = []
    for fmt in FORMATS:
        rel = out_dir / f"input_cfg.{fmt}.yaml"
        if rel.exists():
            dst = out_dir / f"input_cfg.{fmt}.abs.yaml"
            write_input_cfg(absolute_entries(load_input_cfg(rel), out_dir), dst, fmt=fmt, metadata=_metadata_line(rel), absolute=True)
            written.append(dst)
    return written
