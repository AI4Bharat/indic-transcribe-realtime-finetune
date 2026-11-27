"""Consume the data builder's gate attestation (DESIGN 2.6). Schema comes from the adapter.

``itf train`` refuses a missing/failed/stale attestation, recomputes the cheap hashes it can
(manifest files, tokenizer hash, prompt schema hash) and writes the verified attestation to the
run's ``inputs.lock.json``. An explicit override yields ``UNVERIFIED``, never ``PASS``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from ..adapters import contracts
from ..errors import GateError
from ..models.loader import sha256_bytes, sha256_file


@dataclass
class GateResult:
    state: str                      # PASS | UNVERIFIED
    attestation: dict | None
    sha256: str | None = None       # sha256 of the attestation file bytes
    reasons: list = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.state == "PASS"


def _ver(v: str) -> tuple:
    out = []
    for x in v.split("+")[0].split("."):
        digits = "".join(c for c in x if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _parse_time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def verify_attestation(att: dict, *, family: str | None = None, manifest_files: dict | None = None, tokenizer_hash: str | None = None,
                       prompt_schema_hash: str | None = None, max_age_hours: float = 168,
                       now: dt.datetime | None = None) -> list[str]:
    """Return a list of failure reasons (empty = verified)."""
    why = contracts.validate_attestation(att)
    if why:
        return [f"schema: {w}" for w in why]
    out = []
    if att["status"] != "PASS":
        out.append(f"gate status is {att['status']!r}, not PASS")
    if family is not None and att["model_family"] != family:
        out.append(f"attestation is for model_family {att['model_family']!r}, run is {family!r}")
    if att["contract_version"] != contracts.CONTRACT_VERSION:
        out.append(f"contract_version {att['contract_version']!r} != {contracts.CONTRACT_VERSION!r}")
    if _ver(att["minimum_finetune_version"]) > _ver(__version__):
        out.append(f"attestation requires finetune >= {att['minimum_finetune_version']} (have {__version__})")
    now = now or dt.datetime.now(dt.timezone.utc)
    age = (now - _parse_time(att["created_at"])).total_seconds() / 3600
    if age > max_age_hours:
        out.append(f"attestation is stale: {age:.1f} h old (> {max_age_hours} h)")
    if age < -0.1:
        out.append("attestation created_at is in the future")
    if tokenizer_hash is not None and att["tokenizer_hash"] != tokenizer_hash:
        out.append("tokenizer_hash differs from the loaded model's tokenizer hash")
    if prompt_schema_hash is not None and att["model_prompt_schema_hash"] != prompt_schema_hash:
        out.append("model_prompt_schema_hash differs from the loaded model's prompt schema hash")
    hashes = att["split_manifest_hashes"]
    for split, path in (manifest_files or {}).items():
        if split not in hashes:
            out.append(f"split {split!r} is not covered by the attestation")
        elif not Path(path).is_file():
            out.append(f"manifest for split {split!r} not found: {path}")
        elif sha256_file(path) != hashes[split]:
            out.append(f"manifest hash for split {split!r} differs from the attested one (data changed after QA)")
    return out


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (str, Path)):
        return [str(v)]
    try:
        return [str(x) for x in v]
    except TypeError:
        return [str(v)]


def _flat_paths(v) -> list:
    """str | path | list | dict(values) | OmegaConf container -> flat list of path strings."""
    if v is None:
        return []
    if hasattr(v, "_get_node"):
        from omegaconf import OmegaConf
        v = OmegaConf.to_container(v, resolve=True)
    if isinstance(v, dict):
        return [p for x in v.values() for p in _flat_paths(x)]
    return _as_list(v)


_BRACE = re.compile(r"(?:_OP_|\{)(\d+)\.\.(\d+)(?:_CL_|\})")
_PATH_KEYS = ("manifest_filepath", "tarred_audio_filepaths", "shar_path", "cuts_path")
PACK_INDEX = "pack_index.json"


def expand_shards(pattern: str) -> list[str]:
    """NeMo shard pattern -> file names: ``audio__OP_0..3_CL_.tar`` or ``audio_{0..3}.tar`` (one range per path)."""
    m = _BRACE.search(str(pattern))
    if not m:
        return [str(pattern)]
    lo, hi = int(m.group(1)), int(m.group(2))
    return [str(pattern)[:m.start()] + str(k) + str(pattern)[m.end():] for k in range(lo, hi + 1)]


def _absolutise(v, base: Path):
    if isinstance(v, str):
        return v if (Path(v).is_absolute() or "://" in v) else str(base / v)
    if isinstance(v, (list, tuple)):
        return [_absolutise(x, base) for x in v]
    return v


def load_input_cfg(path: str | Path) -> list[dict]:
    """Read an ``input_cfg`` YAML into the list NeMo expects, with every path made absolute.

    NeMo (3.0.0 / 3.1.0) reads such a file as a bare list of entries and resolves relative paths against the process
    working directory. `itdb` writes paths relative to the YAML file (so a pack can be moved), and its first releases
    wrapped the list as ``{input_cfg: [...], metadata: {...}}``, which NeMo cannot read. Both shapes are accepted here
    and paths are resolved against the YAML's own directory, so `itf` can hand NeMo an inline list that works from
    any working directory."""
    import yaml
    path = Path(path)
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and isinstance(doc.get("input_cfg"), list):
        doc = doc["input_cfg"]
    if not isinstance(doc, list) or not doc or not all(isinstance(e, dict) for e in doc):
        raise GateError(f"{path}: an input_cfg file must be a non-empty YAML list of dataset entries "
                        "(or the mapping {input_cfg: [...]} written by older itdb versions)")
    base = path.resolve().parent

    def fix(e: dict) -> dict:
        out = {}
        for k, v in e.items():
            if k in _PATH_KEYS:
                out[k] = _absolutise(v, base)
            elif k == "input_cfg" and isinstance(v, list):
                out[k] = [fix(x) for x in v]
            elif k == "input_cfg" and isinstance(v, str):
                out[k] = load_input_cfg(_absolutise(v, base))
            else:
                out[k] = v
        return out
    return [fix(e) for e in doc]


def input_cfg_entries(data_cfg) -> list[dict]:
    """The (flattened) dataset entries of ``data.input_cfg``: a YAML path, or an inline list."""
    ic = data_cfg.get("input_cfg")
    if not ic:
        return []
    if isinstance(ic, (str, Path)):
        if not Path(str(ic)).is_file():
            raise GateError(f"data.input_cfg file not found: {ic}")
        entries = load_input_cfg(ic)
    else:
        from omegaconf import OmegaConf
        entries = (OmegaConf.to_container(ic, resolve=True) if hasattr(ic, "_get_node") else ic) or []
    flat = []

    def walk(es):
        for e in es:
            if isinstance(e, dict) and isinstance(e.get("input_cfg"), list):
                walk(e["input_cfg"])
            elif isinstance(e, dict):
                flat.append(e)
    walk(entries)
    return flat


def training_sources(data_cfg) -> dict:
    """What the run reads: {"train": [flat manifests], "dev": [flat validation manifests], "packed": [entries]} where a
    packed entry is {"fmt": "nemo_tar", "manifests": [...], "tars": [...]} or {"fmt": "shar", "dir": path}."""
    src = {"train": _flat_paths(data_cfg.get("manifest_filepath")), "dev": _flat_paths(data_cfg.get("validation_manifest")),
           "packed": []}

    def tarred(manifests, tars):
        src["packed"].append({"fmt": "nemo_tar",
                              "manifests": [f for p in _flat_paths(manifests) for f in expand_shards(p)],
                              "tars": [f for p in _flat_paths(tars) for f in expand_shards(p)]})
    t = data_cfg.get("tarred") or {}
    if t.get("tarred_audio_filepaths") is not None or t.get("manifest_filepath") is not None:
        tarred(t.get("manifest_filepath"), t.get("tarred_audio_filepaths"))
    for d in _flat_paths(data_cfg.get("shar_path")):
        src["packed"].append({"fmt": "shar", "dir": d})
    for e in input_cfg_entries(data_cfg):
        why = _entry_mismatch(e)
        if why:                 # bind exactly what NeMo will read: it dispatches on `type`, not on which keys are present
            src["packed"].append({"fmt": "unknown", "entry": {k: v for k, v in e.items() if k not in ("weight", "tags")},
                                  "why": why})
            continue
        if e.get("shar_path"):
            src["packed"] += [{"fmt": "shar", "dir": d} for d in _flat_paths(e["shar_path"])]
        elif e.get("tarred_audio_filepaths"):
            tarred(e.get("manifest_filepath"), e["tarred_audio_filepaths"])
        elif e.get("manifest_filepath"):
            src["train"] += _flat_paths(e["manifest_filepath"])
        else:
            src["packed"].append({"fmt": "unknown", "entry": {k: v for k, v in e.items() if k not in ("weight", "tags")}})
    return src


#: input_cfg entry type -> the source keys NeMo's parser for that type reads (nemo/nemo_tarred: read_nemo_manifest;
#: lhotse/lhotse_shar: read_lhotse_manifest, which reads shar_path when set, else cuts_path). cuts_path is never bindable.
_TYPE_KEYS = {"nemo": ({"manifest_filepath"}, {"manifest_filepath", "tarred_audio_filepaths"}),
              "nemo_tarred": ({"manifest_filepath"}, {"manifest_filepath", "tarred_audio_filepaths"}),
              "lhotse": ({"shar_path"},), "lhotse_shar": ({"shar_path"},)}


def _entry_mismatch(e: dict) -> str | None:
    """Why an input_cfg entry cannot be bound, or None. The gate must see the same source NeMo reads."""
    keys = {k for k in _PATH_KEYS if e.get(k) is not None}
    allowed = _TYPE_KEYS.get(e.get("type"))
    if allowed is None:
        return f"input_cfg entry type {e.get('type')!r} is not one the data gate can bind ({', '.join(_TYPE_KEYS)})"
    if keys not in allowed:
        return (f"input_cfg entry of type {e['type']!r} names {sorted(keys)}; NeMo reads {' or '.join(map(str, map(sorted, allowed)))} "
                "for that type, and any other source key would be read unchecked or ignored")
    return None


def find_pack_root(path: str | Path) -> Path | None:
    """Nearest parent directory holding ``pack_index.json`` (the ``packed/`` directory written by `itdb`)."""
    p = Path(path).resolve()
    for d in (p, *p.parents):
        if (d / PACK_INDEX).is_file():
            return d
    return None


class _Packs:
    """pack_index.json of each pack root, read once and checked against the attestation."""

    def __init__(self, att: dict):
        self.att, self.cache = att, {}

    def family(self, directory: Path, fmt: str) -> tuple[dict | None, Path | None, str | None]:
        """(family record, pack root, reason-if-unbound) for a consumed family directory."""
        root = find_pack_root(directory)
        if root is None:
            return None, None, f"{directory} is not inside an itdb pack (no {PACK_INDEX} in any parent directory)"
        if root not in self.cache:
            raw = (root / PACK_INDEX).read_bytes()
            want = self.att.get("pack_index_sha256")
            if not want:
                self.cache[root] = (None, "the attestation carries no pack_index_sha256: it cannot bind a packed source")
            elif sha256_bytes(raw) != want:
                self.cache[root] = (None, f"{root / PACK_INDEX} is not the pack index this attestation was issued for "
                                          "(sha256 differs: the pack changed after QA, or it is another pack)")
            else:
                self.cache[root] = (json.loads(raw), None)
        idx, why = self.cache[root]
        if idx is None:
            return None, root, why
        rel = Path(directory).resolve().relative_to(root).as_posix()
        for key, fam in idx.get("families", {}).items():
            if (fam.get(fmt) or {}).get("dir") == rel:
                return {**fam, "key": key}, root, None
        return None, root, f"{directory} is not a {fmt} family of the attested pack {root}"


def verify_packed_entry(entry: dict, packs: _Packs, role: str = "train") -> list[str]:
    """Bind one tarred / SHAR source to the attestation through ``pack_index_sha256`` (see docs/finetune/data.md).

    Cheap hashes only: the sharded manifests (NeMo-tar) and the cuts files (SHAR). The audio tars are checked for
    presence; their bytes are covered by ``itdb verify-attestation``, not re-hashed at every training start."""
    fmt = entry["fmt"]
    if fmt == "unknown":
        return [f"input_cfg entry cannot be bound to the attestation ({entry.get('why') or 'no manifest_filepath / shar_path'}): "
                f"{entry['entry']}"]
    if fmt == "shar":
        d = Path(entry["dir"])
        if not d.is_dir():
            return [f"SHAR directory not found: {d}"]
        fam, root, why = packs.family(d, "shar")
        if fam is None:
            return [f"source not bound: {why}"]
        out = _role(fam, role)
        expected = set()
        for sh in fam["shar"].get("shards", []):
            expected |= {sh["cuts"], sh["recording"]}
            if not (d / sh["cuts"]).is_file() or sha256_file(d / sh["cuts"]) != sh["cuts_sha256"]:
                out.append(f"SHAR cuts file {d / sh['cuts']} is missing or differs from the attested pack index")
            if not (d / sh["recording"]).is_file():
                out.append(f"SHAR recording tar not found: {d / sh['recording']}")
        stray = sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in expected
                       and p.name.startswith(("cuts.", "recording.")))
        if stray:
            out.append(f"SHAR directory {d} holds shard files that are not in the attested pack index: {stray[:3]}")
        return out
    manifests, tars = [Path(x) for x in entry["manifests"]], [Path(x) for x in entry["tars"]]
    if not manifests or not tars:
        return ["a tarred source needs both manifest_filepath and tarred_audio_filepaths"]
    dirs = {t.parent for t in tars}
    if len(dirs) != 1:
        return [f"one tarred entry must read one shard family; found tar directories {sorted(map(str, dirs))[:3]}"]
    d = dirs.pop()
    fam, root, why = packs.family(d, "nemo_tar")
    if fam is None:
        return [f"source not bound: {why}"]
    out = _role(fam, role)
    n = int(fam["nemo_tar"]["n_shards"])
    want_m = [d / "sharded_manifests" / f"manifest_{k}.json" for k in range(n)]
    want_t = [d / f"audio_{k}.tar" for k in range(n)]
    if [m.resolve() for m in manifests] != [m.resolve() for m in want_m] or [t.resolve() for t in tars] != [t.resolve() for t in want_t]:
        return out + [f"tarred source {d} must read exactly shards 0..{n - 1} of the attested family "
                      f"(sharded_manifests/manifest_<k>.json with audio_<k>.tar); got {len(manifests)} manifest(s), {len(tars)} tar(s)"]
    missing = [str(f) for f in want_m + want_t if not f.is_file()]
    if missing:
        return out + [f"tarred shard file(s) not found, e.g. {missing[:2]}"]
    h = hashlib.sha256()
    for m in want_m:        # the family manifest is the byte concatenation of its sharded manifests, in shard order
        h.update(m.read_bytes())
    if h.hexdigest() != fam["nemo_tar"]["manifest_sha256"]:
        out.append(f"sharded manifests of {d} differ from the attested pack index (data changed after QA)")
    return out


def _role(fam: dict, role: str) -> list[str]:
    if fam.get("split") != role:
        return [f"{fam['key']} is a {fam.get('split')!r} family of the pack, but it is configured as the {role} source"]
    return []


def verify_source_binding(att: dict, data_cfg, manifest_files: dict | None = None) -> list[str]:
    """Bind everything the run reads to the attestation. Flat manifests by role: a training manifest must hash to the
    attested ``train`` split and a validation manifest to ``dev`` (never ``test``: selection must not see the ruler).
    Tarred / SHAR sources through the attested pack index (:func:`verify_packed_entry`)."""
    if data_cfg is None:      # a bare gate block (no run config around it): data.gate.manifest_files is all there is to bind
        return [] if manifest_files else ["source not bound: no data config supplied"]
    try:
        src = training_sources(data_cfg)
    except GateError as e:
        return [f"source not bound: {e}"]
    hashes = att.get("split_manifest_hashes") or {}
    out = []
    if not src["train"] and not src["packed"]:
        out.append("source not bound: no consumed training manifest could be identified")
    for role, split in (("train", "train"), ("dev", "dev")):
        for f in src[role]:
            if not Path(f).is_file():
                out.append(f"consumed manifest not found: {f}")
                continue
            h = sha256_file(f)
            if h == hashes.get(split):
                continue
            other = [k for k, v in hashes.items() if v == h]
            if other:
                what = "training" if role == "train" else "validation"
                out.append(f"consumed manifest {f} is the attested {other[0]!r} split, but it is configured as the "
                           f"{what} manifest (which must be the {split!r} split)")
            else:
                out.append(f"consumed manifest {f} is not covered by the attestation (hash matches no attested split)")
    packs = _Packs(att)
    for e in src["packed"]:
        out += verify_packed_entry(e, packs)
    if not out:
        out += verify_input_cfg_file(data_cfg, packs)
    return out


def verify_input_cfg_file(data_cfg, packs: _Packs) -> list[str]:
    """Newer `itdb` packs record the sha256 of the ``input_cfg.<fmt>.yaml`` they emit in the (attested) pack index, which
    also binds the sampling weights. When the configured file is that file, it must be unchanged. Other files (a copy
    with absolute paths, a hand-written mix) are allowed: every path in them has been bound above, their weights are
    the user's."""
    ic = data_cfg.get("input_cfg")
    if not isinstance(ic, (str, Path)):
        return []
    f = Path(str(ic)).resolve()
    out = []
    for root, (idx, _why) in packs.cache.items():
        for fmt, rec in ((idx or {}).get("input_cfg") or {}).items():
            if isinstance(rec, dict) and rec.get("sha256") and (root.parent / str(rec.get("file", ""))).resolve() == f \
                    and sha256_file(f) != rec["sha256"]:
                out.append(f"{f} differs from the {fmt} input_cfg recorded in the attested pack index (entries or sampling "
                           "weights were edited after QA); use a copy under another name for a deliberate change")
    return out


def check_gate(gate_cfg, *, family=None, tokenizer_hash=None, prompt_schema_hash=None, now=None,
               data_cfg=None, bind_source: bool = True) -> GateResult:
    """Apply the run's ``data.gate`` policy. ``data_cfg`` (default: the parent ``data`` node of ``gate_cfg``)
    binds the attestation to the configured training source: every manifest the run consumes must hash to
    a split in the attestation."""
    if data_cfg is None and hasattr(gate_cfg, "_get_parent"):
        data_cfg = gate_cfg._get_parent()
    path = gate_cfg.get("attestation_path")
    reasons: list[str] = []
    att = None
    digest = None
    if not path:
        reasons.append("no attestation_path configured")
    elif not Path(path).is_file():
        reasons.append(f"attestation file not found: {path}")
    else:
        try:
            raw = Path(path).read_bytes()
            digest = sha256_bytes(raw)
            att = json.loads(raw)
        except json.JSONDecodeError as e:
            reasons.append(f"attestation is not valid JSON: {e}")
    if att is not None:
        reasons += verify_attestation(
            att, family=family, manifest_files=dict(gate_cfg.get("manifest_files") or {}), tokenizer_hash=tokenizer_hash,
            prompt_schema_hash=prompt_schema_hash, max_age_hours=gate_cfg.get("max_age_hours", 168), now=now)
        if bind_source:
            reasons += verify_source_binding(att, data_cfg, dict(gate_cfg.get("manifest_files") or {}))
        reasons = list(dict.fromkeys(reasons))     # one reason said once: an unbound pack was reported once per source
    if not reasons:
        return GateResult("PASS", att, digest, [])
    if gate_cfg.get("required", True) and not gate_cfg.get("override_unverified", False):
        raise GateError("data gate refused training: " + "; ".join(reasons) +
                        ". Re-run the data builder (itdb) gate, or set data.gate.override_unverified=true "
                        "(run is then stamped UNVERIFIED).")
    return GateResult("UNVERIFIED", att, digest, reasons)
