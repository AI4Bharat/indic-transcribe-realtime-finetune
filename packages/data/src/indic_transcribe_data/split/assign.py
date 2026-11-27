"""Group-aware, append-stable train/dev/test assignment.

Atomic split groups are the connected closure of recording, speaker, document and duplicate-cluster
keys. A group's split is a pure function of a stable hash of its group key until it is *registered*;
the registry (``split_registry.json``) then freezes every published segment and atom, so appending new
data can never move an existing item. New segments that bridge two frozen groups of different splits
cannot be placed without leakage: they are quarantined with the matching ``*_split_leakage`` code and
never move anything. Assignment is independent of input order.

Small data. A hash threshold can leave a required split (``train``, and ``dev`` when its ratio is above zero)
without any group of a language, for example five speakers at 96/2/2. Before anything is registered such a split is
filled by moving ONE whole unregistered group into it (never a part of a group, so the result stays leakage-safe): the
group whose audio duration is closest to the split's share of that language, taken from a split that keeps another
group of the language. Only when there is no such group may ``train`` empty ``dev`` or ``test``, and ``dev`` empty
``test``; ``dev`` never empties ``train``. A language with a single group cannot be
split at all: it stays in ``train`` and the report lists it under ``languages_without_dev``. A group that holds
several languages moves only if no language of the group loses a split that outranks the one being filled and no other
language of the group would end with more audio in ``dev`` than in ``train``; among the allowed groups the move with the
smallest total distance from the ratios, summed over every language the group holds, is chosen. Every move is listed in
the report under ``rebalanced``, every split left empty because no group could move safely under ``not_rebalanced``.

Ratios are part of the registry. A registry written with other ratios (or another salt) is refused with
:class:`SplitConfigChanged` unless ``resplit=True``, which discards the frozen assignments and splits again.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..dedup.cluster import UnionFind
from ..pack.common import by_segment, canonical_json, document_key, speaker_key

SPLITS = ("test", "dev", "train")     # cumulative order used by the hash threshold
_DECISION_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}
_KIND_CODE = {"rec": "recording_split_leakage", "spk": "speaker_split_leakage", "doc": "parent_split_leakage",
              "dup": "parent_split_leakage", "seg": "parent_split_leakage"}
# conflict resolution prefers the most specific key when choosing a quarantine code
_KIND_ORDER = ("rec", "spk", "doc", "dup", "seg")
_PRIORITY = {"train": 0, "dev": 1, "test": 2}     # a split may empty a split of lower priority to get its first group
_KIND_NAME = {"rec": "recording", "spk": "speaker_id", "doc": "document_id", "dup": "duplicate cluster"}


class SplitError(ValueError):
    """The requested split cannot be produced; the message says what to change."""


class SplitConfigChanged(SplitError):
    """The split registry was written with other ratios or another salt than the ones requested now."""


@dataclass
class SplitConfig:
    ratios: dict = field(default_factory=lambda: {"train": 0.96, "dev": 0.02, "test": 0.02})
    per_language_ratios: dict = field(default_factory=dict)      # e.g. {"sat": {"train": .9, "dev": .05, "test": .05}}
    salt: str = "itdb-split-v1"
    pseudo_allowed: tuple = ("train",)
    fill_required: bool = True          # move one whole group into an empty required split (see module docstring)

    def fingerprint(self) -> dict:
        """What decides where a group goes: stored in the registry and compared on the next run."""
        return {"ratios": {k: float(v) for k, v in sorted(self.ratios.items())},
                "per_language_ratios": {l: {k: float(v) for k, v in sorted(r.items())}
                                        for l, r in sorted(self.per_language_ratios.items())},
                "salt": self.salt}

    def required_splits(self) -> tuple:
        """``train`` always; ``dev`` unless every ratio table sets it to zero (a deliberate train-only build)."""
        dev = any(r.get("dev", 0) > 0 for r in (self.ratios, *self.per_language_ratios.values()))
        return ("train", "dev") if dev else ("train",)

    def ratios_for(self, lang: str) -> dict:
        r = self.per_language_ratios.get(lang, self.ratios)
        if abs(sum(r.values()) - 1.0) > 1e-9 or set(r) != {"train", "dev", "test"}:
            raise ValueError(f"ratios for {lang!r} must be train/dev/test summing to 1: {r}")
        return r


class SplitRegistry:
    """Frozen split decisions. ``segments``: id -> [split, group]; ``atoms``: atom -> [split, group];
    ``config``: the :meth:`SplitConfig.fingerprint` they were made with (``None`` in registries written before it was stored)."""

    def __init__(self, segments=None, atoms=None, config=None):
        self.segments: dict[str, list[str]] = segments or {}
        self.atoms: dict[str, list[str]] = atoms or {}
        self.config: dict | None = config

    @classmethod
    def load(cls, path) -> "SplitRegistry":
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(d["segments"], d["atoms"], d.get("config"))

    def save(self, path) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        doc = {"schema": "itdb.split-registry/v1", "segments": self.segments, "atoms": self.atoms}
        if self.config is not None:
            doc["config"] = self.config
        text = json.dumps(doc, sort_keys=True, indent=0, ensure_ascii=False) + "\n"
        Path(path).write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode()).hexdigest()


def hash_unit(salt: str, lang: str, key: str) -> float:
    h = hashlib.sha256(f"{salt}|{lang}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def hash_split(salt: str, lang: str, key: str, ratios: dict) -> str:
    u = hash_unit(salt, lang, key)
    t = ratios["test"]
    if u < t:
        return "test"
    if u < t + ratios["dev"]:
        return "dev"
    return "train"


def segment_atoms(row: dict, members: list[str]) -> list[str]:
    atoms = [f"rec:{row['recording_id']}", f"seg:{row['segment_id']}"]
    sk, dk = speaker_key(row), document_key(row)
    if sk:
        atoms.append(f"spk:{sk}")
    if dk:
        atoms.append(f"doc:{dk}")
    atoms += [f"dup:{m}" for m in members]
    return sorted(set(atoms))


@dataclass
class SplitResult:
    rows: list[dict]
    registry: SplitRegistry
    report: dict


def assign_splits(rows: list[dict], registry: SplitRegistry | None = None, cfg: SplitConfig | None = None,
                  clusters: dict[str, list[str]] | None = None, *, resplit: bool = False) -> SplitResult:
    cfg = cfg or SplitConfig()
    reg_in = registry or SplitRegistry()
    fp = cfg.fingerprint()
    registry_note = None
    check_split_settings(reg_in, cfg, resplit=resplit)
    if reg_in.segments or reg_in.atoms:
        if reg_in.config != fp and resplit:
            # also for a registry written before the settings were stored (config None): it cannot be shown to match,
            # and the user asked for a re-split, so the frozen assignments are discarded exactly as for a known change
            registry_note = (f"resplit: {len(reg_in.segments)} frozen segment(s) of the previous registry were discarded "
                             f"(previous config {canonical_json(reg_in.config) if reg_in.config is not None else 'not recorded'})")
            reg_in = SplitRegistry()
        elif reg_in.config is None:
            registry_note = ("the split registry does not record the ratios it was written with: frozen segments keep "
                             "their split, the requested ratios apply to new data only (pass resplit to split again)")
    reg = SplitRegistry(copy.deepcopy(reg_in.segments), copy.deepcopy(reg_in.atoms), fp)
    segs = by_segment(rows)
    # cluster membership: from dedup if supplied, else from the rows' duplicate_cluster_id
    if clusters is None:
        tmp: dict[str, list[str]] = defaultdict(list)
        for sid, r in segs.items():
            tmp[r.get("grouping", {}).get("duplicate_cluster_id") or f"dup-{sid}"].append(sid)
        clusters = {k: sorted(v) for k, v in tmp.items()}
    members_of = {m: ms for ms in clusters.values() for m in ms}
    atoms = {sid: segment_atoms(r, members_of.get(sid, [sid])) for sid, r in segs.items()}

    new_sids = sorted(s for s in segs if s not in reg_in.segments)
    uf = UnionFind()
    owner: dict[str, str] = {}
    for sid in new_sids:
        uf.add(sid)
        for a in atoms[sid]:
            if a in owner:
                uf.union(owner[a], sid)
            else:
                owner[a] = sid
    comps = uf.components()

    decided: dict[str, tuple[str, str]] = {}        # sid -> (split, group)
    quarantined: dict[str, str] = {}                # sid -> reason code
    n_conflict_components = 0
    free: dict[str, dict] = {}                      # group id -> unregistered group that no frozen atom constrains
    for root, members in sorted(comps.items()):
        hit_splits = set()
        hits_by_seg: dict[str, dict[str, set]] = {}
        for sid in members:
            h: dict[str, set] = defaultdict(set)
            for a in atoms[sid]:
                if a in reg_in.atoms:
                    h[reg_in.atoms[a][0]].add(a)
            hits_by_seg[sid] = h
            hit_splits |= set(h)
        if not hit_splits:
            lang = segs[members[0]]["language"]["target_lang"]
            key = members[0]
            sp = hash_split(cfg.salt, lang, key, cfg.ratios_for(lang))
            grp = "grp-" + hashlib.sha256(f"{cfg.salt}|{key}".encode()).hexdigest()[:16]
            free[grp] = {"lang": lang, "key": key, "members": members, "split": sp}
            for sid in members:
                decided[sid] = (sp, grp)
        elif len(hit_splits) == 1:
            sp = next(iter(hit_splits))
            grp = min(reg_in.atoms[a][1] for h in hits_by_seg.values() for atoms_ in h.values() for a in atoms_)
            for sid in members:
                decided[sid] = (sp, grp)
        else:
            n_conflict_components += 1
            for sid in members:
                h = hits_by_seg[sid]
                if len(h) == 1:
                    sp = next(iter(h))
                    a0 = sorted(next(iter(h.values())))[0]
                    decided[sid] = (sp, reg_in.atoms[a0][1])
                else:
                    kinds = {a.split(":", 1)[0] for s in h.values() for a in s} if h else \
                        {a.split(":", 1)[0] for a in atoms[sid] if a.split(":", 1)[0] in ("rec", "spk", "doc")}
                    kind = next((k for k in _KIND_ORDER if k in kinds), "dup")
                    quarantined[sid] = _KIND_CODE[kind]
                    # keep grouping metadata consistent: the split of the most specific hit, else train
                    if h:
                        a_best = sorted(a for s in h.values() for a in s)[0]
                        decided[sid] = (reg_in.atoms[a_best][0], reg_in.atoms[a_best][1])
                    else:
                        decided[sid] = ("train", "grp-conflict-" + hashlib.sha256(sid.encode()).hexdigest()[:12])
    # frozen segments keep their entry
    for sid in segs:
        if sid in reg_in.segments:
            decided[sid] = tuple(reg_in.segments[sid])  # type: ignore[assignment]
    rebalanced, not_rebalanced = (_fill_required_splits(rows, segs, decided, quarantined, free, cfg)
                                  if cfg.fill_required else ([], []))

    out = []
    pseudo_q = 0
    for r in sorted(rows, key=lambda r: r["example_id"]):
        sid = r["segment_id"]
        sp, grp = decided[sid]
        r2 = copy.deepcopy(r)
        g = r2.setdefault("grouping", {})
        g["split"], g["split_group_id"] = sp, grp
        codes = []
        if sid in quarantined:
            codes.append(quarantined[sid])
        if r2["label"]["kind"] == "pseudo" and sp not in cfg.pseudo_allowed:
            codes.append("pseudo_label_in_eval_split")
            pseudo_q += 1
        if codes:
            q = r2["quality"]
            # every code here is hard_fail severity: the contract requires decision=fail
            q["decision"] = "fail"
            q["reason_codes"] = sorted(set(q["reason_codes"]) | set(codes))
        out.append(r2)
        # register everything that stays in play (quarantined/failed rows never freeze atoms)
    for sid in segs:
        if sid in reg.segments or sid in quarantined:
            continue
        sp, grp = decided[sid]
        reg.segments[sid] = [sp, grp]
        for a in atoms[sid]:
            reg.atoms.setdefault(a, [sp, grp])
    # report
    counts: dict = defaultdict(lambda: defaultdict(lambda: {"segments": 0, "hours": 0.0}))
    seen = set()
    for r in out:
        if r["segment_id"] in seen:
            continue
        seen.add(r["segment_id"])
        c = counts[r["language"]["target_lang"]][r["grouping"]["split"]]
        c["segments"] += 1
        c["hours"] += r["audio"]["duration"] / 3600.0
    groups = _group_summary(out, atoms, cfg)
    report = {"schema": "itdb.split-report/v1", "salt": cfg.salt, "ratios": cfg.ratios,
              "per_language_ratios": cfg.per_language_ratios, "required_splits": list(cfg.required_splits()),
              "registry_note": registry_note, "rebalanced": rebalanced,
              "not_rebalanced": not_rebalanced, **groups,
              "new_segments": len(new_sids), "frozen_segments": len(segs) - len(new_sids),
              "new_groups": len({decided[s][1] for s in new_sids}), "conflict_components": n_conflict_components,
              "quarantined_leakage": {s: c for s, c in sorted(quarantined.items())},
              "pseudo_quarantined_rows": pseudo_q,
              "per_language": {l: {s: {"segments": v["segments"], "hours": round(v["hours"], 6)}
                                    for s, v in sorted(d.items())} for l, d in sorted(counts.items())}}
    return SplitResult(out, reg, report)


def check_split_settings(registry: SplitRegistry, cfg: SplitConfig, *, resplit: bool = False) -> None:
    """Raise :class:`SplitConfigChanged` when ``registry`` freezes segments under other recorded settings than ``cfg``
    and ``resplit`` is not set. Cheap (no rows needed): the back half calls it before it changes or recomputes anything."""
    fp = cfg.fingerprint()
    if (registry.segments or registry.atoms) and registry.config is not None and registry.config != fp and not resplit:
        raise SplitConfigChanged(_config_changed_message(registry, fp))


def _config_changed_message(reg: SplitRegistry, requested: dict) -> str:
    old, new = reg.config or {}, requested
    what = [f"{k}: {canonical_json(old.get(k))} -> {canonical_json(new.get(k))}" for k in sorted(new) if old.get(k) != new.get(k)]
    return ("split settings changed after a dataset was published with the previous ones (" + "; ".join(what) + "). "
            f"The split registry freezes {len(reg.segments)} segment(s), so the new settings would only reach new data. "
            "Either restore the previous settings, or re-split everything on purpose: set `resplit: true` in the BackHalf "
            "params of the recipe (or pass `--resplit` to `itdb backhalf`). A re-split moves rows between train, dev and "
            "test: scores measured on the old dev or test split are not comparable with the new one, and a model trained "
            "on the old train split may have seen rows of the new dev and test splits.")


def _eligible(rows: list[dict], cfg: SplitConfig) -> dict[str, set]:
    """split -> segment ids that could be packed there (decision pass|warn; pseudo labels only where allowed)."""
    ok: dict[str, set] = {s: set() for s in ("train", "dev", "test")}
    for r in rows:
        if r["quality"]["decision"] in ("pass", "warn"):
            for s in ok:
                if r["label"]["kind"] != "pseudo" or s in cfg.pseudo_allowed:
                    ok[s].add(r["segment_id"])
    return ok


def _fill_required_splits(rows, segs, decided, quarantined, free, cfg: SplitConfig) -> tuple[list[dict], list[dict]]:
    """Give every language its required splits when a hash threshold left one empty (module docstring). Only groups in
    ``free`` (unregistered, not tied to a frozen atom) move, and always as a whole. Mutates ``decided``.

    A group may hold several languages (a bilingual speaker): a move is allowed only if it leaves no language of the
    group without a split that outranks the one being filled, so filling ``dev`` never empties anybody's ``train``, and
    only if no other language of the group ends with more audio in the filled evaluation split than in ``train``. Among
    the allowed groups the one with the smallest total distance from the ratios over all its languages is moved.
    Returns ``(moves, skipped)``: ``skipped`` lists the splits left empty because every candidate was unsafe."""
    ok = _eligible(rows, cfg)
    dur = {sid: float(r["audio"]["duration"]) for sid, r in segs.items()}
    lang_of = {sid: r["language"]["target_lang"] for sid, r in segs.items()}
    langs = sorted(set(lang_of.values()))

    def present() -> dict[str, dict[str, set]]:
        """language -> split -> group ids that hold a packable segment of that language there"""
        out: dict[str, dict[str, set]] = {l: {s: set() for s in _PRIORITY} for l in langs}
        for sid, (sp, grp) in decided.items():
            if sid not in quarantined and sid in ok[sp]:
                out[lang_of[sid]][sp].add(grp)
        return out

    def hours() -> dict[str, dict[str, float]]:
        """language -> split -> seconds of packable audio there"""
        out: dict[str, dict[str, float]] = {l: {s: 0.0 for s in _PRIORITY} for l in langs}
        for sid, (sp, _grp) in decided.items():
            if sid not in quarantined and sid in ok[sp]:
                out[lang_of[sid]][sp] += dur[sid]
        return out

    total = {l: sum(dur[sid] for sid in decided if lang_of[sid] == l and sid in ok["train"]) for l in langs}
    moves, skipped = [], []
    have = present()
    for want in ("train", "dev"):
        for lang in langs:
            ratios = cfg.ratios_for(lang)
            if ratios[want] <= 0 or have[lang][want]:
                continue
            h = hours()
            cands, unsafe = [], []
            for grp, g in free.items():
                src = g["split"]
                usable = [sid for sid in g["members"] if lang_of[sid] == lang and sid in ok[want] and sid not in quarantined]
                if src == want or not usable:
                    continue
                # does the move take the only group of `src` away from one of the group's languages?
                empties = any(have[m][src] == {grp} for m in {lang_of[sid] for sid in g["members"]})
                if empties and _PRIORITY[src] < _PRIORITY[want]:
                    continue
                d = sum(dur[sid] for sid in usable)
                # the other languages of the group move too: count how far the move takes each of them from its ratios
                # (seconds), and never let it leave one of them with more audio in an evaluation split than in train
                side, bad = 0.0, []
                for m in sorted({lang_of[sid] for sid in g["members"]} - {lang}):
                    dm = sum(dur[sid] for sid in g["members"] if lang_of[sid] == m and sid not in quarantined and sid in ok[src])
                    if not dm:
                        continue
                    rm, hm = cfg.ratios_for(m), h[m]
                    after = dict(hm, **{src: hm[src] - dm, want: hm[want] + dm})
                    side += sum(abs(after[s] - rm[s] * total[m]) - abs(hm[s] - rm[s] * total[m]) for s in (src, want))
                    if want != "train" and after[want] > after["train"]:
                        bad.append(f"{m!r} ({dm / 3600.0:.3f} h)")
                if bad:
                    unsafe.append(f"{grp} would also move {', '.join(bad)} into {want}")
                    continue
                cands.append((empties, abs(d - ratios[want] * total[lang]) + side, hash_unit(cfg.salt, lang, g["key"]),
                              g["key"], grp, d))
            if not cands:
                if unsafe:
                    skipped.append({"lang": lang, "to": want, "reason": "every group that could fill it holds other "
                                    "languages and would leave one of them with more audio in " + want + " than in train: "
                                    + "; ".join(unsafe[:3])})
                continue
            # a group whose split keeps another one first, then the smallest total distance from the ratios over every
            # language the group holds (the filled language's distance from its share, plus what the move costs the
            # others); ties by hash and key, so the choice is deterministic and independent of input order
            _, _, _, _, grp, d = min(cands)
            g = free[grp]
            moves.append({"lang": lang, "group": grp, "from": g["split"], "to": want, "segments": len(g["members"]),
                          "hours": round(d / 3600.0, 6),
                          "reason": f"no {want} group for {lang!r} under the hash threshold ({want} ratio {ratios[want]})"})
            g["split"] = want
            for sid in g["members"]:
                decided[sid] = (want, grp)
            have = present()
    return moves, skipped


def _group_summary(out_rows: list[dict], atoms: dict, cfg: SplitConfig) -> dict:
    """Per-language group counts, languages that could not get a dev split, and what ties the largest group together."""
    ok = _eligible(out_rows, cfg)
    by_lang: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))     # lang -> group -> segments
    split_of: dict[str, str] = {}
    for r in out_rows:
        sid, g = r["segment_id"], r["grouping"]
        if sid in ok["train"]:
            by_lang[r["language"]["target_lang"]][g["split_group_id"]].add(sid)
            split_of[sid] = g["split"]
    groups, no_dev, warnings = {}, [], []
    for lang, gs in sorted(by_lang.items()):
        n_seg = sum(len(v) for v in gs.values())
        grp, members = max(gs.items(), key=lambda kv: (len(kv[1]), kv[0]))
        has_dev = any(split_of[s] == "dev" and s in ok["dev"] for v in gs.values() for s in v)
        groups[lang] = {"groups": len(gs), "segments": n_seg, "largest_group_fraction": round(len(members) / n_seg, 6)}
        if not has_dev and cfg.ratios_for(lang)["dev"] > 0:
            no_dev.append(lang)
        if len(members) > 1 and len(members) > 0.5 * n_seg:
            shared = Counter(a for s in members for a in atoms.get(s, ()) if a.split(":", 1)[0] in ("rec", "spk", "doc"))
            a, n = min(shared.items(), key=lambda kv: (-kv[1], kv[0])) if shared else ("dup:", len(members))
            kind, _, val = a.partition(":")
            warnings.append(f"{lang}: one split group holds {len(members)} of {n_seg} segments; "
                            f"{n} of them share {_KIND_NAME[kind]} {val!r}. A group never crosses splits, so the "
                            f"splits cannot follow the ratios")
    return {"groups_per_language": groups, "languages_without_dev": no_dev, "warnings": warnings}
