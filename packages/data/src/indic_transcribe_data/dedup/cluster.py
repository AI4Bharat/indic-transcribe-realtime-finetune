"""Exact + near-duplicate detection and connected-component clustering (D-22).

Edges (segment level, a row's ``segment_id`` is the node):
  exact_pcm      identical ``segment_pcm_sha256``
  exact_span     same canonical recording PCM and identical sample span
  interval       same canonical recording PCM with overlapping sample spans (source-time overlap)
  near_candidate log-mel fingerprint similarity >= 0.90 (duration ratio / overlap checks satisfied)
  near_verified  ... >= 0.95
Near-duplicate recall on real speech is limited (re-encoded and shifted copies are mostly missed): see ``fingerprint``.
Text-only matches are reported (``text_groups``) but never become cluster edges (COUNCIL: common
phrases from different speakers are legitimate); the leakage gate escalates them only for long texts.
"""
from __future__ import annotations

import copy
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

from . import fingerprint as fpm
from ..pack.common import by_segment, canonical_json, read_segment_pcm, sha256_text

_DECISION_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}


@dataclass
class DedupConfig:
    candidate_similarity: float = 0.90
    verified_similarity: float = 0.95
    duration_ratio: tuple[float, float] = (0.95, 1.05)
    minimum_overlap_fraction: float = 0.80
    minimum_overlap_sec: float = 2.0
    near_match_action: str = "review"        # review | annotate
    exact_cross_split_action: str = "fail"
    min_fingerprint_hits: int = 8            # aligned frames (same time offset, 3 of 4 bytes equal) that make a pair a candidate
    max_fingerprint_posting: int = 2000      # a fingerprint key held by more frames than this is not searched (silence, tones)
    text_min_chars: int = 20                 # generic short phrases are excluded from text groups


class UnionFind:
    def __init__(self):
        self.p: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.p.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic root: lexicographically smallest
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb

    def components(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in sorted(self.p):
            out[self.find(x)].append(x)
        return dict(out)


@dataclass
class DedupResult:
    rows: list[dict]
    clusters: dict[str, list[str]]                 # cluster_id -> sorted member segment_ids (size >= 1)
    cluster_of: dict[str, str]                     # segment_id -> cluster_id
    edges: list[dict]                              # {a, b, kind, similarity?}
    text_groups: list[dict]                        # {lang, key_sha256, segments}
    stats: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"schema": "itdb.dedup/v1", "stats": self.stats, "edges": self.edges,
                "clusters": {k: v for k, v in self.clusters.items() if len(v) > 1}, "text_groups": self.text_groups}


def normalise_text_key(text: str) -> str:
    t = unicodedata.normalize("NFC", text).casefold()
    return " ".join(t.split())


def _representative(rows_by_seg: dict[str, dict], members: list[str]) -> str:
    def rank(sid: str):
        r = rows_by_seg[sid]
        lab = {"human": 0, "derived": 1, "pseudo": 2}[r["label"]["kind"]]
        return (_DECISION_RANK[r["quality"]["decision"]], lab, 0 if r["label"].get("reviewed") else 1, sid)
    return min(members, key=rank)


def run_dedup(rows: list[dict], audio_root, cfg: DedupConfig | None = None, *, fingerprints: dict | None = None,
              enable_near: bool = True, predither: dict | None = None) -> DedupResult:
    """Cluster ``rows``; returns updated copies with ``grouping.duplicate_cluster_id`` set and, for
    non-representative members of near-duplicate clusters, ``decision >= review`` + ``near_duplicate_review``.

    ``fingerprints`` may supply precomputed ``segment_id -> uint32[]`` arrays (otherwise decoded from
    ``audio_root``)."""
    cfg = cfg or DedupConfig()
    segs = by_segment(rows)
    uf = UnionFind()
    for sid in segs:
        uf.add(sid)
    edges: list[dict] = []

    def edge(a, b, kind, sim=None):
        a, b = sorted((a, b))
        e = {"a": a, "b": b, "kind": kind}
        if sim is not None:
            e["similarity"] = round(float(sim), 6)
        edges.append(e)
        uf.union(a, b)

    # --- exact: identical segment PCM, identical span
    for key_fn, kind in ((lambda r: r["audio"]["segment_pcm_sha256"], "exact_pcm"),
                         (lambda r: (r["audio"]["canonical_pcm_sha256"], r["audio"]["start_sample"],
                                     r["audio"]["num_samples"]), "exact_span")):
        groups: dict = defaultdict(list)
        for sid, r in segs.items():
            groups[key_fn(r)].append(sid)
        for g in groups.values():
            for other in g[1:]:
                edge(g[0], other, kind)
    # --- exact on the PRE-dither audio: the same decoded audio from different containers/records dithers differently
    if predither:
        groups = defaultdict(list)
        for sid, r in segs.items():
            h = predither.get(sid)
            if h:
                groups[(h, r["audio"]["start_sample"], r["audio"]["num_samples"])].append(sid)
        for g in groups.values():
            for other in g[1:]:
                edge(g[0], other, "exact_predither")
    # --- source-time interval overlap within the same canonical PCM
    per_rec: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for sid, r in segs.items():
        a = r["audio"]
        per_rec[a["canonical_pcm_sha256"]].append((a["start_sample"], a["start_sample"] + a["num_samples"], sid))
    for spans in per_rec.values():
        spans.sort()
        for i, (s0, e0, a) in enumerate(spans):
            for s1, e1, b in spans[i + 1:]:
                if s1 >= e0:
                    break
                if min(e0, e1) - s1 > 0 and (s0, e0) != (s1, e1):
                    edge(a, b, "interval")
    exact_edge_count = len(edges)

    # --- near-duplicate audio
    near_pairs: dict[tuple[str, str], dict] = {}
    too_short = 0
    index_stats: dict = {}
    if enable_near:
        # one fingerprint per distinct PCM hash (exact duplicates share it)
        rep_by_hash: dict[str, str] = {}
        for sid, r in segs.items():
            rep_by_hash.setdefault(r["audio"]["segment_pcm_sha256"], sid)
        index = fpm.FingerprintIndex(min_hits=cfg.min_fingerprint_hits, max_posting=cfg.max_fingerprint_posting)
        fps: dict[str, object] = {}
        for h, sid in sorted(rep_by_hash.items()):
            fp = fingerprints[sid] if fingerprints and sid in fingerprints else \
                fpm.fingerprint_pcm(read_segment_pcm(audio_root, segs[sid]))
            fps[sid] = fp
            if len(fp) * fpm.HOP_SEC < cfg.minimum_overlap_sec:
                too_short += 1
                continue
            index.add(sid, fp)
        hash_members: dict[str, list[str]] = defaultdict(list)
        for sid, r in segs.items():
            hash_members[r["audio"]["segment_pcm_sha256"]].append(sid)
        candidates = index.candidate_pairs()
        index_stats = dict(index.stats)
        for a, b in candidates:
            ra, rb = segs[a], segs[b]
            if ra["audio"]["segment_pcm_sha256"] == rb["audio"]["segment_pcm_sha256"]:
                continue
            ratio = ra["audio"]["duration"] / rb["audio"]["duration"]
            if not (cfg.duration_ratio[0] <= ratio <= cfg.duration_ratio[1]):
                continue
            m = fpm.match_fingerprints(fps[a], fps[b])
            if m is None or m.overlap_fraction < cfg.minimum_overlap_fraction or m.overlap_sec < cfg.minimum_overlap_sec:
                continue
            if m.similarity >= cfg.candidate_similarity:
                kind = "near_verified" if m.similarity >= cfg.verified_similarity else "near_candidate"
                near_pairs[(a, b)] = {"kind": kind, "similarity": m.similarity}
        for (a, b), info in sorted(near_pairs.items()):
            # every segment sharing the same PCM as a or b is equally a near duplicate
            for x in hash_members[segs[a]["audio"]["segment_pcm_sha256"]]:
                for y in hash_members[segs[b]["audio"]["segment_pcm_sha256"]]:
                    edge(x, y, info["kind"], info["similarity"])

    # --- clusters
    comps = uf.components()
    clusters: dict[str, list[str]] = {}
    cluster_of: dict[str, str] = {}
    for root, members in comps.items():
        cid = f"dup-{members[0]}"
        clusters[cid] = members
        for m in members:
            cluster_of[m] = cid

    # --- near-dup annotation: all but the representative get review
    near_members: set[str] = set()
    for e in edges:
        if e["kind"].startswith("near_"):
            near_members.update((e["a"], e["b"]))
    flagged: set[str] = set()
    if cfg.near_match_action == "review":
        for cid, members in clusters.items():
            nm = [m for m in members if m in near_members]
            if len(nm) > 1:
                keep = _representative(segs, nm)
                flagged.update(m for m in nm if m != keep)

    # --- text groups (report-only)
    tg: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sid, r in segs.items():
        t = r["text"]["canonical"]
        if len(t) >= cfg.text_min_chars:
            tg[(r["language"]["target_lang"], sha256_text(normalise_text_key(t)))].append(sid)
    text_groups = [{"lang": k[0], "key_sha256": k[1], "segments": v} for k, v in sorted(tg.items()) if len(v) > 1]

    out = []
    for r in sorted(rows, key=lambda r: r["example_id"]):
        r2 = copy.deepcopy(r)
        r2.setdefault("grouping", {})["duplicate_cluster_id"] = cluster_of[r["segment_id"]]
        if r["segment_id"] in flagged:
            q = r2["quality"]
            if _DECISION_RANK[q["decision"]] < _DECISION_RANK["review"]:
                q["decision"] = "review"
            if "near_duplicate_review" not in q["reason_codes"]:
                q["reason_codes"] = sorted(set(q["reason_codes"]) | {"near_duplicate_review"})
        out.append(r2)
    sizes = [len(v) for v in clusters.values()]
    stats = {"segments": len(segs), "clusters": len(clusters), "clusters_gt1": sum(s > 1 for s in sizes),
             "largest_cluster": max(sizes, default=0), "exact_edges": exact_edge_count,
             "near_verified_pairs": sum(1 for v in near_pairs.values() if v["kind"] == "near_verified"),
             "near_candidate_pairs": sum(1 for v in near_pairs.values() if v["kind"] == "near_candidate"),
             "near_flagged_for_review": len(flagged), "too_short_for_near_match": too_short,
             "text_dup_groups": len(text_groups), "thresholds": {
                 "candidate_similarity": cfg.candidate_similarity, "verified_similarity": cfg.verified_similarity,
                 "duration_ratio": list(cfg.duration_ratio), "minimum_overlap_fraction": cfg.minimum_overlap_fraction,
                 "minimum_overlap_sec": cfg.minimum_overlap_sec}, "fingerprint": fpm.FP_PARAMS["version"]}
    if index_stats:
        stats["near_index"] = index_stats
        warn = []
        if index_stats["clips_not_searchable"]:
            warn.append(f"{index_stats['clips_not_searchable']} clip(s) have fewer than {cfg.min_fingerprint_hits} searchable "
                        "fingerprint frames (their keys are shared by too many frames, typical of silence or a steady "
                        "tone): near-duplicate search did not cover them")
        if index_stats["skipped_key_fraction"] > 0.2:
            warn.append(f"{index_stats['skipped_key_fraction']:.0%} of all fingerprint keys were skipped as too common "
                        f"(more than {cfg.max_fingerprint_posting} frames each): near-duplicate search is weakened; "
                        "raise max_fingerprint_posting or check the audio for long silences")
        stats["near_index_warnings"] = warn
    return DedupResult(out, clusters, cluster_of, edges, text_groups, stats)
