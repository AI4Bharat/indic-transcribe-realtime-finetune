"""Cross-split leakage checks (run after splitting, and again by the attestation).

Hard (training must not start): same segment / identical PCM / overlapping source span / recording /
speaker / document across splits, and clusters joined by exact or interval edges that span splits.
Review: near-duplicate audio clusters and long identical texts that span splits.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..dedup.cluster import normalise_text_key
from ..pack.common import by_segment, document_key, sha256_text, speaker_key

EXACT_KINDS = {"exact_pcm", "exact_span", "interval"}


@dataclass
class LeakageReport:
    violations: list[dict] = field(default_factory=list)
    checked_segments: int = 0

    @property
    def hard(self) -> list[dict]:
        return [v for v in self.violations if v["severity"] == "hard_fail"]

    @property
    def exact_cross_split(self) -> list[dict]:
        return [v for v in self.hard if v["code"] == "exact_cross_split_duplicate"]

    def to_json(self) -> dict:
        return {"schema": "itdb.leakage/v1", "checked_segments": self.checked_segments,
                "hard": len(self.hard), "review": len(self.violations) - len(self.hard),
                "violations": self.violations}


def _add(rep, code, sev, kind, key, splits, segs):
    rep.violations.append({"code": code, "severity": sev, "kind": kind, "key": key,
                           "splits": sorted(splits), "segments": sorted(segs)[:20]})


def check_leakage(rows: list[dict], edges: list[dict] | None = None, *, text_min_chars: int = 20) -> LeakageReport:
    """Rows with decision quarantine/fail are out of scope (they never reach a training manifest)."""
    live = [r for r in rows if r["quality"]["decision"] in ("pass", "warn", "review")]
    segs = by_segment(live)
    rep = LeakageReport(checked_segments=len(segs))
    split = {sid: r["grouping"]["split"] for sid, r in segs.items()}

    # the same segment in two splits (a row-level inconsistency)
    row_splits: dict[str, set] = defaultdict(set)
    for r in live:
        row_splits[r["segment_id"]].add(r["grouping"]["split"])
    for sid, s in row_splits.items():
        if len(s) > 1:
            _add(rep, "parent_split_leakage", "hard_fail", "segment_id", sid, s, [sid])

    def group(keyfn, code, kind, sev="hard_fail"):
        g: dict = defaultdict(list)
        for sid, r in segs.items():
            k = keyfn(r)
            if k is not None:
                g[k].append(sid)
        for k, sids in sorted(g.items(), key=lambda kv: str(kv[0])):
            sp = {split[s] for s in sids}
            if len(sp) > 1:
                _add(rep, code, sev, kind, k if isinstance(k, str) else "|".join(map(str, k)), sp, sids)

    group(lambda r: r["audio"]["segment_pcm_sha256"], "exact_cross_split_duplicate", "segment_pcm")
    group(lambda r: r["recording_id"], "recording_split_leakage", "recording")
    group(speaker_key, "speaker_split_leakage", "speaker")
    group(document_key, "parent_split_leakage", "document")

    # same canonical PCM with overlapping sample spans across splits
    per_rec: dict[str, list] = defaultdict(list)
    for sid, r in segs.items():
        a = r["audio"]
        per_rec[a["canonical_pcm_sha256"]].append((a["start_sample"], a["start_sample"] + a["num_samples"], sid))
    for h, spans in sorted(per_rec.items()):
        spans.sort()
        for i, (s0, e0, a) in enumerate(spans):
            for s1, e1, b in spans[i + 1:]:
                if s1 >= e0:
                    break
                if split[a] != split[b]:
                    _add(rep, "exact_cross_split_duplicate", "hard_fail", "source_span", h, {split[a], split[b]}, [a, b])

    # duplicate clusters spanning splits: exact/interval edges are hard, near are review
    if edges is not None:
        exact_pairs = {(e["a"], e["b"]) for e in edges if e["kind"] in EXACT_KINDS}
        near_pairs = {(e["a"], e["b"]) for e in edges if e["kind"].startswith("near_")}
        for (a, b) in sorted(exact_pairs):
            if a in split and b in split and split[a] != split[b]:
                _add(rep, "exact_cross_split_duplicate", "hard_fail", "dedup_edge", f"{a}~{b}", {split[a], split[b]}, [a, b])
        for (a, b) in sorted(near_pairs):
            if a in split and b in split and split[a] != split[b]:
                _add(rep, "near_duplicate_review", "review", "near_audio", f"{a}~{b}", {split[a], split[b]}, [a, b])
    else:
        group(lambda r: r.get("grouping", {}).get("duplicate_cluster_id"), "near_duplicate_review",
              "duplicate_cluster", sev="review")

    # long identical texts across splits (review only: legitimate for different speakers)
    tg: dict = defaultdict(list)
    for sid, r in segs.items():
        t = r["text"]["canonical"]
        if len(t) >= text_min_chars:
            tg[(r["language"]["target_lang"], sha256_text(normalise_text_key(t)))].append(sid)
    for k, sids in sorted(tg.items()):
        sp = {split[s] for s in sids}
        if len(sp) > 1:
            _add(rep, "near_duplicate_review", "review", "text", k[1], sp, sids)
    # keep only one violation per (code, kind, key)
    seen, uniq = set(), []
    for v in rep.violations:
        k = (v["code"], v["kind"], v["key"])
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    rep.violations = uniq
    return rep
