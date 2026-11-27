"""WER / CER with I/D/S counts, multi-reference (OIWER-style) scoring and equal-weight macros.

"OIWER-style" here means: when an utterance has several acceptable references, the utterance is scored
against the reference with the fewest errors (ties: the first). This is an approximation, NOT the OIWER
lattice scorer; the report records ``scorer = "min-over-references"``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .normalize import PROFILE, normalize

SCORER = "min-over-references"


def edit_counts(ref: Sequence, hyp: Sequence) -> tuple[int, int, int, int]:
    """(errors, substitutions, deletions, insertions) via Levenshtein DP with backtrace-free counting."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, S, D, I)
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        ri = ref[i - 1]
        for j in range(1, m + 1):
            c, s, d, ins = prev[j - 1]
            best = (c, s, d, ins) if ri == hyp[j - 1] else (c + 1, s + 1, d, ins)
            c2, s2, d2, i2 = prev[j]
            if c2 + 1 < best[0]:
                best = (c2 + 1, s2, d2 + 1, i2)
            c3, s3, d3, i3 = cur[j - 1]
            if c3 + 1 < best[0]:
                best = (c3 + 1, s3, d3, i3 + 1)
            cur.append(best)
        prev = cur
    c, s, d, ins = prev[m]
    return c, s, d, ins


@dataclass
class Counts:
    """Additive error counts: words and characters."""
    ref_words: int = 0
    w_err: int = 0
    w_sub: int = 0
    w_del: int = 0
    w_ins: int = 0
    ref_chars: int = 0
    c_err: int = 0

    def add(self, o: "Counts") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(o, k))

    @property
    def wer(self) -> float | None:
        return self.w_err / self.ref_words if self.ref_words else None

    @property
    def cer(self) -> float | None:
        return self.c_err / self.ref_chars if self.ref_chars else None

    @classmethod
    def from_dict(cls, d: dict) -> "Counts":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d.update(wer=self.wer, cer=self.cer)
        return d


def count_pair(ref: str, hyp: str) -> Counts:
    rw, hw = ref.split(), hyp.split()
    e, s, d, i = edit_counts(rw, hw)
    ce = edit_counts(list(ref), list(hyp))[0]
    return Counts(len(rw), e, s, d, i, len(ref), ce)


def best_reference(refs: Sequence[str], hyp: str) -> tuple[str, Counts]:
    best = None
    for r in refs:
        c = count_pair(r, hyp)
        if best is None or (c.w_err, c.c_err) < (best[1].w_err, best[1].c_err):
            best = (r, c)
    return best


def score_row(row: dict) -> dict:
    """Add raw/normalised counts to a result row (``reference``, optional ``references`` alternates,
    ``hypothesis``, ``lang``, ``mode``). Returns the row (mutated) with ``raw`` and ``norm`` count dicts."""
    lang, mode = row.get("lang"), row.get("mode", "native")
    refs = [row["reference"]] + [r for r in row.get("references", []) if r != row["reference"]]
    hyp = row.get("hypothesis", "")
    _, raw = best_reference([" ".join(r.split()) for r in refs], " ".join(hyp.split()))
    nrefs = [normalize(r, lang, mode) for r in refs]
    nhyp = normalize(hyp, lang, mode)
    nref, norm = best_reference(nrefs, nhyp)
    row["raw"], row["norm"] = raw.as_dict(), norm.as_dict()   # plain dicts: rows stay JSON-serialisable
    row["normalized_reference"], row["normalized_hypothesis"] = nref, nhyp
    return row


def aggregate(rows: Sequence[dict]) -> dict:
    """Cell (lang, mode) corpus-level WER/CER (sum errors / sum reference words), then unweighted means.

    Never concatenates utterances across cells. ``macro`` = mean over cells with a defined WER;
    cells whose references contain no words are listed in ``undefined_cells``.
    """
    cells: dict[tuple[str, str], dict[str, Counts]] = {}
    n_utt: dict[tuple[str, str], int] = {}
    dur: dict[tuple[str, str], float] = {}
    for r in rows:
        k = (r["lang"], r.get("mode", "native"))
        c = cells.setdefault(k, {"raw": Counts(), "norm": Counts()})
        c["raw"].add(Counts.from_dict(r["raw"]))
        c["norm"].add(Counts.from_dict(r["norm"]))
        n_utt[k] = n_utt.get(k, 0) + 1
        dur[k] = dur.get(k, 0.0) + float(r.get("duration") or 0.0)
    out_cells, undefined = {}, []
    for (l, m), c in sorted(cells.items()):
        out_cells[f"{l}|{m}"] = {"lang": l, "mode": m, "n_utterances": n_utt[(l, m)],
                                 "duration_sec": dur[(l, m)], "raw": c["raw"].as_dict(), "norm": c["norm"].as_dict()}
        if c["norm"].ref_words == 0:
            undefined.append(f"{l}|{m}")

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    def view(group):
        groups: dict[str, list] = {}
        for cell in out_cells.values():
            groups.setdefault(cell[group], []).append(cell)
        return {g: {"raw_wer": mean(c["raw"]["wer"] for c in cs), "norm_wer": mean(c["norm"]["wer"] for c in cs),
                    "raw_cer": mean(c["raw"]["cer"] for c in cs), "norm_cer": mean(c["norm"]["cer"] for c in cs),
                    "n_cells": len(cs)} for g, cs in sorted(groups.items())}

    cl = list(out_cells.values())
    micro = {"raw": Counts(), "norm": Counts()}
    for c in cells.values():
        micro["raw"].add(c["raw"])
        micro["norm"].add(c["norm"])
    return {
        "profile": PROFILE, "scorer": SCORER, "cells": out_cells, "per_language": view("lang"),
        "per_mode": view("mode"), "undefined_cells": undefined,
        "macro": {"definition": "unweighted mean over (language, mode) cells; each cell = corpus-level "
                                "errors / reference words",
                  "n_cells": len(cl), "raw_wer": mean(c["raw"]["wer"] for c in cl),
                  "norm_wer": mean(c["norm"]["wer"] for c in cl), "raw_cer": mean(c["raw"]["cer"] for c in cl),
                  "norm_cer": mean(c["norm"]["cer"] for c in cl)},
        "micro": {"raw": micro["raw"].as_dict(), "norm": micro["norm"].as_dict(),
                  "note": "pooled over all utterances; reported for reference only, never used for selection"},
    }
