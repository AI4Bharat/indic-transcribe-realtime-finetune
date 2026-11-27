"""Target-language output rows as a portable delta (used by the adapter-only export of the gated regime).

An adapter-only package that left out the trained rows would silently fall back to the base rows on load. The
package therefore carries, for each of the three full-vocabulary layers, exactly the rows of the target languages;
loading writes them into the single live tensor (both state-dict names of it see the same values).
"""
from __future__ import annotations

from . import registry as R
from .regimes import FULL_VOCAB_LAYERS, FULL_VOCAB_PARAM_PREFIXES, protected_rows


def target_row_index(langs) -> list[int]:
    return protected_rows([R.LANGUAGES.index(l) for l in langs])


def state_names() -> list[str]:
    """Module-path state-dict names of the full-vocabulary tensors, in FULL_VOCAB_LAYERS order."""
    return [pre + n for (attr, names), pre in zip(FULL_VOCAB_LAYERS, FULL_VOCAB_PARAM_PREFIXES) for n in names]


def extract_target_rows(state: dict, langs) -> dict:
    """``{state name: rows of the target languages}`` from a full state dict of torch tensors."""
    import torch
    idx = torch.tensor(target_row_index(langs), dtype=torch.long)
    return {k: state[k].detach().cpu().index_select(0, idx).contiguous() for k in state_names() if k in state}


def write_target_rows(model, rows: dict, langs) -> int:
    """Write the rows back into the model's full layers (never the blank row or another language's rows)."""
    import torch
    idx = torch.tensor(target_row_index(langs), dtype=torch.long)
    want = set(state_names())
    if set(rows) != want:
        raise ValueError(f"target rows must cover exactly {sorted(want)}; got {sorted(rows)}")
    model.reset_inference_language()
    with torch.no_grad():
        for (attr, names), pre in zip(FULL_VOCAB_LAYERS, FULL_VOCAB_PARAM_PREFIXES):
            for n in names:
                p, v = getattr(getattr(model, attr), n), rows[pre + n]
                if v.shape[0] != idx.numel() or v.shape[1:] != p.shape[1:]:
                    raise ValueError(f"{pre + n}: rows of shape {tuple(v.shape)} do not fit {len(langs)} language(s) of {tuple(p.shape)}")
                p.index_copy_(0, idx.to(p.device), v.to(device=p.device, dtype=p.dtype))
    return len(rows)


def alias_problems(state: dict) -> list[str]:
    """The two state-dict names of each full-vocabulary tensor must hold identical values (or only one be present)."""
    import torch
    out = []
    for (attr, names), pre in zip(FULL_VOCAB_LAYERS, FULL_VOCAB_PARAM_PREFIXES):
        for n in names:
            a, b = state.get(f"{attr}.{n}"), state.get(pre + n)
            if a is not None and b is not None and (a.shape != b.shape or not torch.equal(a, b)):
                out.append(f"{attr}.{n} and {pre + n} differ")
            elif (a is None) != (b is None):
                out.append(f"only one of {attr}.{n} / {pre + n} is present")
            elif a is not None and a.shape[0] != R.VOCAB_SIZE + 1:
                out.append(f"{pre + n} has {a.shape[0]} rows, not {R.VOCAB_SIZE + 1} (saved while sliced to one language?)")
    return out
