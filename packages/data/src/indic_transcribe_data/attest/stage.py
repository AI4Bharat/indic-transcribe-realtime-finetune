"""``itdb.processors.BackHalf``: dedup, split, mix, pack, read-back, report and attestation as the last pipeline stage.

Reads the ``final/`` directory of the preceding Finalize stage (refuses a front half that ended in HAS_HARD_FAILS) and writes
``<run_dir>/backhalf/`` (layout: docs/data/back_half.md). The stage status is ``OK`` for a PASS attestation, else the attestation
status (``FAIL`` | ``UNVERIFIED``) so that ``itdb run`` can map it to an exit code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from ..runner.base import HardFailError, Processor
from .final import FinalError
from ..split import SplitConfig
from .pipeline import run_backhalf


class BackHalfParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    registry: Optional[str] = None          # split registry path: keep it between runs so splits stay frozen
    near_dedup: bool = True
    formats: list[Literal["flat", "nemo_tar", "shar"]] = ["flat", "nemo_tar", "shar"]
    lhotse_readback: bool = False
    tokenizer_dir: Optional[str] = None     # default: models.tokenizer.path
    export_profile: Literal["internal", "public"] = "internal"   # public fails closed without redistribution + registered licence
    license_registry: Optional[str] = None
    budgets: dict[str, float] = {}          # per reason-code budget overrides for the gate
    # e.g. {train: 0.7, dev: 0.15, test: 0.15}; default 0.96/0.02/0.02. Changing it after a PASS build needs `resplit: true`
    split_ratios: Optional[dict[str, float]] = None
    resplit: bool = False                   # discard the frozen split registry when split_ratios differ from the ones it was written with
    nemo_python: Optional[str] = None       # NeMo 3.x interpreter for the required NeMo-tar read-back (default $ITDB_NEMO_PYTHON)


class BackHalf(Processor):
    name = "itdb.processors.BackHalf"
    kind = "reduce"
    version = "1"
    Params = BackHalfParams
    config_sections = ("models",)
    output_dir = "backhalf"

    def asset_digests(self):
        from indic_transcribe_contracts.tokenizer_lock import tokenizer_hash
        return {"tokenizer_hash": tokenizer_hash(self.recipe.models.tokenizer.model),
                "params": json.dumps(self.params.model_dump(mode="json"), sort_keys=True),
                "budget_profile": self.recipe.qa.budgets.profile,
                # the NeMo-tar read-back interpreter decides VERIFIED vs UNVERIFIED, so it is part of the stage key
                "nemo_python": self.params.nemo_python or os.environ.get("ITDB_NEMO_PYTHON") or ""}

    def reduce(self, records, rejects_by_stage, out_dir):
        p = self.params
        try:
            s = self._run(p, out_dir)
        except FinalError as e:
            raise HardFailError(str(e)) from None
        return {**s, "status": "OK" if s["status"] == "PASS" else s["status"], "attestation": s["status"]}

    def _run(self, p, out_dir):
        model = self.recipe.models.tokenizer.model
        formats = tuple(p.formats)
        if model == "realtime" and "formats" not in p.model_fields_set:
            formats = ("flat", "nemo_tar")   # the realtime family trains from NeMo tarred shards; SHAR is not emitted
        s = run_backhalf(self.run_dir, out_dir, model=model, registry_path=p.registry,
                         tokenizer_dir=p.tokenizer_dir or self.recipe.models.tokenizer.path, near_dedup=p.near_dedup,
                         formats=formats, lhotse_readback=p.lhotse_readback, export_profile=p.export_profile,
                         license_registry=p.license_registry, budgets={**self.recipe.qa.gate_budgets(), **p.budgets} or None, nemo_python=p.nemo_python,
                         split_cfg=SplitConfig(ratios=dict(p.split_ratios)) if p.split_ratios else None, resplit=p.resplit)
        return s
