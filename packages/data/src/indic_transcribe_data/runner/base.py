"""Processor protocol (WP4 implements this too): map-style stages over records, a source stage, or a reduce stage."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional

from indic_transcribe_contracts.reason_codes import severity
from pydantic import BaseModel, ConfigDict


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class HardFailError(RuntimeError):
    """Raised when a stage produced hard-fail rejects under `run.hard_fail_policy: abort` (CLI exit code 3)."""


@dataclass
class Reject:
    item_id: str
    stage: str
    reason_code: str
    detail: str = ""
    lang: str = ""
    source_id: str = ""
    source_record_id: str = ""

    @property
    def severity(self) -> str:
        return severity(self.reason_code)

    def to_dict(self) -> dict:
        return {"item_id": self.item_id, "stage": self.stage, "reason_code": self.reason_code,
                "severity": self.severity, "detail": self.detail, "lang": self.lang,
                "source_id": self.source_id, "source_record_id": self.source_record_id}


@dataclass
class ProcessResult:
    """``record`` for the usual 1->1 stage; ``records`` for a 1->N expand stage (long-form segmentation).
    Every emitted record needs its own unique, deterministic ``item_id``."""
    record: Optional[dict] = None
    rejects: list[Reject] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)


class Processor:
    """Subclass, set `name`/`version`/`Params`, register under itdb.processors.<Name>.

    kind="source": `source_items()` enumerates item dicts (each has a stable `item_id`).
    kind="map":    `process(item)` is called per upstream record; must be pure given (item, params, recipe, assets).
    kind="reduce": `reduce(records, rejects_by_stage, out_dir)` runs once over all upstream records (e.g. Finalize).
    Randomness must derive from `util.item_seed(seed, stage, item_id)`; never from global state or arrival order.
    """

    name: ClassVar[str] = ""
    version: ClassVar[str] = "1"
    kind: ClassVar[str] = "map"
    Params: ClassVar[type[BaseModel]] = NoParams
    config_sections: ClassVar[tuple[str, ...]] = ()  # recipe sections hashed into the stage key
    output_dir: ClassVar[Optional[str]] = None       # None -> stages/NN_<id>

    def __init__(self, stage_id: str, params: dict[str, Any], recipe, run_dir):
        self.stage_id = stage_id
        self.params = self.Params.model_validate(params)
        self.recipe = recipe
        self.run_dir = run_dir

    def asset_digests(self) -> dict[str, str]:
        return {}

    def setup_worker(self) -> None:  # called once per worker process
        pass

    def teardown_worker(self) -> None:  # called when a worker has processed its last item (may raise to fail the stage)
        pass

    def source_items(self) -> tuple[list[dict], list[Reject]]:
        raise NotImplementedError

    def process(self, item: dict) -> ProcessResult:
        raise NotImplementedError

    def finalize(self, records: list[dict], rejects: list[Reject]) -> tuple[list[dict], list[Reject]]:
        return records, rejects

    def reduce(self, records: list[dict], rejects_by_stage: dict[str, list[dict]], out_dir) -> dict:
        raise NotImplementedError

    def metrics(self, records: list[dict], rejects: list[Reject]) -> dict:
        return {}
