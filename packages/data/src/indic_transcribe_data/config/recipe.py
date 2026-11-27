"""Strict YAML recipe parsing: pydantic models with extra=forbid and no type coercion, duplicate-key detection,
`_target_` resolved only through the static registry (D-24)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from indic_transcribe_contracts import languages_for, policy
from indic_transcribe_contracts.languages import LANGUAGES

from ..util import canonical_json, sha256_json

SCHEMA_VERSION = "itdb.pipeline/v1"


class RecipeError(ValueError):
    """Any recipe problem: syntax, unknown key, wrong type, unknown/forbidden `_target_`."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# --------------------------------------------------------------------------- sections
class RunCfg(Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
    seed: int = 1729
    work_dir: Optional[str] = None
    code_revision: Optional[str] = None   # optional LABEL mixed into the computed build revision; never replaces it
    # True (default): every source audio file is fully sha256-hashed into the ingest stage key. False: key uses
    # size + mtime + a sampled hash only (fast, for huge trusted mirrors); the audio stage still re-verifies the full hash.
    verify_sources: bool = True
    # quarantine_rows (default): row-level TEXT hard-fails (native_residual_digit, banned_token, tokenizer_unk, ...) quarantine the
    # row with its reason and the run continues; structural failures (undecodable/missing audio, duplicate ids) still abort.
    # abort: any hard fail aborts the run (exit 3).  quarantine: record every hard-fail item in rejects.parquet and continue
    # (status HAS_HARD_FAILS; the back half refuses).
    hard_fail_policy: Literal["quarantine_rows", "abort", "quarantine"] = "quarantine_rows"
    chunk_size: int = Field(default=16, ge=1, le=100000)
    part_rows: int = Field(default=5000, ge=1)


class TokenizerCfg(Strict):
    # `path` is optional: omitted, the tokenizer is taken from the model (fetched from the Hub and extracted from the
    # released .nemo, cached); `$INDIC_TRANSCRIBE_TOKENIZER_DIR/<model>` still overrides when set. Shorthand:
    # `models: {tokenizer: core}`.
    path: Optional[str] = None
    model: Literal["core", "flex", "realtime"]
    require_zero_unk: Literal[True] = True


class VadCfg(Strict):
    # D-21 names Silero; the T1 default is webrtcvad (BSD-3-Clause, no torch) with an energy fallback. See LICENSES.
    backend: Literal["webrtcvad", "energy"] = "webrtcvad"
    aggressiveness: int = Field(default=2, ge=0, le=3)


class ModelsCfg(Strict):
    tokenizer: TokenizerCfg
    vad: VadCfg = VadCfg()


class SourceCfg(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,63}$")
    input_type: Literal["short_transcribed", "long_form"] = "short_transcribed"   # long_form: whole recording + full transcript (needs a LongformExpand stage)
    format: Literal["jsonl", "csv", "tsv", "kaldi", "hf_folder"]
    path: str                              # manifest file, or the Kaldi / HF folder
    audio_root: Optional[str] = None       # defaults to the manifest directory; audio must resolve below it
    language: str
    script: Optional[str] = None           # defaults to the language's primary script (Latn for romanized)
    mode: Literal["native", "itn", "romanized"] = "native"
    license_id: str = Field(min_length=1)
    redistribution_allowed: bool = False
    target_derivation: Literal["human", "imported_verified"] = "human"
    code_switch_allowlist: bool = False    # D-8 `source_allowlist`: Latin runs in native text are intentional
    columns: dict[str, str] = Field(default_factory=dict)  # canonical name -> column in this manifest

    @field_validator("language")
    @classmethod
    def _lang(cls, v):
        if v not in LANGUAGES:
            raise ValueError(f"unknown language code {v!r}")
        return v

    @field_validator("columns")
    @classmethod
    def _cols(cls, v):
        ok = {"id", "audio", "text", "lang", "mode", "itn", "romanized", "speaker", "document", "duration", "transliterated"}
        bad = set(v) - ok
        if bad:
            raise ValueError(f"unknown column keys {sorted(bad)}; allowed {sorted(ok)}")
        return v


class AudioCfg(Strict):
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    codec: Literal["flac"] = "flac"
    sample_format: Literal["s16"] = "s16"
    resampler: Literal["soxr_vhq"] = "soxr_vhq"
    dither: Literal["tpdf_on_float_to_s16"] = "tpdf_on_float_to_s16"
    normalize_loudness: Literal[False] = False
    # reject_multichannel | select_or_safe_downmix | explicit_channel (uses channel_index) | mean_downmix
    channel_policy: Literal["reject_multichannel", "select_or_safe_downmix", "explicit_channel", "mean_downmix"] = "select_or_safe_downmix"
    channel_index: Optional[int] = Field(default=None, ge=0)
    mean_downmix_min_corr: float = 0.98
    antiphase_corr: float = -0.8
    min_source_sample_rate: int = 8000
    max_source_sample_rate: int = 192000
    max_duration_gap_sec: float = 0.25     # container-vs-decoded duration gap: max(0.25 s, 1 %)
    max_duration_gap_fraction: float = 0.01

    @model_validator(mode="after")
    def _chk(self):
        if self.channel_policy == "explicit_channel" and self.channel_index is None:
            raise ValueError("channel_policy explicit_channel requires channel_index")
        return self


class TransliterationCfg(Strict):
    """Realtime only, opt-in. argv of a user program that rewrites Latin words of a non-English row in the language's own
    script (JSON lines in, JSON lines out: see text/translit.py). Nothing is bundled. The manifest column `transliterated`
    needs no setting here."""
    command: Optional[list[str]] = Field(default=None, min_length=1)
    # REQUIRED with a command: your own label for the transliterator (program, modules, model files, tables). It is part
    # of the text stage's cache key and recorded in the attestation. Change it whenever the transliterator changes:
    # nothing else reliably notices (the provenance digest hashes only the argv and the files named in it).
    version: Optional[str] = Field(default=None, min_length=1)
    timeout_sec: float = Field(default=60.0, gt=0)   # per reply; a program that does not answer in time fails the stage

    @model_validator(mode="after")
    def _version_with_command(self):
        if self.command is not None and self.version is None:
            raise ValueError("text.transliteration.version is required with text.transliteration.command: a label you change "
                             "whenever the transliterator changes (program, modules, model or table files). It keys the "
                             "text stage's cache and is recorded in the attestation; nothing else detects such a change")
        if self.command is None and self.version is not None:
            raise ValueError("text.transliteration.version is set but text.transliteration.command is not")
        return self


class SurvivalCfg(Strict):
    """Realtime only. The build FAILS when more than `max_quarantine_fraction` of a language's rows are quarantined: what is
    left is then a biased slice of the corpus (rows without numbers, names or English words). Languages with fewer than
    `min_rows` rows are recorded but not judged. Both values are written into the attestation."""
    max_quarantine_fraction: float = Field(default=0.20, ge=0.0, le=1.0)
    min_rows: int = Field(default=20, ge=1)


class TextCfg(Strict):
    unicode_form: Literal["NFC"] = "NFC"
    record_operations: Literal[True] = True
    require_idempotence: Literal[True] = True
    rupee_policy: Literal["review", "reject"] = "review"
    max_tokens: Optional[int] = Field(default=None, ge=1)
    # realtime only. ZWNJ is not representable (the tokenizer turns it into a space). quarantine (default): keep the text,
    # quarantine the row. delete: remove the ZWNJ (traced, counted in the attestation).
    zwnj: Literal["quarantine", "delete"] = "quarantine"
    # realtime only. A row with more tokens than 80 ms frames has an infinite CTC loss. quarantine (default) | warn (the row is
    # packed with ctc_infeasible_warn; counted in the attestation).
    ctc_infeasible: Literal["quarantine", "warn"] = "quarantine"
    transliteration: TransliterationCfg = Field(default_factory=lambda: TransliterationCfg())
    survival: SurvivalCfg = Field(default_factory=lambda: SurvivalCfg())


class QADecisionsCfg(Strict):
    """Which uncalibrated signal measurements may carry a data DECISION (warn/review/quarantine).

    Every flag name below is an entry of ``qa.checks.PROPOSED_CODES``. A flag NOT listed in ``enabled`` is advisory only:
    recorded in the sidecar / ``advisory_flags`` and counted toward warning budgets, never a reason code, never a decision.
    The default is empty: thresholds are uncalibrated (D-4, D-21), and VAD-derived flags (speech_ratio_*, boundary_silence_*,
    rms_active_*) must be audited per language/domain before being enabled. Enablement is explicit and versioned: a reason code
    appearing in a newer contracts package never promotes anything by itself. Changing this block changes the QA hash.
    """
    version: Literal["1"] = "1"
    enabled: list[str] = Field(default_factory=list)

    @field_validator("enabled")
    @classmethod
    def _known(cls, v):
        from ..qa.checks import PROPOSED_CODES
        bad = sorted(set(v) - set(PROPOSED_CODES))
        if bad:
            raise ValueError(f"qa.decisions.enabled has unknown flag(s) {bad}; known: {sorted(PROPOSED_CODES)}")
        if len(set(v)) != len(v):
            raise ValueError("qa.decisions.enabled has duplicates")
        return sorted(v)


# Warning budgets: fraction of a (lang|mode|source) stratum that may carry each warning bucket before the gate FAILs.
# `default` = values verified on 290 real, clean benchmark clips (6 Indic languages + Indian English; see README "Verified on real
# data"): real benchmark audio is telephony/clipped-heavy, so the old tight values failed clean data. `strict` = the original
# tight budgets, for curated studio-quality corpora. Explicit `qa.warning_budgets` entries override either profile per key.
DEFAULT_WARNING_BUDGETS = {"audio_quality_any": 0.70, "clipping": 0.35, "low_snr": 0.25, "low_speech_ratio": 0.10,
                           "boundary_silence": 0.15, "text_rate": 0.10, "script_purity": 0.06}
STRICT_WARNING_BUDGETS = {"audio_quality_any": 0.15, "clipping": 0.01, "low_snr": 0.15, "low_speech_ratio": 0.02,
                          "boundary_silence": 0.02, "text_rate": 0.02, "script_purity": 0.02}
# Back-half gate budget (fraction of training rows with the warn code) that differs between the profiles.
STRICT_GATE_BUDGETS = {"hard_clipping_warn": 0.01}


class QABudgetsCfg(Strict):
    profile: Literal["default", "strict"] = "default"


class QACfg(Strict):
    profile: str = "clean"
    # D-3
    hard_clip_amplitude: float = policy.CLIPPING["hard_clip_amplitude"]
    near_clip_amplitude: float = policy.CLIPPING["near_clip_amplitude"]
    clip_warn_fraction: float = policy.CLIPPING["warn_fraction"]
    clip_quarantine_fraction: float = policy.CLIPPING["quarantine_fraction"]
    clip_fail_run_samples: int = policy.CLIPPING["fail_run_samples"]
    clip_fail_frame_fraction: float = policy.CLIPPING["fail_affected_frame_fraction"]
    # D-5
    warn_outside_ideal_duration: bool = False
    # signal advisories (Q defaults)
    peak_warn_hi_dbfs: float = -0.1
    peak_warn_lo_dbfs: float = -25.0
    peak_bad_lo_dbfs: float = -40.0
    rms_active_warn: tuple[float, float] = (-35.0, -12.0)
    rms_active_bad: tuple[float, float] = (-45.0, -6.0)
    lufs_warn: tuple[float, float] = (-32.0, -14.0)
    lufs_bad: tuple[float, float] = (-40.0, -9.0)
    dc_warn: float = 0.01
    dc_bad: float = 0.03
    speech_ratio_warn: float = 0.50
    speech_ratio_bad: float = 0.15
    silence_edge_warn_sec: float = 0.8
    silence_edge_bad_sec: float = 2.0
    snr_warn_db: float = 8.0
    bandwidth_warn_hz: float = 5500.0
    # D-14 (warn / review bands; never reject)
    rate_gc_native_warn: tuple[float, float] = (2.0, 18.0)
    rate_gc_native_review: tuple[float, float] = (0.5, 28.0)
    rate_gc_other_warn: tuple[float, float] = (3.0, 25.0)
    rate_gc_other_review: tuple[float, float] = (0.8, 35.0)
    rate_wps_warn: tuple[float, float] = (0.5, 4.5)
    rate_wps_review: tuple[float, float] = (0.15, 7.0)
    rate_tps_warn: tuple[float, float] = (1.0, 12.0)
    rate_tps_review: tuple[float, float] = (0.25, 18.0)
    # warning budgets per stratum (Q); health score is advisory (D-15)
    budgets: QABudgetsCfg = Field(default_factory=lambda: QABudgetsCfg())
    warning_budgets: dict[str, float] = Field(default_factory=dict)   # per-key overrides of the profile
    health_display_reference: float = 85.0
    decisions: "QADecisionsCfg" = Field(default_factory=lambda: QADecisionsCfg())

    def effective_warning_budgets(self) -> dict[str, float]:
        base = STRICT_WARNING_BUDGETS if self.budgets.profile == "strict" else DEFAULT_WARNING_BUDGETS
        return {**base, **self.warning_budgets}

    def gate_budgets(self) -> dict[str, float]:
        """Back-half gate overrides implied by the profile (explicit BackHalf `budgets:` still win)."""
        return dict(STRICT_GATE_BUDGETS) if self.budgets.profile == "strict" else {}


class ProcessorSpec(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    target: str
    params: dict[str, Any] = Field(default_factory=dict)


class Recipe(Strict):
    schema_version: Literal["itdb.pipeline/v1"]
    run: RunCfg
    models: ModelsCfg
    sources: list[SourceCfg] = Field(min_length=1)
    audio: AudioCfg = AudioCfg()
    text: TextCfg = TextCfg()
    qa: QACfg = QACfg()
    processors: list[ProcessorSpec] = Field(min_length=1)
    processors_to_run: Optional[list[str]] = None   # [first, last] stage ids, SDP-style

    @model_validator(mode="after")
    def _consistency(self):
        ids = [p.id for p in self.processors]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate processor id")
        sids = [s.id for s in self.sources]
        if len(set(sids)) != len(sids):
            raise ValueError("duplicate source id")
        model = self.models.tokenizer.model
        for s in self.sources:
            if s.language not in languages_for(model):
                raise ValueError(f"source {s.id}: language {s.language!r} not supported by model {model!r}")
            if model == "core" and s.mode != "native":
                raise ValueError(f"source {s.id}: core model is native-only (mode {s.mode!r})")
            if model == "realtime" and s.mode != "native":
                raise ValueError(f"source {s.id}: realtime model is native-only (mode {s.mode!r})")
            if model == "realtime" and s.code_switch_allowlist:
                raise ValueError(f"source {s.id}: code_switch_allowlist does not exist for realtime (the model writes "
                                 "English-origin words in the native script; supply a transliteration instead)")
        if model == "realtime":
            from ..text.realtime import revision_problem
            problem = revision_problem()
            if problem:
                raise ValueError(problem)
        if model == "realtime" and self.text.max_tokens is not None and self.text.max_tokens > 1000:
            raise ValueError("text.max_tokens cannot exceed 1000 for realtime: the training dataset drops longer rows silently")
        rt_stage, aed_stage = "itdb.processors.RealtimeTextNormalizer", "itdb.processors.ScriptAwareNormalizer"
        targets = [p.target for p in self.processors]
        if model == "realtime" and aed_stage in targets:
            raise ValueError(f"realtime recipes use {rt_stage} as the text stage, not {aed_stage}")
        if model != "realtime":
            if rt_stage in targets:
                raise ValueError(f"{rt_stage} is the text stage of the realtime family only (model is {model!r})")
            if self.text.transliteration.command is not None:
                raise ValueError("text.transliteration applies to the realtime family only")
            if self.text.zwnj != "quarantine" or self.text.ctc_infeasible != "quarantine":
                raise ValueError("text.zwnj and text.ctc_infeasible apply to the realtime family only")
        for p in self.processors:
            if model == "realtime" and p.target == "itdb.processors.BackHalf" and "shar" in (p.params.get("formats") or []):
                raise ValueError("realtime packs are NeMo tarred + flat manifests (formats: [flat, nemo_tar]); SHAR is not emitted")
        if self.processors_to_run is not None:
            if len(self.processors_to_run) != 2 or any(x not in ids for x in self.processors_to_run):
                raise ValueError("processors_to_run must be [first_id, last_id] of declared processors")
            if ids.index(self.processors_to_run[0]) > ids.index(self.processors_to_run[1]):
                raise ValueError("processors_to_run is reversed")
        return self

    def canonical(self) -> dict:
        return self.model_dump(mode="json")

    def recipe_hash(self) -> str:
        return sha256_json(self.canonical())


# --------------------------------------------------------------------------- loading
class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for k, _ in node.value:
        key = loader.construct_object(k, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", k.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
# YAML 1.1 would turn `no`, `on`, `off`, `y` ... into booleans and `0o17`/`1_000` into ints: keep only true/false.
_UniqueKeyLoader.yaml_implicit_resolvers = {
    k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_UniqueKeyLoader.add_implicit_resolver("tag:yaml.org,2002:bool", __import__("re").compile(r"^(?:true|false)$"), list("tf"))


def _split_processors(doc: dict) -> dict:
    """SDP-style flat entries: {id, _target_, <params...>} -> {id, target, params}."""
    procs = doc.get("processors")
    if not isinstance(procs, list):
        return doc
    out = []
    for p in procs:
        if not isinstance(p, dict):
            out.append(p)
            continue
        p = dict(p)
        spec = {"id": p.pop("id", None), "target": p.pop("_target_", None), "params": p}
        out.append({k: v for k, v in spec.items() if v is not None or k == "params"})
    return {**doc, "processors": out}


def parse_recipe(text: str, base_dir: str | Path | None = None) -> Recipe:
    try:
        doc = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as e:
        raise RecipeError(f"YAML error: {e}") from None
    if not isinstance(doc, dict):
        raise RecipeError("recipe must be a mapping")
    models = doc.get("models")
    if isinstance(models, dict) and isinstance(models.get("tokenizer"), str):   # `tokenizer: core|flex` shorthand
        models["tokenizer"] = {"model": models["tokenizer"]}
    if base_dir is not None:   # tokenizer path relative to the recipe file (absolute paths and ~ are kept)
        tk = (doc.get("models") or {}).get("tokenizer") if isinstance(doc.get("models"), dict) else None
        if isinstance(tk, dict) and isinstance(tk.get("path"), str):
            tp = Path(tk["path"]).expanduser()
            tk["path"] = str(tp if tp.is_absolute() else (Path(base_dir) / tp).resolve())
    try:
        rec = Recipe.model_validate(_split_processors(doc))
    except ValidationError as e:
        raise RecipeError(_fmt(e)) from None
    _validate_targets(rec)
    if rec.models.tokenizer.path is None:   # resolve from the model: env override, cache, or fetch + extract the .nemo
        rec = _resolve_tokenizer(rec)
    return rec


def _resolve_tokenizer(rec: Recipe) -> Recipe:
    from indic_transcribe_contracts.hub import ModelFetchError, tokenizer_dir_for
    try:
        d = tokenizer_dir_for(rec.models.tokenizer.model)
    except ModelFetchError as e:
        raise RecipeError(f"models.tokenizer ({rec.models.tokenizer.model}): {e}") from None
    tk = rec.models.tokenizer.model_copy(update={"path": str(d)})
    return rec.model_copy(update={"models": rec.models.model_copy(update={"tokenizer": tk})})


def _validate_targets(rec: Recipe) -> None:
    from .registry import TargetError, resolve_processor as resolve_target

    for p in rec.processors:
        try:
            cls = resolve_target(p.target)
        except TargetError as e:
            raise RecipeError(f"processor {p.id!r}: unregistered_target: {e}") from None
        try:
            cls.Params.model_validate(p.params)
        except ValidationError as e:
            raise RecipeError(f"processor {p.id!r} params: {_fmt(e)}") from None


def _fmt(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors())


def load_recipe(path: str | Path) -> Recipe:
    path = Path(path)
    return parse_recipe(path.read_text(encoding="utf-8"), base_dir=path.resolve().parent)
