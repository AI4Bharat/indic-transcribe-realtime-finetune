"""Stage 3: ScriptAwareNormalizer. NFC + profile rules with edit trace, content gates, tokenizer gate."""
from __future__ import annotations

from functools import lru_cache

from indic_transcribe_contracts import TokenizerGate

from ..records import add_reason
from ..runner.base import NoParams, Processor, ProcessResult, Reject
from ..util import canonical_json, sha256_file, sha256_json, sha256_text
from .checks import arabic_fraction, check_target, row_script
from .normalize import JOINERS, NORMALIZER_REVISION, normalize_text
from ..config.recipe import Recipe

_GATES: dict = {}


def _join_code() -> str:
    """Dedicated code when the registry has `text_join_control_unrepresentable` (quarantine; requested in
    docs/data/contracts_requests.md); until then the registered quarantine code `script_purity_quarantine` with an explicit detail
    (same precedent as Arabic-script Sindhi)."""
    from indic_transcribe_contracts.reason_codes import REASON_CODES
    c = "text_join_control_unrepresentable"
    return c if c in REASON_CODES and REASON_CODES[c]["severity"] in ("quarantine", "review") else "script_purity_quarantine"


JOIN_QUARANTINE_CODE = _join_code()

# Row-level text hard-fails. Under the default `run.hard_fail_policy: quarantine_rows` these quarantine the ROW (decision `fail`,
# written to quarantine.parquet with the original text and the reason) instead of aborting the run; `abort` keeps the old behaviour.
ROW_TEXT_HARD = ("unexpected_control_chars", "banned_token", "native_residual_digit")
ROW_TEXT_CODES = ROW_TEXT_HARD + ("tokenizer_unk", "tokenizer_roundtrip_failed", "token_length_exceeded")
_ROW_DETAIL = {"native_residual_digit": "digit in a native-script target; core/native mode needs numbers written as words",
               "banned_token": "banned literal in the target (placeholder/noise tag)",
               "unexpected_control_chars": "control character in the target"}


def get_gate(path: str, model: str) -> TokenizerGate:
    k = (path, model)
    if k not in _GATES:
        _GATES[k] = TokenizerGate(path, model)   # refuses files that differ from the locked SHA-256 (tokenizer_mismatch)
    return _GATES[k]


def unk_chars(gate: TokenizerGate, text: str) -> list[str]:
    bad = []
    for ch in sorted(set(text)):
        if ch.isspace():
            continue
        ids = gate.encode(ch)
        if any(i - gate.spl_size == gate.multi_unk for i in ids):
            bad.append(f"U+{ord(ch):04X}")
    return bad


class ScriptAwareNormalizer(Processor):
    name = "itdb.processors.ScriptAwareNormalizer"
    kind = "map"
    version = "3"   # 3: row-level text hard-fails quarantine rows by default; 2: ZWJ/ZWNJ preserved; unrepresentable joiners quarantine the row
    Params = NoParams
    config_sections = ("text",)

    def asset_digests(self):
        from indic_transcribe_contracts.tokenizer_lock import tokenizer_hash
        t = self.recipe.models.tokenizer
        return {"tokenizer_hash": tokenizer_hash(t.model), "normalizer_revision": NORMALIZER_REVISION}

    def setup_worker(self):
        t = self.recipe.models.tokenizer
        self.gate = get_gate(t.path, t.model)

    def _gate(self):
        if not hasattr(self, "gate"):
            self.setup_worker()
        return self.gate

    def process(self, rec: dict) -> ProcessResult:
        gate = self._gate()
        lang, mode, raw = rec["lang"], rec["mode"], rec["text_raw"]
        rej = lambda code, detail: ProcessResult(None, [Reject(rec["item_id"], self.stage_id, code, detail, lang,
                                                              rec["source_id"], rec["source_record_id"])])
        script = row_script(lang, mode)
        sd_arabic = False
        if lang == "sd" and mode != "romanized" and arabic_fraction(raw) >= 0.5:
            script, sd_arabic = "Arab", True
        nr = normalize_text(raw, lang, script, rupee_policy=self.recipe.text.rupee_policy)
        again = normalize_text(nr.text, lang, script, rupee_policy=self.recipe.text.rupee_policy)
        if again.text != nr.text:   # idempotence is a hard invariant of the normaliser
            raise AssertionError(f"normaliser not idempotent for {rec['item_id']}")
        text = nr.text
        reasons, info = check_target(text, lang, mode, code_switch_allowed=rec.get("code_switch", False))
        if sd_arabic:
            reasons = [r for r in reasons if not r.startswith("script_purity") and r != "unexpected_script_run"]
        # `hard_fail_policy: quarantine_rows` (default): row-level text problems quarantine the row (original text kept,
        # reason code + detail recorded, listed in the QA report); the run continues. `abort` / `quarantine` keep the old rejects.
        soft = self.recipe.run.hard_fail_policy == "quarantine_rows"
        hard = [r for r in reasons if r in (("empty_target", "not_nfc") if soft else ROW_TEXT_HARD + ("empty_target", "not_nfc"))]
        if hard:
            return ProcessResult(None, [Reject(rec["item_id"], self.stage_id, r, "", lang, rec["source_id"],
                                               rec["source_record_id"]) for r in hard])
        new = dict(rec)
        row_hard = [r for r in reasons if r in ROW_TEXT_HARD]
        reasons = [r for r in reasons if r not in ROW_TEXT_HARD]
        for r in row_hard:
            add_reason(new, r, _ROW_DETAIL.get(r, ""))
        if sd_arabic:
            add_reason(new, "script_purity_quarantine",
                       "sd_arabic_unsupported_by_tokenizer: Arabic-script Sindhi encodes to <unk>; Devanagari Sindhi is the supported orthography")
        for r in reasons:
            add_reason(new, r)
        if "rupee_sign" in nr.flags:
            if self.recipe.text.rupee_policy == "review":
                add_reason(new, "rupee_sign_review", "rupee_sign removed and flagged for review")
        n_tok, n_unk = 0, 0
        n_join = sum(text.count(j) for j in JOINERS)
        join_blocked = False
        if not sd_arabic:
            gr = gate.check(text, lang, mode)
            n_tok, n_unk = len(gr.ids), gr.n_unk
            if not gr.ok and n_join:
                stripped = text
                for j in JOINERS:
                    stripped = stripped.replace(j, "")
                if gate.check(stripped, lang, mode).ok:   # the joiners are the ONLY problem: quarantine, never alter the target
                    join_blocked = True
                    add_reason(new, JOIN_QUARANTINE_CODE, "join_control_unrepresentable_by_tokenizer: ZWJ/ZWNJ carries meaning the "
                               "tokenizer cannot encode; original text kept, needs an approved corrected target")
            if not gr.ok and not join_blocked:
                detail = ""
                if "tokenizer_unk" in gr.reasons:
                    detail = "unk_codepoints=" + ",".join(unk_chars(gate, text))
                if not soft or not set(gr.reasons) <= set(ROW_TEXT_CODES):
                    return ProcessResult(None, [Reject(rec["item_id"], self.stage_id, r, detail, lang, rec["source_id"],
                                                       rec["source_record_id"]) for r in gr.reasons])
                for r in gr.reasons:
                    add_reason(new, r, detail)
            mt = self.recipe.text.max_tokens
            if mt is not None and n_tok > mt:
                if not soft:
                    return rej("token_length_exceeded", f"{n_tok} > {mt}")
                add_reason(new, "token_length_exceeded", f"{n_tok} > {mt}")
        ops = [o.to_dict() for o in nr.ops]
        trace_ref = "trace-" + sha256_text(rec["item_id"] + canonical_json(ops))[:20]
        new["text"] = {"raw": raw, "canonical": text,
                       "audit": {"changed": bool(nr.ops)},
                       "normalizer_revision": NORMALIZER_REVISION, "edit_trace_ref": trace_ref,
                       "targets": {mode: {"text": text, "quality": "unverified", "derivation": rec["target_derivation"]}}}
        new["edit_trace"] = {"ref": trace_ref, "profile": f"{lang}-{script}", "ops": ops}
        new["language"] = {"source_lang": lang, "target_lang": lang, "script": script, "bcp47": f"{lang}-{script}"}
        new["text_metrics"] = {"n_tokens": n_tok, "n_unk": n_unk, "script_purity": info.get("script_purity", 1.0),
                               "join_controls": n_join, "join_blocked": join_blocked}
        return ProcessResult(new, [])
