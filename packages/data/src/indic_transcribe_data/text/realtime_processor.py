"""Text stage of the realtime family: ``itdb.processors.RealtimeTextNormalizer``.

Per row: normalise (``text/realtime.py``), optionally take a user-supplied transliteration for Latin words, then gate.
Anything that would change what was said is never edited: the row is quarantined with a reason code and its text kept.

  digits (any script, any language)            native_residual_digit        write the number as it was spoken
  Latin letters in a non-English row           latin_in_native_target       or supply a transliteration (opt-in)
  symbol that is read aloud                    symbol_needs_verbalisation
  annotation markup  [ ] { } < > ( ) * ⟨ ⟩ ... annotation_markup            (every Ps / Pe bracket)
  ZWJ / ZWNJ the tokenizer cannot represent    text_join_control_unrepresentable
  any <unk> piece after normalisation          tokenizer_unk                 (detail: the code points)
  tokenizer changes the text (NFKC, folding)   tokenizer_roundtrip_failed
  the literal REDACTED placeholder             redacted_token
  more tokens than 80 ms frames                ctc_infeasible                (text.ctc_infeasible: warn -> ctc_infeasible_warn)
  more than text.max_tokens tokens             token_length_exceeded
  nothing left after normalisation             empty_target
  a second normaliser pass still edits         normalizer_not_idempotent     (a normaliser defect; never packed)

Output record fields are the same as ``ScriptAwareNormalizer``'s, so QA, Finalize and the back half are shared.
"""
from __future__ import annotations

import unicodedata

from indic_transcribe_contracts import realtime as rt
from indic_transcribe_contracts.reason_codes import severity
from indic_transcribe_contracts.scripts import script_purity
from indic_transcribe_contracts.tokenizer_lock import tokenizer_gate, tokenizer_hash

from ..records import add_reason
from ..runner.base import NoParams, Processor, ProcessResult, Reject
from ..util import canonical_json, sha256_text
from .checks import primary_script
from .normalize import JOINERS, Op, _space
from indic_transcribe_contracts.policy import BANNED_LITERALS

from .realtime import AMBIGUOUS_APOSTROPHE, REALTIME_NORMALIZER_REVISION, has_latin, normalize_realtime
from .translit import CommandTransliterator, command_provenance_digest, transliteration_problem

_GATES: dict = {}

#: quarantine-severity codes this stage can add (listed in the QA sidecar and the report's "rows to fix" table)
REALTIME_TEXT_CODES = ("latin_in_native_target", "symbol_needs_verbalisation", "annotation_markup",
                       "transliteration_rejected", "ctc_infeasible", "punctuation_in_realtime_target", "empty_target",
                       "redacted_token", "ambiguous_apostrophe", "normalizer_not_idempotent")
_DETAIL = {
    "native_residual_digit": "digit in the target; write the number in words, as it was spoken",
    "latin_in_native_target": "Latin letters in a non-English row; supply a native-script transliteration (docs/data/realtime_text.md)",
    "symbol_needs_verbalisation": "symbol that is read aloud; write it in words",
    "annotation_markup": "annotation markup; remove the tag from the transcript",
    "empty_target": "nothing but punctuation: no words are left after normalisation",
}


def get_gate(path: str):
    if path not in _GATES:
        _GATES[path] = tokenizer_gate(path, "realtime")   # refuses files that differ from the locked SHA-256
    return _GATES[path]


_TRANSLITERATORS: list = []
NOT_IDEMPOTENT = "normalizer_not_idempotent"


def _not_idempotent(nr, lang: str, zw: str) -> str | None:
    """None when normalising ``nr.text`` again changes nothing and records no edit; else what the second pass did."""
    again = normalize_realtime(nr.text, lang, zw)
    if again.text == nr.text and not again.ops:
        return None
    return f"{nr.text!r} -> {again.text!r} ({', '.join(sorted({o.rule for o in again.ops}))})"


class RealtimeTextNormalizer(Processor):
    name = "itdb.processors.RealtimeTextNormalizer"
    kind = "map"
    version = "1"
    Params = NoParams
    config_sections = ("text",)

    def asset_digests(self):
        tl = self.recipe.text.transliteration   # the whole text section is in the key too; listed here to be explicit
        return {"tokenizer_hash": tokenizer_hash("realtime"), "normalizer_revision": REALTIME_NORMALIZER_REVISION,
                "transliteration_version": tl.version or "",
                "transliteration_provenance": command_provenance_digest(tl.command) if tl.command else ""}

    def setup_worker(self):
        self.gate = get_gate(self.recipe.models.tokenizer.path)
        cmd = self.recipe.text.transliteration.command
        self.translit = CommandTransliterator(cmd, self.recipe.text.transliteration.timeout_sec) if cmd else None
        if self.translit is not None:
            _TRANSLITERATORS.append(self.translit)

    def teardown_worker(self):
        t, self.translit = getattr(self, "translit", None), None
        if t is not None:
            if t in _TRANSLITERATORS:
                _TRANSLITERATORS.remove(t)
            t.close()   # raises when the program wrote more lines than it was asked for
            cmd = self.recipe.text.transliteration.command
            self.translit = CommandTransliterator(cmd, self.recipe.text.transliteration.timeout_sec)   # restarted lazily if needed again

    def _ready(self):
        if not hasattr(self, "gate"):
            self.setup_worker()
        return self.gate

    def process(self, rec: dict) -> ProcessResult:
        gate = self._ready()
        lang, raw = rec["lang"], rec["text_raw"]
        soft = self.recipe.run.hard_fail_policy == "quarantine_rows"
        zw = "delete" if self.recipe.text.zwnj == "delete" else "keep"
        nr = normalize_realtime(raw, lang, zw)
        text, ops = nr.text, [o.to_dict() for o in nr.ops]
        new = dict(rec)
        new["quality"] = {"decision": rec["quality"]["decision"], "reason_codes": list(rec["quality"]["reason_codes"])}
        new["notes"] = dict(rec.get("notes", {}))
        origin = None
        # idempotence: a normalised target is a fixed point with no further edits. A row where it is not (a normaliser
        # defect) is quarantined and counted, never packed; the run goes on. The tests treat any such row as a failure.
        unstable = _not_idempotent(nr, lang, zw)
        if unstable:
            add_reason(new, NOT_IDEMPOTENT, f"second normaliser pass: {unstable}")

        # ---- opt-in transliteration of Latin words (user-supplied text only; re-validated below like any target)
        if lang != "en" and has_latin(text):
            supplied, how = rec.get("text_translit"), "manifest_field"
            if supplied is None and self.translit is not None:
                supplied, how = self.translit(rec["item_id"], lang, text), "command"
            if supplied is not None:
                sn = normalize_realtime(supplied, lang, zw)
                problem = transliteration_problem(text, sn.text)
                unstable = None if problem else _not_idempotent(sn, lang, zw)
                if unstable:
                    problem = f"the normalised reply is not a fixed point of the normaliser ({unstable})"
                    add_reason(new, NOT_IDEMPOTENT, f"{how}: {unstable}")
                if problem:
                    add_reason(new, "transliteration_rejected", f"{how}: {problem}")
                else:
                    ops.append(Op("translit", "replace", 0, len(text), text, sn.text, f"transliteration_supplied:{how}").to_dict())
                    ops += [dict(o.to_dict(), step="translit_" + o.step) for o in sn.ops]
                    text, origin = sn.text, how

        if not text:   # only punctuation: keep the (space-collapsed) original so the quarantined row shows what was there
            text = _space(unicodedata.normalize("NFC", raw))[0]
            add_reason(new, "empty_target", _DETAIL["empty_target"])
        if AMBIGUOUS_APOSTROPHE in nr.flags:
            add_reason(new, AMBIGUOUS_APOSTROPHE, "a quotation with more than one word-final apostrophe candidate; remove the quotation marks")
        low = raw.lower()   # banned literals are looked for BEFORE case folding, in any case
        if any(b.lower() in low for b in BANNED_LITERALS if b != "REDACTED"):
            add_reason(new, "banned_token", "banned literal in the raw transcript")
        if rt.has_redacted(raw) or rt.has_redacted(text):   # raw too: English is lower-cased by the normaliser
            add_reason(new, "redacted_token", "the literal REDACTED placeholder: words were removed from this transcript; drop the row")
        for r in rt.check_realtime_text(text, lang).reasons:
            add_reason(new, r, _DETAIL.get(r, ""))

        # ---- tokenizer gate: zero <unk>, exact round trip, joiners, length
        gr = gate.check(text, lang, "native")
        n_tok, n_unk = len(gr.ids), gr.n_unk
        n_join = sum(text.count(j) for j in JOINERS)
        join_blocked = False
        if not gr.ok and n_join:
            stripped = text
            for j in JOINERS:
                stripped = stripped.replace(j, "")
            if gate.check(stripped, lang, "native").ok:   # the joiners are the ONLY problem: quarantine, never alter the target
                join_blocked = True
                add_reason(new, "text_join_control_unrepresentable", "ZWJ/ZWNJ carries meaning this language's tokenizer cannot "
                           "encode (ZWNJ would become a space); original text kept, needs an approved corrected target")
        if not gr.ok and not join_blocked:
            detail = "unk_codepoints=" + ",".join(gate.unk_codepoints(text, lang)) if n_unk else ""
            for r in gr.reasons:
                add_reason(new, r, detail)
        mt = min(self.recipe.text.max_tokens or rt.MAX_TRANSCRIPT_TOKENS, rt.MAX_TRANSCRIPT_TOKENS)   # the trainer drops rows above 1000
        if n_tok > mt:
            add_reason(new, "token_length_exceeded", f"{n_tok} > {mt}")
        dur = (rec.get("audio") or {}).get("duration")
        if dur is not None and gr.ok and rt.ctc_infeasible(gr.ids, dur):
            add_reason(new, "ctc_infeasible" if self.recipe.text.ctc_infeasible == "quarantine" else "ctc_infeasible_warn", f"{n_tok} tokens (plus repeats) > {rt.ctc_frames(dur)} frames in {dur:.2f} s")

        codes = new["quality"]["reason_codes"]
        if not soft:   # abort / quarantine policies: row-level hard fails are rejects, as in the Core/Flex text stage
            hard = [c for c in codes if severity(c) == "hard_fail" and c not in rec["quality"]["reason_codes"]]
            if hard:
                return ProcessResult(None, [Reject(rec["item_id"], self.stage_id, c, new["notes"].get(c, ""), lang,
                                                   rec["source_id"], rec["source_record_id"]) for c in hard])
        script = primary_script(lang)
        trace_ref = "trace-" + sha256_text(rec["item_id"] + canonical_json(ops))[:20]
        target = {"text": text, "quality": "unverified", "derivation": rec["target_derivation"]}
        if origin:
            target["scheme"] = "user_transliteration"
            new["text_origin"] = f"transliterated:{origin}"
        new["text"] = {"raw": raw, "canonical": text, "audit": {"changed": bool(ops)},
                       "normalizer_revision": REALTIME_NORMALIZER_REVISION, "edit_trace_ref": trace_ref,
                       "targets": {"native": target}}
        new["edit_trace"] = {"ref": trace_ref, "profile": f"{lang}-{script}", "ops": ops}
        new["language"] = {"source_lang": lang, "target_lang": lang, "script": script, "bcp47": f"{lang}-{script}"}
        new["text_metrics"] = {"n_tokens": n_tok, "n_unk": n_unk, "script_purity": script_purity(text, (script,)).fraction,
                               "join_controls": n_join, "join_blocked": join_blocked}
        return ProcessResult(new, [])
