# Contract change requests

Requests 1-4 of the front-half list (Sindhi `sd-Deva`, signal/normalisation reason codes, banned literals) were applied in
the contracts package, together with the `flex_*` codes, an integer-or-string `shard_id` in the NeMo row, and the
optional attestation fields `pack_index_sha256`, `artifact_closure_sha256`, `final_json_sha256`, `export_profile`.

Open:
5. Canonical row `quality` has no place for the checks' human-readable detail; it is stored only in the QA sidecar.

Closed (done in this release): the former 6 (a reused BackHalf stage now re-reports its status through `runner/runner.py`; `cli.py` no
longer reads the attestation) and 7 (recipe-relative tokenizer paths; `validate-recipe` runs the tokenizer-lock check).

8. **`text_join_control_unrepresentable`** (severity `quarantine`, done in the contracts package as of this release): ZWJ/ZWNJ the tokenizer cannot
   encode; the front half preserves joiners and quarantines the row with this code.
   `text_join_control_removed` is no longer emitted by the front half.
