# FAQ

**Can I fine-tune on a 24 GB GPU?** The `quickstart_24gb` adapter preset is designed for it, but the claim
is *unverified* until the Core and Flex adapter smokes pass on a real 24 GB card with >= 10 % headroom.

**Core or Flex?** Core if you only need native-script output. Flex if you need ITN or romanized output too;
then your training data must keep all three modes ([flex modes](flex_modes.md)).

**Can I add a new language or tokens?** Not in v1. Tokenizer extension is v1.1; the existing vocabulary and
IDs must not change. Prefer the existing tokenizer when `<unk>` rate is zero.

**Why does `certify` return `insufficient_evidence`?** By design: small cells, an interval that straddles the
margin, no silence rows, or a gate nobody evaluated never count as a pass.

**Which split do I evaluate on?** Your held-out pack, with the ruler stated in `--ruler-status`. TEST splits
are scoring-only: nothing is selected, tuned or gated on them. Report full-suite numbers, not one subset.

**Is the normalised WER comparable to the published numbers?** Only if the same normaliser was used.
Report raw alongside normalised; this normaliser is documented in [evaluation](evaluation.md).

**Does it need the internet?** Only to fetch the model. Everything else works offline; exports never embed
credentials, and `itf scan` checks for them.

**LoRA, SLERP, EMA, pseudo-labels?** Not in v1.

**Where do the licence texts come from?** The package ships both texts verbatim (`licenses/` inside `itf`: the Indic Open Model
License and the NVIDIA CC-BY-4.0 text), and `itf export` copies them into every export by default. `--license-dir` overrides that; texts that
are not byte-identical to the approved ones leave the export UNVERIFIED. The model weights are not part of this repository. Counsel approval
is required before publication; nothing here is legal advice.
