"""Source-hash gate: the overlay re-states or wraps a handful of stock NeMo functions, so it is only valid where
those functions have exactly the source it was compared against. A version string cannot tell (NeMo built from
source keeps one version string across commits), so the gate hashes the source text itself.

``ACCEPTED`` maps each watched function to the sha256 values of its source in the NeMo builds on which decode
parity with the training fork was measured. No NeMo code is copied here; only hashes.
"""
import hashlib
import importlib
import inspect

#: (module, qualified name): stock functions whose bodies are re-stated, replaced or wrapped by this package
WATCHED = (
    ("nemo.collections.asr.modules.rnnt", "RNNTJoint.forward"),
    ("nemo.collections.asr.modules.rnnt", "RNNTJoint.joint_after_projection"),
    ("nemo.collections.asr.modules.conv_asr", "ConvASRDecoder.forward"),
    ("nemo.collections.asr.parts.submodules.rnnt_decoding", "RNNTBPEDecoding.__init__"),
    ("nemo.collections.asr.parts.submodules.ctc_decoding", "CTCBPEDecoding.__init__"),
    ("nemo.collections.asr.data.audio_to_text_lhotse_prompt_index", "LhotseSpeechToTextBpeDatasetWithPromptIndex.__getitem__"),
    ("nemo.collections.asr.metrics.wer", "WER.update"),
    ("nemo.collections.asr.parts.mixins.mixins", "PromptStreamingMixin._apply_prompt_to_encoded"),
    ("nemo.collections.asr.parts.mixins.mixins", "PromptStreamingMixin.set_inference_prompt"),
    ("nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt", "EncDecHybridRNNTCTCBPEModelWithPrompt.initialize_prompt_feature"),
    ("nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt", "EncDecHybridRNNTCTCBPEModelWithPrompt.training_step"),
    ("nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt", "EncDecHybridRNNTCTCBPEModelWithPrompt.validation_pass"),
)

#: filled from NeMo 3.0.0 (PyPI wheel) and NeMo 3.1.0 (source build at commit 2639d4bef); see PROVENANCE.md
ACCEPTED = {
    "nemo.collections.asr.modules.rnnt:RNNTJoint.forward": (
        "afba9fbda6428fa7d0ca5d0cab77a9a5d17944a00db562d2643c6557a18b8c25",
    ),
    "nemo.collections.asr.modules.rnnt:RNNTJoint.joint_after_projection": (
        "ff62dd2301d482b35677e3f16615564ab98b21e8a7e6c4e9ccfe184cee809647",
    ),
    "nemo.collections.asr.modules.conv_asr:ConvASRDecoder.forward": (
        "e0577efdecfa0d88a3eb0a0cf95fa90f48d6910a93b90b66946db86da9b307b2",
    ),
    "nemo.collections.asr.parts.submodules.rnnt_decoding:RNNTBPEDecoding.__init__": (
        "95c9f2566095ba2ee224a21c994ed11d248457766240ca32873e8efb84cff9c6",
    ),
    "nemo.collections.asr.parts.submodules.ctc_decoding:CTCBPEDecoding.__init__": (
        "feff01c68ea4d681cf6f375c9bf5596cbd81f7ba617001d4e6a86760b4cdb44c",
    ),
    "nemo.collections.asr.data.audio_to_text_lhotse_prompt_index:LhotseSpeechToTextBpeDatasetWithPromptIndex.__getitem__": (
        "46fb21baff7c8088f9eea2129d5856dfcef443cbf996900fae2854eb5b7da5a8",
    ),
    "nemo.collections.asr.metrics.wer:WER.update": (
        "9fd32b7cd15c7a49d07ba1260703e60c82f30f46e7aaf28b5bc7037315c3acd0",
    ),
    "nemo.collections.asr.parts.mixins.mixins:PromptStreamingMixin._apply_prompt_to_encoded": (
        "f7b0dfda2fb5e435c7e0c468b1381fca822a0be2c16bfeea59aef8147ff25cc2",
    ),
    "nemo.collections.asr.parts.mixins.mixins:PromptStreamingMixin.set_inference_prompt": (
        "3f6c6cd0d7a6aefda4de57bf6ff15af07b8958ebecd633a1b9c63e5a3568a939",
    ),
    "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt:EncDecHybridRNNTCTCBPEModelWithPrompt.initialize_prompt_feature": (
        "1725c2c5709d51bb0ee1927dc47768f2136a37a240a484ef0d2e890904b0f1c1",
    ),
    "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt:EncDecHybridRNNTCTCBPEModelWithPrompt.training_step": (
        "eb6b7b20a860611a2d2b21f989c052cf77d6728ef37cf09b6bb0a66e5ec6583b",
    ),
    "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt:EncDecHybridRNNTCTCBPEModelWithPrompt.validation_pass": (
        "05d91cd1b1102d63a50cbd9b2bd4fc73228abba6e72228ec12e2d67efc12c0ee",
    ),
}


def _resolve(module: str, qualname: str):
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return inspect.unwrap(obj)


def source_hashes() -> dict:
    """sha256 of the current source text of every watched function (call BEFORE the overlay patches anything)."""
    out = {}
    for module, qualname in WATCHED:
        key = f"{module}:{qualname}"
        try:
            out[key] = hashlib.sha256(inspect.getsource(_resolve(module, qualname)).encode("utf-8")).hexdigest()
        except Exception as e:  # noqa: BLE001  (missing function or no source: reported as a mismatch)
            out[key] = f"unavailable: {type(e).__name__}"
    return out


def mismatches(found: dict, accepted: dict = None) -> list:
    accepted = ACCEPTED if accepted is None else accepted
    return [k for k, h in found.items() if h not in accepted.get(k, ())]
