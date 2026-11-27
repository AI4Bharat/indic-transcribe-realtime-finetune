"""indic_transcribe_rt_shim: make Indic-Transcribe Realtime (.nemo) load, decode and train on STOCK NeMo.

Usage:  import indic_transcribe_rt_shim   # (idempotent; installs on import)
        model = nemo.collections.asr.models.ASRModel.restore_from("indic_transcribe_rt.nemo")

Several methods here re-state stock NeMo method bodies (see PROVENANCE.md), so the overlay is only valid on NeMo
builds where those functions have the source it was compared against. ``install()`` checks sha256 hashes of that
source (not the version string) and raises on a mismatch unless ``INDIC_TRANSCRIBE_RT_SHIM_ALLOW_UNTESTED=1`` is set
(or ``install(allow_untested=True)`` is called first). Import this package BEFORE building any NeMo model.

The shim swaps subclasses in under the STOCK dotted paths (nemo.collections.asr.modules.RNNTDecoder,
RNNTJoint, ConvASRDecoder and the prompt model class), so configs / `target`s in the .nemo and in
re-saved checkpoints are unchanged and remain loadable by the fork.
"""
import os

import nemo
import nemo.collections.asr.models as _models
import nemo.collections.asr.modules as _mods
import nemo.collections.asr.modules.conv_asr as _conv
import nemo.collections.asr.modules.rnnt as _rnnt
from nemo.collections.asr.models import hybrid_rnnt_ctc_bpe_models_prompt as _pm
from nemo.collections.asr.data import audio_to_text_lhotse_prompt_index as _ds

__version__ = "0.1.0"
#: NeMo builds on which decode parity with the training fork was measured (the gate itself is by source hash)
TESTED_NEMO = ("3.0.0", "3.1.0")
_INSTALLED = False


def check_nemo_source(allow_untested: bool = False) -> list:
    """Compare the source of the stock functions this overlay re-states against the builds it was verified on.
    Returns the mismatching function names; raises on any mismatch unless allowed."""
    from . import _srchash
    bad = _srchash.mismatches(_srchash.source_hashes())
    if bad and not (allow_untested or os.environ.get("INDIC_TRANSCRIBE_RT_SHIM_ALLOW_UNTESTED") == "1"):
        raise RuntimeError(
            f"indic_transcribe_rt_shim: NeMo {nemo.__version__} is not a build this overlay was verified on "
            f"(verified: {', '.join(TESTED_NEMO)}). The source of {len(bad)} stock function(s) it re-states differs: "
            f"{', '.join(k.split(':')[1] for k in bad)}. Decoding or training could be wrong without any error. "
            "Install a verified NeMo (pip install 'nemo_toolkit[asr]==3.0.0'), or set "
            "INDIC_TRANSCRIBE_RT_SHIM_ALLOW_UNTESTED=1 to proceed at your own risk."
        )
    return bad


def is_installed() -> bool:
    return _INSTALLED


def install(allow_untested: bool = False):
    global _INSTALLED
    if _INSTALLED:
        return
    check_nemo_source(allow_untested)       # must run before anything is patched
    from . import _modules, _joint_forward, _wer, _mixin, _dataset, _model  # noqa: F401

    for cls, stock_mod, name in (
        (_modules.RNNTDecoderMS, _rnnt, "RNNTDecoder"),
        (_modules.RNNTJointMS, _rnnt, "RNNTJoint"),
        (_modules.ConvASRDecoderMS, _conv, "ConvASRDecoder"),
    ):
        cls.__module__ = stock_mod.__name__
        cls.__name__ = cls.__qualname__ = name
        setattr(stock_mod, name, cls)
        setattr(_mods, name, cls)
    _wer.install()
    _mixin.install()
    _dataset.LhotseSpeechToTextBpeDatasetWithPromptIndexMS.__name__ = "LhotseSpeechToTextBpeDatasetWithPromptIndex"
    _ds.LhotseSpeechToTextBpeDatasetWithPromptIndex = _dataset.LhotseSpeechToTextBpeDatasetWithPromptIndexMS
    _pm.LhotseSpeechToTextBpeDatasetWithPromptIndex = _dataset.LhotseSpeechToTextBpeDatasetWithPromptIndexMS
    _pm.EncDecHybridRNNTCTCBPEModelWithPrompt = _model.EncDecHybridRNNTCTCBPEModelWithPrompt
    # the package-level name too: `from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModelWithPrompt`
    # must not hand out the stock class, which builds a model that ignores the multisoftmax config
    _models.EncDecHybridRNNTCTCBPEModelWithPrompt = _model.EncDecHybridRNNTCTCBPEModelWithPrompt
    _INSTALLED = True


install()
