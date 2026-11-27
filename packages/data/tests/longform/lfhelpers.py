import numpy as np

BASE_HI = ["आज मौसम बहुत अच्छा है।", "मैं कल सुबह बाजार जाऊंगा और सब्जी लाऊंगा।", "यह किताब बहुत दिलचस्प है और सबको पसंद आएगी।",
           "हमारे गांव में एक बड़ा तालाब है जहां बच्चे खेलते हैं।", "सरकार ने नई योजना की घोषणा की है जिससे किसानों को लाभ होगा।",
           "वह रोज शाम को अपने दोस्तों के साथ टहलने जाता है।"] * 8
SRC = {"source_id": "src-test", "license_id": "CC-BY-4.0", "redistribution_allowed": True}



def make_processor(emissions, vocab, *, lang="hi", **cfg):
    from indic_transcribe_data.longform import (AlignerInfo, AlignerRegistry, CTCSegmentationAligner, LongformConfig,
                                                 LongformProcessor)
    from indic_transcribe_data.longform import synthetic as syn
    info = AlignerInfo("ref-ctc", "ctc_segmentation", "sha256:" + "0" * 64, "Apache-2.0", "uncalibrated-v0", frozenset({lang}))
    reg = AlignerRegistry()
    reg.register(CTCSegmentationAligner(info, syn.emission_fn_from(emissions), vocab=vocab))
    return LongformProcessor(reg, "ref-ctc", LongformConfig(**cfg))


def run(proc, transcript, emissions, lang="hi", rid="rec1", **extra):
    from indic_transcribe_data.longform import synthetic as syn
    rec = {"recording_id": rid, "language": lang, "transcript": transcript, "audio": syn.audio_for(emissions), "source": SRC, **extra}
    return list(proc.process([rec]))
