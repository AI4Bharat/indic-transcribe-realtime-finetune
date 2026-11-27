import pytest

from indic_transcribe_finetune.config.resolve import load_config
from indic_transcribe_finetune.errors import ConfigError
from indic_transcribe_finetune.models.freezing import apply_regime


class P:
    def __init__(self, n):
        self.n, self.requires_grad = n, True

    def numel(self):
        return self.n


def tiny():
    return [("encoder.l0.w", P(600)), ("encoder_decoder_proj.w", P(10)), ("transf_decoder.l0.w", P(300)),
            ("log_softmax.mlp.w", P(90)), ("transf_decoder.l0.adapter_layer.0.w", P(1))]


def regime(name):
    return load_config("core", name, "quickstart_80gb").regime


def test_decoder_only_and_report():
    ps = tiny()
    r = apply_regime(ps, regime("decoder_only"))
    assert r.trainable == 391 and r.total == 1001
    d = dict(ps)
    assert not d["encoder.l0.w"].requires_grad and d["transf_decoder.l0.w"].requires_grad
    assert "decoder_only" in r.text()


def test_encoder_frozen_optional_pattern_absent_ok():
    r = apply_regime(tiny(), regime("encoder_frozen"))
    assert r.pattern_matches[r"^transf_encoder\."]["tensors"] == 0 and r.trainable == 401


def test_full_ft():
    assert apply_regime(tiny(), regime("full_ft")).fraction == 1.0


def test_adapter_regime_with_and_without_adapters():
    ps = [("encoder.w", P(10000)), ("x.adapter_layer.0.w", P(20))]
    assert apply_regime(ps, regime("adapter_linear")).trainable == 20
    with pytest.raises(ConfigError, match="matched zero"):
        apply_regime([("encoder.w", P(10))], regime("adapter_linear"))


def test_zero_match_error():
    with pytest.raises(ConfigError, match="zero parameters"):
        apply_regime([("encoder.w", P(10))], regime("decoder_only"))


def test_fraction_out_of_range():
    ps = [("transf_decoder.w", P(1)), ("log_softmax.w", P(1)), ("encoder.w", P(1000))]
    with pytest.raises(ConfigError, match="outside expected"):
        apply_regime(ps, regime("decoder_only"))
