import pytest

pytestmark = [pytest.mark.nemo, pytest.mark.gpu]


@pytest.mark.skip(reason="GPU: Core and Flex adapter smokes -> .nemo export -> clean-process reload -> exact decode parity")
def test_smoke_export_reload_parity():
    ...


@pytest.mark.skip(reason="GPU: validation callback val_macro_wer over <lang>-<mode> loaders selects the checkpoint")
def test_macro_selection_callback_in_training():
    ...


@pytest.mark.skip(reason="real 24 GB GPU: Core + Flex adapter smokes with >= 10% peak-memory headroom gate the 24 GB claim")
def test_24gb_headroom():
    ...
