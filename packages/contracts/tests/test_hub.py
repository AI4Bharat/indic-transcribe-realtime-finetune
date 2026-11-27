"""Model fetch + embedded-tokenizer extraction. Hub calls are faked: no network."""
import io
import json
import tarfile

import pytest

from indic_transcribe_contracts import hub, tokenizer_lock as tl


class GatedRepoError(Exception):
    pass


class RepositoryNotFoundError(Exception):
    pass


class LocalTokenNotFoundError(Exception):
    pass


class ConnectionError_(OSError):
    pass


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A fake 'released' .nemo with a matching pin; the verification-marker cache goes to tmp."""
    monkeypatch.setenv("INDIC_TRANSCRIBE_CACHE", str(tmp_path / "cache"))
    nemo = tmp_path / "fake.nemo"
    spl, multi = b"SPL-bytes", b"MULTI-bytes"
    cfg = {"tokenizer": {"langs": {"spl_tokens": {"model_path": "nemo:aaaaaaaaaaaaaaaa_spl.model"},
                                   "multilingual": {"model_path": "nemo:bbbbbbbbbbbbbbbb_multi.model"}}}}
    with tarfile.open(nemo, "w") as tf:
        for name, data in (("model_config.yaml", json.dumps(cfg).encode()), ("aaaaaaaaaaaaaaaa_spl.model", spl),
                           ("bbbbbbbbbbbbbbbb_multi.model", multi)):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    pin = dict(hub.MODEL_PINS["core"], sha256=hub.sha256_file(nemo), size=nemo.stat().st_size)
    monkeypatch.setitem(hub.MODEL_PINS, "core", pin)
    import hashlib
    monkeypatch.setitem(tl.NEMO_TOKENIZER_SHA256, "core", {tl.SPL_FILE: hashlib.sha256(spl).hexdigest(),
                                                           tl.MULTI_FILE: hashlib.sha256(multi).hexdigest()})
    return nemo


def test_parse_model_spec():
    assert hub.parse_model_spec("core") == "core" and hub.parse_model_spec("flex") == "flex"
    assert hub.parse_model_spec("hf:bodhan-ai/indic-transcribe-flex") == "flex"
    assert hub.parse_model_spec("/models/x.nemo") is None
    with pytest.raises(hub.ModelFetchError, match="unsupported Hub model"):
        hub.parse_model_spec("hf:someone/else")


def test_fetch_ok_verifies_sha_and_passes_pinned_revision(pinned):
    calls = []

    def dl(**kw):
        calls.append(kw)
        return str(pinned)
    p = hub.fetch_model("core", cache_dir="/c", downloader=dl, token_getter=lambda: "t")
    assert p == pinned and calls[0]["revision"] == hub.MODEL_PINS["core"]["revision"]
    assert calls[0]["filename"] == "nemo/indic_transcribe_core.nemo" and calls[0]["cache_dir"] == "/c"


def test_fetch_checksum_mismatch(pinned, monkeypatch):
    monkeypatch.setitem(hub.MODEL_PINS, "core", dict(hub.MODEL_PINS["core"], sha256="0" * 64))
    with pytest.raises(hub.ModelFetchError, match="sha256 mismatch") as e:
        hub.fetch_model("core", downloader=lambda **k: str(pinned), token_getter=lambda: "t")
    assert e.value.kind == "checksum"


def test_custom_revision_skips_pin_check(pinned, monkeypatch):
    monkeypatch.setitem(hub.MODEL_PINS, "core", dict(hub.MODEL_PINS["core"], sha256="0" * 64))
    assert hub.fetch_model("core", revision="main", downloader=lambda **k: str(pinned), token_getter=lambda: "t") == pinned


@pytest.mark.parametrize("exc,token,kind,frag", [
    (GatedRepoError("403 gated"), "t", "licence", "accept the licence"),
    (GatedRepoError("gated, no token"), None, "login", "huggingface-cli login"),
    (LocalTokenNotFoundError("Token is required"), None, "login", "huggingface-cli login"),
    (RepositoryNotFoundError("404 not found"), None, "not_found", "not logged in"),
    (ConnectionError_("dns"), "t", "network", "network"),
])
def test_fetch_errors_are_actionable(exc, token, kind, frag):
    def dl(**kw):
        raise exc
    with pytest.raises(hub.ModelFetchError) as e:
        hub.fetch_model("flex", downloader=dl, token_getter=lambda: token)
    assert e.value.kind == kind and frag.lower() in str(e.value).lower()


def test_resolve_model_passthrough_and_fetch(pinned, monkeypatch):
    assert hub.resolve_model("/x/y.nemo") == "/x/y.nemo" and hub.resolve_model(None) is None
    monkeypatch.setattr(hub, "_default_downloader", lambda **k: str(pinned))
    monkeypatch.setattr(hub, "_default_token", lambda: "t")
    assert hub.resolve_model("core") == str(pinned) == hub.resolve_model("hf:bodhan-ai/indic-transcribe-core")


def test_extract_tokenizer_accepts_nemo_embedded_variant(pinned, tmp_path):
    d = hub.extract_tokenizer(pinned, "core", tmp_path / "tok")
    assert (d / tl.SPL_FILE).read_bytes() == b"SPL-bytes" and not tl.verify_tokenizer_dir(d, "core")


def test_extract_tokenizer_rejects_unknown_files(pinned, tmp_path, monkeypatch):
    monkeypatch.setitem(tl.NEMO_TOKENIZER_SHA256, "core", {})
    with pytest.raises(hub.ModelFetchError, match="does not match the core lock"):
        hub.extract_tokenizer(pinned, "core", tmp_path / "tok")


def test_tokenizer_dir_for_precedence(pinned, tmp_path, monkeypatch):
    assert hub.tokenizer_dir_for("core", explicit=tmp_path) == tmp_path
    env = tmp_path / "env" / "core"
    env.mkdir(parents=True)
    (env / tl.SPL_FILE).write_bytes(b"x")
    monkeypatch.setenv("INDIC_TRANSCRIBE_TOKENIZER_DIR", str(tmp_path / "env"))
    assert hub.tokenizer_dir_for("core") == env
    monkeypatch.delenv("INDIC_TRANSCRIBE_TOKENIZER_DIR")
    d = hub.tokenizer_dir_for("core", fetcher=lambda fam, cache_dir=None: pinned)
    assert (d / tl.MULTI_FILE).is_file()
    # second call is served from the cache without fetching
    assert hub.tokenizer_dir_for("core", fetcher=lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched"))) == d


def test_verify_tokenizer_dir_still_rejects_garbage(tmp_path):
    (tmp_path / tl.SPL_FILE).write_bytes(b"nope")
    (tmp_path / tl.MULTI_FILE).write_bytes(b"nope")
    assert len(tl.verify_tokenizer_dir(tmp_path, "flex")) == 2


def test_nemo_table_in_contracts_matches_lock_shape():
    assert set(tl.NEMO_TOKENIZER_SHA256) == {"core", "flex"}
    for fam, files in tl.NEMO_TOKENIZER_SHA256.items():
        assert set(files) == {tl.SPL_FILE, tl.MULTI_FILE} and all(len(v) == 64 for v in files.values())
