from types import SimpleNamespace

from indic_transcribe_data.attest.stage import BackHalf, BackHalfParams


def _digests(monkeypatch, env=None, **params):
    if env is None:
        monkeypatch.delenv("ITDB_NEMO_PYTHON", raising=False)
    else:
        monkeypatch.setenv("ITDB_NEMO_PYTHON", env)
    recipe = SimpleNamespace(models=SimpleNamespace(tokenizer=SimpleNamespace(model="core")),
                             qa=SimpleNamespace(budgets=SimpleNamespace(profile="default")))
    bh = BackHalf.__new__(BackHalf)
    bh.recipe, bh.params = recipe, BackHalfParams(**params)
    return bh.asset_digests()


def test_nemo_interpreter_is_part_of_the_stage_key(monkeypatch):
    none = _digests(monkeypatch)
    env_a = _digests(monkeypatch, env="/opt/a/python")
    env_b = _digests(monkeypatch, env="/opt/b/python")
    assert len({str(none), str(env_a), str(env_b)}) == 3      # setting / changing $ITDB_NEMO_PYTHON invalidates the cache
    assert _digests(monkeypatch, env="/opt/a/python") == env_a
    assert _digests(monkeypatch, nemo_python="/opt/c/python") != none
