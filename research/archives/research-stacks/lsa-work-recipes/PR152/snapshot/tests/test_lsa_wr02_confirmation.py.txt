import pytest

from datagoblin.training_gym import lsa_wr02_confirmation as c
from datagoblin.training_gym import lsa_wr02 as wr


def test_sign_and_holm():
    assert c.sign_p([1.0] * 8) == 1 / 256
    assert c.sign_p([1.0] * 4 + [0.0] * 4) == 1 / 16
    assert c.sign_p([0.0] * 8) == 1
    assert c.holm({"a": .01, "b": .02, "c": .5}) == {"a": .03, "b": .04, "c": .5}


def test_confirmation_panels():
    p = c.panels()
    assert set(p) == {"P1", "P2"}
    assert not c.ids(p["P1"]) & c.ids(p["P2"])
    for data in p.values():
        assert {key: len(rows) for key, rows in data.items()} == {"ood": 256, "dev": 256, "train": 256}
        assert len(c.ids(data)) == 768


def test_forecast_and_commitments(tmp_path):
    p = c.prepare("belief", "P1", tmp_path / "a")
    q = c.prepare("horn", "P2", tmp_path / "b")
    assert p["panel_commitments"] == q["panel_commitments"]
    assert p["seed_count"] == 8 and len(p["forecast_keys"]) == 60
    for sub, req in (("a", p), ("b", q)):
        host = wr.read(tmp_path / sub / "host.json")
        frozen = wr.read(tmp_path / sub / "frozen.json")
        assert wr.digest(host) == req["host_sha256"]
        assert wr.digest(req) == frozen["request_sha256"]
        assert frozen["forecast_source"] == "pilot_sign_calibrated"
        assert not frozen["mock"]
        wr.validate_forecast(req, frozen["forecast"])
    with pytest.raises(ValueError):
        c.prepare("xor", "P1", tmp_path / "invalid")
