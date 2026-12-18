"""CATLOOP tail source-pin and recipe tests."""

import hashlib

import pytest

from datagoblin.catloop.ingest import load_verifier
from datagoblin.hillclimb.lanes import Registry


def test_tail_verifier_fixed_path_and_hash(tmp_path):
    root = tmp_path / "research" / "catloop"
    root.mkdir(parents=True)
    path = root / "tail_gym.py"
    path.write_text("def verify(task, proposal):\n    return {'passed': True}\n", encoding="utf-8")
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_verifier(tmp_path, pin, "tail").verify({}, {})["passed"]
    with pytest.raises(ValueError, match="reviewed SHA-256"):
        load_verifier(tmp_path, "0" * 64, "tail")
    with pytest.raises(ValueError, match="unknown CATLOOP"):
        load_verifier(tmp_path, pin, "../tail_gym.py")


def test_tail_recipes_offline_nonpromoting():
    registry = Registry.load()
    for name in ("catloop_tail_fixture", "catloop_tail_stage", "catloop_tail_import"):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert not recipe.produces
        assert registry.lanes["research_loop"].metric is None
