from pathlib import Path

from datagoblin.hillclimb.lanes import Registry, render_argv


def test_slt_pilot_stays_offline_and_non_promoting(tmp_path: Path, monkeypatch) -> None:
    registry = Registry.load()
    recipe = registry.recipes["slt_finite_pilot"]
    assert registry.lanes_using(recipe.name) == ["research_loop"]
    assert registry.lanes["research_loop"].metric is None
    assert recipe.tier == "offline"
    assert recipe.produces == {}
    assert recipe.params == {}
    assert recipe.mkdir_out
    checkout = tmp_path / "LoopedTransformers"
    marker = checkout / "experiments/slt_pattern_engineering/pilot.mjs"
    marker.parent.mkdir(parents=True)
    marker.write_text("// fixture marker", encoding="utf-8")
    monkeypatch.setenv("DATAGOBLIN_LOOPED_TRANSFORMERS", str(checkout))
    assert registry.resolve_roots(tmp_path / "DataGoblin")["looped_transformers"] == checkout
    out = tmp_path / "out"
    argv = render_argv(recipe, {}, {"looped_transformers": str(checkout), "out": str(out)})
    assert argv[0] == "node"
    assert Path(argv[1]) == marker
    assert argv[2] == "--out"
    assert Path(argv[3]) == out / "slt.json"
