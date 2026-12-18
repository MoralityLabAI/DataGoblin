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


def test_slt02_recipes_cannot_promote() -> None:
    registry = Registry.load()
    for name in ("slt_pointer_stages", "slt_pointer_mala", "slt_continuous_control", "slt_llc_reference"):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert recipe.params == {}
        assert recipe.mkdir_out


def test_slt03_recipes_cannot_promote() -> None:
    registry = Registry.load()
    for name in ("slt_horizon_control", "slt_horizon_short"):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert recipe.params == {}
        assert recipe.mkdir_out


def test_slt04_recipes_cannot_promote() -> None:
    registry = Registry.load()
    for name in ("slt_eval_discovery", "slt_eval_resolution"):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert recipe.params == {}
        assert recipe.mkdir_out


def test_slt05_recipe_cannot_promote() -> None:
    registry = Registry.load()
    recipe = registry.recipes["slt_variance_allocation"]
    assert registry.lanes_using(recipe.name) == ["research_loop"]
    assert recipe.tier == "offline"
    assert recipe.produces == {}
    assert recipe.requires == ("looped_transformers",)
    assert recipe.params == {}
    assert recipe.mkdir_out


def test_slt06_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_amortized_fit", {"receipt"}),
        ("slt_amortized_evaluate", {"policy"}),
        ("slt_amortized_audit", {"receipt", "policy"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt07_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_multifidelity_fit", set()),
        ("slt_multifidelity_evaluate", {"policy"}),
        ("slt_multifidelity_audit", {"receipt", "policy", "atlas"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt08_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_symmetry", set()),
        ("slt_symmetry_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt09_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_directional_fit", {"receipt"}),
        ("slt_directional_evaluate", {"policy"}),
        ("slt_directional_audit", {"receipt", "policy", "fit_receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt10_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_finite_dose", set()),
        ("slt_finite_dose_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt11_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_sustained", set()),
        ("slt_sustained_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt12_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_constructive", set()),
        ("slt_constructive_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt13_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_relational", set()),
        ("slt_relational_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt14_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_stability", set()),
        ("slt_stability_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt15_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_radius", set()),
        ("slt_radius_audit", {"receipt"}),
        ("slt_boundary_probe", set()),
        ("slt_boundary_probe_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt_bpd_revision_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_bpd_revision", set()),
        ("slt_bpd_revision_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt_bpd_phase_recipes_stay_offline_and_non_promoting() -> None:
    registry = Registry.load()
    for name, params in (
        ("slt_bpd_phase", set()),
        ("slt_bpd_phase_audit", {"receipt"}),
    ):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers",)
        assert set(recipe.params) == params
        assert recipe.mkdir_out


def test_slt_bpd03_exports_and_audits_offline() -> None:
    registry = Registry.load()
    for name in ("slt_bpd03_export", "slt_bpd03_audit"):
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert registry.lanes["research_loop"].metric is None
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.requires == ("looped_transformers", "slt_lcd_source", "slt_lean")
        assert recipe.cwd == "{looped_transformers}"
    audit = registry.recipes["slt_bpd03_audit"]
    assert audit.params["bundle"].kind == "dir"
