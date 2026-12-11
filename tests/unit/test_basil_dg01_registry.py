"""GDK boundaries for CPU Basil collection and corpus selection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from datagoblin.hillclimb.lanes import Registry, call_reason, render_argv

RECIPE_NAMES = ("basil_dg01_suite", "basil_dg01_teacher", "basil_dg01_select", "basil_dg01_student")
ROOT = Path(__file__).resolve().parents[2]


def defaults(recipe):
    return {name: param.default for name, param in recipe.params.items() if param.default is not None}


def test_basil_recipes_are_cpu_research_without_promotion():
    registry = Registry.load()
    for name in RECIPE_NAMES:
        recipe = registry.recipes[name]
        assert registry.lanes_using(name) == ["research_loop"]
        assert recipe.tier == "offline"
        assert recipe.produces == {}
        assert recipe.resources.get("ram")
        assert not recipe.resources.get("vram")
        assert not recipe.mkdir_out
    assert registry.lanes["research_loop"].metric is None


def test_teacher_recipe_preserves_fixed_external_cpu_caps(tmp_path):
    recipe = Registry.load().recipes["basil_dg01_teacher"]
    values = {**defaults(recipe), "input": str(tmp_path / "public roots.jsonl"), "split": "train"}
    context = {
        "python": sys.executable, "out": str(tmp_path / "out"),
        "basil_checkpoint": "/external/basil-model", "basil_upstream": "/external/basil-source",
        "basil_bc01": "/external/bc01",
    }
    argv = render_argv(recipe, values, context)
    assert argv[:7] == ["timeout", "--kill-after=10s", "1200s", "prlimit",
                        "--as=8589934592", "--cpu=3600", "--"]
    assert argv[7:10] == [sys.executable, "-m", "datagoblin.training_gym.basil_dg01.teacher"]
    assert argv[argv.index("--input") + 1] == str(tmp_path / "public roots.jsonl")
    assert argv[argv.index("--checkpoint") + 1] == "/external/basil-model"
    assert argv[argv.index("--loops") + 1:argv.index("--steps")] == ["1", "4"]
    assert argv[-2:] == ["--split", "train"]
    assert recipe.timeout_seconds > 1200
    assert recipe.env["CUDA_VISIBLE_DEVICES"] == ""
    assert recipe.env["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("override", [
    {"threads": 5}, {"max_rows": 513}, {"steps": 0}, {"loops": [1, 1]},
    {"loops": [0, 4]}, {"split": "transfer"}, {"cpu_seconds": 999999},
])
def test_teacher_bounds_cannot_be_removed_through_recipe_params(override):
    registry = Registry.load()
    recipe = registry.recipes["basil_dg01_teacher"]
    reason = call_reason(lane_status="open", lane_recipes=registry.lanes["research_loop"].recipes,
                         recipe=recipe, max_tier="offline", params={"input": "public.jsonl", **override})
    assert reason in {"bad_param", "unknown_param"}


def test_external_sources_use_declared_roots_and_student_tokenizer(tmp_path, monkeypatch):
    registry = Registry.load()
    roots = {
        "basil_checkpoint": ("DATAGOBLIN_BASIL_CHECKPOINT", "model.safetensors"),
        "basil_upstream": ("DATAGOBLIN_BASIL_UPSTREAM", "src/basil_infer/model.py"),
        "basil_bc01": ("DATAGOBLIN_BASIL_BC01_DIR", "basil_cpu.py"),
        "datagoblin_tokenizer": ("DATAGOBLIN_TOKENIZER_DIR", "tokenizer.json"),
    }
    expected = {}
    for name, (env, marker) in roots.items():
        folder = tmp_path / name
        target = folder / marker
        target.parent.mkdir(parents=True)
        target.write_text("fixture marker")
        monkeypatch.setenv(env, str(folder))
        expected[name] = folder
    resolved = registry.resolve_roots(tmp_path / "DataGoblin")
    assert {name: resolved[name] for name in roots} == expected
    recipe = registry.recipes["basil_dg01_select"]
    values = {**defaults(recipe), "suite": str(tmp_path / "suite"), "teacher": str(tmp_path / "teacher")}
    argv = render_argv(recipe, values, {"python": sys.executable, "out": str(tmp_path / "selected"),
                                       "datagoblin_tokenizer": str(expected["datagoblin_tokenizer"]),
                                       "basil_checkpoint": str(expected["basil_checkpoint"])})
    assert argv[argv.index("--tokenizer") + 1] == str(expected["datagoblin_tokenizer"] / "tokenizer.json")
    assert argv[argv.index("--basil-tokenizer") + 1] == str(
        expected["basil_checkpoint"] / "tokenizer" / "tokenizer.json"
    )
    assert set(recipe.requires) == {"datagoblin_tokenizer", "basil_checkpoint"}
    assert {name for name, param in recipe.params.items() if param.type == "path"} == {"suite", "teacher"}


def test_suite_recipe_runs_offline_and_preserves_public_private_separation(tmp_path):
    recipe = Registry.load().recipes["basil_dg01_suite"]
    values = {**defaults(recipe), "train": 12, "dev": 6, "transfer": 6,
              "teacher_train_per_family": 1, "teacher_dev_per_family": 1}
    out = tmp_path / "suite"
    argv = render_argv(recipe, values, {"python": sys.executable, "out": str(out)})
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["roots"] == manifest["unique_roots"] == 24
    public = [json.loads(line) for line in (out / "teacher_requests.jsonl").read_text().splitlines()]
    assert len(public) == 12
    assert all(set(row) == {"root_id", "split", "family", "prompt", "depth"} for row in public)
    assert {row["split"] for row in public} == {"train", "dev"}
    assert (out / "oracle.jsonl").is_file()


def test_student_recipe_renders_named_arms_and_seed_vector_without_shell_splitting(tmp_path, monkeypatch):
    from datagoblin.training_gym.basil_dg01 import student

    recipe = Registry.load().recipes["basil_dg01_student"]
    names = ("random", "confidence", "loop_gain", "shortest", "diversity")
    values = defaults(recipe)
    for name in (*names, "dev"):
        source = tmp_path / f"{name} source.jsonl"
        source.write_text(json.dumps({"marker": name}) + "\n")
        values[name] = str(source)
    output = tmp_path / "student"
    argv = render_argv(recipe, values, {"python": sys.executable, "out": str(output)})
    assert argv[:4] == [sys.executable, "-m", "datagoblin.training_gym.basil_dg01.student", "--arms"]
    assert argv[4:9] == [f"{name}={values[name]}" for name in names]
    assert argv[argv.index("--seeds") + 1:argv.index("--threads")] == ["17", "29", "43"]
    assert {name for name, param in recipe.params.items() if param.type == "path"} == {*names, "dev"}
    assert recipe.requires == ()
    assert recipe.timeout_seconds == 1800

    def capture_inputs(arms, dev, **kwargs):
        assert arms == {name: [{"marker": name}] for name in names}
        assert dev == [{"marker": "dev"}]
        assert kwargs["seeds"] == (17, 29, 43)
        assert kwargs["steps"] == 100 and kwargs["tokens_per_step"] == 2048
        assert kwargs["threads"] == 2
        return {"status": "fixture_cli_only", "student": {}, "aggregates": {}, "budget": {}}

    monkeypatch.setattr(student, "run_tournament", capture_inputs)
    assert student.main(argv[3:]) == 0
    assert json.loads((output / "summary.json").read_text())["status"] == "fixture_cli_only"


def test_student_recipe_rejects_thread_expansion_and_duplicate_fit_seeds():
    registry = Registry.load()
    recipe = registry.recipes["basil_dg01_student"]
    paths = dict.fromkeys(("random", "confidence", "loop_gain", "shortest", "diversity", "dev"), "rows.jsonl")
    for invalid in ({"threads": 3}, {"seeds": [17, 17]}, {"seeds": [1, 2, 3, 4, 5, 6]}):
        reason = call_reason(lane_status="open", lane_recipes=registry.lanes["research_loop"].recipes,
                             recipe=recipe, max_tier="offline", params={**paths, **invalid})
        assert reason == "bad_param"
