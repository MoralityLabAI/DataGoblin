import json
from pathlib import Path

import pytest

from datagoblin.hillclimb import paired
from datagoblin.hillclimb.lanes import Registry


def test_published_arithmetic():
    import runpy

    gym = Path(__file__).resolve().parents[2] / "training/posttraining/gyms/dg_eval01"
    runpy.run_path(str(gym / "verify.py"))["verify"]()


def test_incomplete_historical_logs(monkeypatch):
    import runpy

    gym = Path(__file__).resolve().parents[2] / "training/posttraining/gyms/dg_eval01"
    monkeypatch.syspath_prepend(str(gym))
    module = runpy.run_path(str(gym / "archive.py"))
    a = {"n": 5, "answer_correct": 2, "samples": [{"id": "a", "ok": True}]}
    b = {"n": 5, "answer_correct": 1, "samples": [{"id": "a", "ok": False}]}
    assert module["bounds"](a, b)["possible_pp_pf_fp_ff"] == [[0, 2, 1, 2], [1, 1, 0, 3]]
    outer = module["envelope"](a, b, ["one", "two", "two", "three", "three"])
    assert outer["possible_source_assignments"] == 4
    assert outer["lower_min"] <= -0.2 <= outer["upper_max"]


def test_no_dev_or_multiple_candidate_promotion():
    from copy import deepcopy

    plan, data = fixture()
    plan["split"] = "dev"
    for row in data.values():
        row["plan"] = paired.sha(plan)
    assert paired.evaluate(plan, data, trusted=True)["outcome"] == "INCONCLUSIVE"
    plan["split"] = "confirmation"
    data["extra"] = deepcopy(data["new"])
    plan["checkpoints"]["extra"] = data["extra"]["checkpoint"] = "f" * 64
    for row in data.values():
        row["plan"] = paired.sha(plan)
    assert paired.evaluate(plan, data, trusted=True)["outcome"] == "INCONCLUSIVE"


def fixture():
    arms = {"old": "0" * 64, "new": "1" * 64}
    plan = {
        k: "2" * 64 for k in ("dataset", "grader", "reader", "mask", "decoding", "tokenizer", "retrieval", "retention")
    }
    plan.update(version=1, split="confirmation", incumbent="old", checkpoints=arms)
    for name in ("questions", "controls"):
        plan[name] = [dict(id=f"{name}-{i}", cluster=f"{name}-{i}") for i in range(24)]
    data = {}
    for arm in arms:
        data[arm] = {
            "checkpoint": arms[arm],
            "grader": plan["grader"],
            "plan": paired.sha(plan),
            "review": False,
            "questions": [
                {
                    "id": r["id"],
                    "pass": i < 4 or (arm == "new" and i < 20),
                    "cost": 1,
                    "generated": 1,
                    "hit": True,
                    "sufficient": False,
                    "loss": {"answer": [2, 1.5]},
                    "confidence": 0.75,
                    "margin": -0.25,
                }
                for i, r in enumerate(plan["questions"])
            ],
            "controls": [{"id": r["id"], "pass": True} for r in plan["controls"]],
        }
    return plan, data


def test_complete():
    plan, data = fixture()
    data["new"]["questions"].reverse()
    report = paired.evaluate(plan, data, trusted=True)
    assert report["outcome"] == "PROMOTE"
    assert report["paired"]["new"]["questions"]["fail_pass"] == 16
    assert report["frontier"] == ["new"]
    assert report["checkpoints"]["old"]["loss"]["answer"]["nll"] == 0.75
    assert report["checkpoints"]["new"]["calibration"]["accuracy_at_80"] is None
    assert paired.evaluate(plan, data)["outcome"] == "INCONCLUSIVE"
    data["new"]["review"] = True
    assert paired.evaluate(plan, data, trusted=True)["outcome"] == paired.REVIEW
    data["new"]["grader"] = "3" * 64
    assert paired.evaluate(plan, data, trusted=True)["reason"] == "grader changed"


def test_retention_veto_and_few_clusters():
    plan, data = fixture()
    for c in data["new"]["controls"]:
        c["pass"] = False
    assert paired.evaluate(plan, data, trusted=True)["outcome"] == "RETAIN_INCUMBENT"
    for r in plan["controls"]:
        r["cluster"] = "one-root"
    for d in data.values():
        d["plan"] = paired.sha(plan)
    assert paired.evaluate(plan, data, trusted=True)["outcome"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pass", 1),
        ("confidence", 1.1),
        ("generated", -1),
        ("cost", float("nan")),
        ("loss", {"query": [1, 1]}),
        ("loss", {"answer": [2, -0.5]}),
        ("id", "questions-1"),
    ],
)
def test_invalid(field, value):
    plan, data = fixture()
    data["old"]["questions"][0][field] = value
    with pytest.raises(ValueError):
        paired.evaluate(plan, data, trusted=True)


def test_grid():
    plan, data = fixture()
    data["new"]["questions"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        paired.evaluate(plan, data)
    plan["reader"] = "a" * 64
    with pytest.raises(ValueError, match="contract"):
        paired.evaluate(plan, data)


def test_paired_cluster_denominator_and_cross():
    x = paired.transitions([True, True, False], [False, True, True], ["a", "a", "b"])
    assert x["discordant"] == 2
    assert x["delta"] == {"estimate": 0.0, "ci95": [-0.5, 1.0], "clusters": 2}
    y = paired.crossed([False], [True], [True], [False], ["a"])
    assert y["interaction"] == {"estimate": -2.0, "ci95": None, "clusters": 1}
    assert paired.frontier({"a": (1, 0), "b": (0, 1), "c": (0, 0), "d": (1, 0)}) == ["a", "b", "d"]


def test_offline_command(tmp_path: Path):
    plan, data = fixture()
    for name, obj in (
        ("plan", plan),
        ("records", data),
        ("pins", {"plan": paired.sha(plan), "observations": paired.sha(data)}),
    ):
        (tmp_path / name).write_text(json.dumps(obj))
    recipe = Registry.load().recipes["dg_paired_eval"]
    assert recipe.tier == "offline" and not recipe.produces
    args = ["--plan", str(tmp_path / "plan"), "--records", str(tmp_path / "records"), "--out", str(tmp_path)]
    paired.main(args)
    s = (tmp_path / "paired.json").read_text()
    assert "questions-0" not in s
    assert json.loads(s)["outcome"] == "INCONCLUSIVE"
    with pytest.raises(FileExistsError):
        paired.main(args)
    args[-1] = str(tmp_path / "confirmed")
    paired.main([*args, "--verified-pins", str(tmp_path / "pins")])
    assert json.loads((tmp_path / "confirmed/paired.json").read_text())["outcome"] == "PROMOTE"
    (tmp_path / "pins").write_text("{}")
    with pytest.raises(SystemExit):
        paired.main([*args, "--verified-pins", str(tmp_path / "pins")])
