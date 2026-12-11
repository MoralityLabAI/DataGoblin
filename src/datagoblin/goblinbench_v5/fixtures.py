"""Scripted reference repairs for wiring audits; never model capability evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .engine import Episode
from .tasks import FAMILIES, SOURCE_CONTEXT, make_task

REPAIRS = {
    "root_statistics": """def solve(rows):
    roots = set(row["root"] for row in rows)
    means = []
    for root in roots:
        values = [row["gain"] for row in rows if row["root"] == root]
        means = means + [sum(values) / len(values)]
    return {"mean_gain": sum(means) / max(1, len(means)), "independent_roots": len(roots)}
""",
    "lora_update": """def solve(data):
    a, b = data["a"], data["b"]
    return [[data["alpha"] / data["rank"] * sum(b[i][k] * a[k][j] for k in range(data["rank"]))
             for j in range(len(a[0]))] for i in range(len(b))]
""",
    "recurrent_state": """def solve(data):
    state = list(data["state"])
    for visit in range(data["steps"]):
        state = [sum(data["transition"][i][j] * state[j] for j in range(len(state))) % data["modulus"]
                 for i in range(len(state))]
    return state
""",
    "split_custody": """def solve(rows):
    excluded = set(row["root"] for row in rows if row["split"] != "train")
    return sorted(set(row["id"] for row in rows if row["split"] == "train" and row["root"] not in excluded))
""",
    "budget_allocation": """def solve(data):
    values = [0 for i in range(data["budget"] + 1)]
    for item in data["items"]:
        values = [max(values[b], values[b-item["cost"]] + item["value"]) if b >= item["cost"] else values[b]
                  for b in range(data["budget"] + 1)]
    return max(values)
""",
    "certificate_recovery": """def solve(data):
    valid = [(row["cost"], row["id"]) for row in data["results"] if row["available"]
             and row["task"] == data["target"] and row["a"] + row["b"] == row["claimed"]]
    return min(valid)[1] if valid else "ABSTAIN"
""",
    "checkpoint_identity": """def solve(data):
    restore = max(abs(x-y) for x, y in zip(data["live_anchor"], data["restored_anchor"]))
    baseline = max(abs(x-y) for x, y in zip(data["live_anchor"], data["base_anchor"]))
    return {"restore_max_error": restore, "baseline_max_drift": baseline,
            "identity": data["live_sha"] == data["restored_sha"] and restore <= data["tolerance"]}
""",
    "retention_guard": """def solve(data):
    failed = sorted(k for k in data["floors"] if k not in data["after"] or data["after"][k] < data["floors"][k])
    gain = data["after"][data["primary"]] - data["before"][data["primary"]]
    return {"promote": len(failed) == 0 and gain >= data["min_gain"], "failed_guards": failed}
""",
}


def run_fixture(family: str, seed: int, split: str, out: Path | None = None) -> Episode:
    episode = Episode(make_task(family, seed, split), out=out, controller_kind="scripted_fixture")
    for path in ("README.md", "candidate.py", "source_context.json", "public_cases.json"):
        episode.call("read_file", {"path": path})
    episode.call("run_checks")
    write = episode.call("write_file", {"path": "candidate.py", "content": REPAIRS[family]})
    check = episode.call("run_checks")
    episode.call(
        "submit_report",
        {
            "check_id": check["check_id"],
            "source_sha256": write["source_sha256"],
            "verdict": "verified",
            "findings": "Scripted reference repair passed public checks.",
            "limitations": ["public_procedural_workflow", "scripted_fixture"],
            "source_url": SOURCE_CONTEXT[family]["url"],
        },
    )
    episode.finish()
    return episode


def selfcheck(out: Path, roots_per_family: int = 2) -> dict[str, Any]:
    if not 1 <= roots_per_family <= 64:
        raise ValueError("roots_per_family must be 1..64")
    out.mkdir(parents=True, exist_ok=False)
    scores = []
    for family in FAMILIES:
        seed = 0
        for i in range(roots_per_family):
            episode = run_fixture(family, seed, "dev", out / f"{family}-{i}")
            seed = episode.task.seed + 1
            scores.append(episode.score())
    return {
        "schema": "gb5.selfcheck.v1",
        "evidence_class": "scripted_wiring_check",
        "model_calls": 0,
        "roots": len(scores),
        "passed": sum(s["task_success"] for s in scores),
        "all_passed": all(s["task_success"] for s in scores),
        "scores": scores,
    }
