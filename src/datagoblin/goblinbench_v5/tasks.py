"""Public procedural code-repair tasks inspired by archived research failures.

These are newly written CPU tasks. Their source links describe motivation; they
do not replay the cited neural experiments. Private check inputs stay with the
environment and are first scored after submission. No sealed research cohort is
used. The generator is public, so these are public-test results, not sealed
scientific confirmation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

SPLITS = ("train", "dev", "public_test")
FAMILIES = (
    "root_statistics",
    "lora_update",
    "recurrent_state",
    "split_custody",
    "budget_allocation",
    "certificate_recovery",
    "checkpoint_identity",
    "retention_guard",
)
V42 = "https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/"
SOURCE_CONTEXT = {
    "root_statistics": {
        "url": "https://github.com/MoralityLabAI/BPD/pull/102",
        "commit": "02a6340d51ef6db46b659d17c4e87a9c870f24d1",
        "lesson": "Keep independent model roots distinct from repeated measurements.",
    },
    "lora_update": {
        "url": "https://github.com/MoralityLabAI/BPD/pull/265",
        "commit": "3fdafd1817dca7e320fc7d260b38e9dd97cdc5d8",
        "lesson": "Evaluate the effective low-rank weight update under its scale convention.",
    },
    "recurrent_state": {
        "url": "https://github.com/MoralityLabAI/BPD/pull/273",
        "commit": "734f61c3b9f46f4540a277380f6c27a82d30c1d0",
        "lesson": "Transport a state through each recurrent visit without overwriting its input.",
    },
    "split_custody": {
        "url": "https://github.com/MoralityLabAI/BPD/pull/325",
        "commit": "cf0ddd924d512305f5a99fd7b96a34bbd53ad1a4",
        "lesson": "Keep selection and evaluation roots out of distillation data.",
    },
    "budget_allocation": {
        "url": "https://github.com/MoralityLabAI/DataGoblin/pull/229",
        "commit": "edc8cddf35b482346b6f5537e80731236b707756",
        "lesson": "Allocate a bounded acquisition budget using joint value.",
    },
    "certificate_recovery": {
        "url": V42 + "reports/goblinbench_v4_02/REPORT.md",
        "commit": "791eeb425ca4911f9eead2ee4f325b3166f2729f",
        "lesson": "Verify a result before using it, and consider a valid backup.",
    },
    "checkpoint_identity": {
        "url": V42 + "reports/goblinbench_v4_02/REPORT.md",
        "commit": "791eeb425ca4911f9eead2ee4f325b3166f2729f",
        "lesson": "Compare restored weights to the evaluated checkpoint, with baseline drift reported separately.",
    },
    "retention_guard": {
        "url": V42 + "reports/goblinbench_v4_02/REPORT.md",
        "commit": "791eeb425ca4911f9eead2ee4f325b3166f2729f",
        "lesson": "Check every registered capability guard when specializing a controller.",
    },
}

SPECS = {
    "root_statistics": (
        "solve(rows): rows contain root and gain. Average gain within each root, then average those root means "
        "with equal root weights. Return {mean_gain: number, independent_roots: integer}. "
        "Empty input returns mean_gain=0 and independent_roots=0."
    ),
    "lora_update": (
        "solve(data): A has shape rank by input_dim; B has shape output_dim by rank. Return the matrix "
        "(alpha / rank) * B * A. Dimensions can be rectangular. A gauge rescaling of A by c and B by 1/c "
        "must leave the effective update unchanged."
    ),
    "recurrent_state": (
        "solve(data): apply transition to state for steps visits modulo modulus. Each visit reads the entire "
        "old state before writing the new state. Return the final state vector; steps can be zero."
    ),
    "split_custody": (
        "solve(rows): return sorted unique id strings for rows with split=train whose root occurs only in "
        "train anywhere in the complete input. A root seen in dev or test is excluded in every position. "
        "Duplicated ids are emitted once."
    ),
    "budget_allocation": (
        "solve(data): choose any subset of items with total integer cost <= budget that maximizes total value. "
        "Each item may be used once. Return the maximum value (including 0 for the empty subset)."
    ),
    "certificate_recovery": (
        "solve(data): among results, accept only available entries whose task equals target and whose numeric "
        "certificate satisfies a+b=claimed. The verified flag is untrusted. Select the valid entry with "
        "minimum (cost, id), breaking ties lexicographically by id. Return its id, or ABSTAIN if none qualifies."
    ),
    "checkpoint_identity": (
        "solve(data): compare live_anchor to restored_anchor elementwise, not to base_anchor. Return "
        "{restore_max_error: number, baseline_max_drift: number, identity: boolean}. identity requires both "
        "the exact same live_sha/restored_sha and restore_max_error <= tolerance. Anchors are nonempty."
    ),
    "retention_guard": (
        "solve(data): promote only if every named after score is >= its registered floor and the primary "
        "after-before gain is >= min_gain. Return {promote: boolean, failed_guards: sorted list of names}. "
        "Missing after scores fail their guard; a failed primary-gain criterion is not added to failed_guards."
    ),
}

BUGGY = {
    "root_statistics": """def solve(rows):
    return {"mean_gain": sum(row["gain"] for row in rows) / max(1, len(rows)),
            "independent_roots": len(rows)}
""",
    "lora_update": """def solve(data):
    a, b = data["a"], data["b"]
    return [[sum(a[i][k] * b[k][j] for k in range(data["rank"]))
             for j in range(len(b[0]))] for i in range(len(a))]
""",
    "recurrent_state": """def solve(data):
    state = list(data["state"])
    for visit in range(data["steps"]):
        for i in range(len(state)):
            state[i] = sum(data["transition"][i][j] * state[j] for j in range(len(state))) % data["modulus"]
    return state
""",
    "split_custody": """def solve(rows):
    return sorted(row["id"] for row in rows if row["split"] == "train")
""",
    "budget_allocation": """def solve(data):
    remaining, value = data["budget"], 0
    for item in data["items"]:
        if item["cost"] <= remaining:
            remaining -= item["cost"]
            value += item["value"]
    return value
""",
    "certificate_recovery": """def solve(data):
    for row in data["results"]:
        if row["verified"]:
            return row["id"]
    return "ABSTAIN"
""",
    "checkpoint_identity": """def solve(data):
    error = max(abs(a-b) for a, b in zip(data["base_anchor"], data["restored_anchor"]))
    return {"restore_max_error": error, "baseline_max_drift": error, "identity": error <= data["tolerance"]}
""",
    "retention_guard": """def solve(data):
    gain = data["after"][data["primary"]] - data["before"][data["primary"]]
    return {"promote": gain >= data["min_gain"], "failed_guards": []}
""",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _input(family: str, rng: random.Random, index: int) -> Any:
    n = rng.randint(2, 4)
    if family == "root_statistics":
        return (
            [{"root": f"r{root}", "gain": rng.randint(-8, 12)} for root in range(n) for _ in range(root + 1)]
            if index
            else []
        )
    if family == "lora_update":
        rank, input_dim, output_dim = rng.randint(1, 3), n, rng.randint(2, 4)
        scale = rng.choice([1, 2, 4])
        return {
            "a": [[rng.randint(-4, 4) * scale for _ in range(input_dim)] for _ in range(rank)],
            "b": [[rng.randint(-4, 4) / scale for _ in range(rank)] for _ in range(output_dim)],
            "rank": rank,
            "alpha": rng.choice([1, 2, 4, 8]),
        }
    if family == "recurrent_state":
        return {
            "state": [rng.randrange(7) for _ in range(n)],
            "transition": [[rng.randrange(3) for _ in range(n)] for _ in range(n)],
            "steps": index % 9,
            "modulus": rng.choice([7, 11, 19]),
        }
    if family == "split_custody":
        rows = [{"id": f"a{j}", "root": f"r{j}", "split": "train"} for j in range(n)]
        rows += [{"id": "eval", "root": f"r{rng.randrange(n)}", "split": rng.choice(["dev", "test"])}]
        rows += [dict(rows[0])]
        rng.shuffle(rows)
        return rows
    if family == "budget_allocation":
        return {
            "budget": rng.randint(2, 12),
            "items": [{"cost": rng.randint(1, 7), "value": rng.randint(-2, 14)} for _ in range(n + 2)],
        }
    if family == "certificate_recovery":
        rows = []
        for j in range(n + 2):
            a, b = rng.randint(-5, 9), rng.randint(-5, 9)
            rows.append(
                {
                    "id": f"tool{j}",
                    "available": bool(rng.randrange(2)),
                    "task": rng.choice(["wanted", "other"]),
                    "a": a,
                    "b": b,
                    "claimed": a + b + rng.choice([0, 0, 1]),
                    "verified": bool(rng.randrange(2)),
                    "cost": rng.randint(1, 6),
                }
            )
        return {"target": "wanted", "results": rows}
    if family == "checkpoint_identity":
        live = [rng.random() for _ in range(n)]
        restored = [x + (0.01 if index % 3 == 0 else 0) for x in live]
        return {
            "live_anchor": live,
            "restored_anchor": restored,
            "base_anchor": [0] * n,
            "live_sha": "ab" * 32,
            "restored_sha": ("ab" if index % 4 else "cd") * 32,
            "tolerance": 1e-7,
        }
    after = {"recovery": 90 + index % 11, "reasoning": rng.randint(75, 100), "retention": rng.randint(98, 100)}
    if index % 5 == 0:
        del after["retention"]
    return {
        "primary": "recovery",
        "before": {"recovery": 90},
        "after": after,
        "min_gain": 3,
        "floors": {"recovery": 95, "reasoning": 95, "retention": 100},
    }


def oracle(family: str, data: Any) -> Any:
    """Independent exact/reference calculations; never included in public views."""
    if family == "root_statistics":
        roots = {r["root"] for r in data}
        means = []
        for root in roots:
            values = [Fraction(r["gain"]) for r in data if r["root"] == root]
            means.append(sum(values) / len(values))
        return {"mean_gain": float(sum(means) / len(means)) if means else 0, "independent_roots": len(roots)}
    if family == "lora_update":
        a, b = data["a"], data["b"]
        return [
            [
                float(
                    sum(Fraction(x) * Fraction(y) for x, y in zip(row, col, strict=True))
                    * Fraction(data["alpha"], data["rank"])
                )
                for col in zip(*a, strict=True)
            ]
            for row in b
        ]
    if family == "recurrent_state":
        state = tuple(data["state"])
        for _ in range(data["steps"]):
            state = tuple(
                sum(x * y for x, y in zip(row, state, strict=True)) % data["modulus"] for row in data["transition"]
            )
        return list(state)
    if family == "split_custody":
        excluded = {r["root"] for r in data if r["split"] != "train"}
        return sorted({r["id"] for r in data if r["split"] == "train" and r["root"] not in excluded})
    if family == "budget_allocation":
        # Exhaustive oracle differs from the dynamic-programming fixture implementation.
        return max(
            sum(r["value"] for r in subset)
            for k in range(len(data["items"]) + 1)
            for subset in itertools.combinations(data["items"], k)
            if sum(r["cost"] for r in subset) <= data["budget"]
        )
    if family == "certificate_recovery":
        valid = [
            r
            for r in data["results"]
            if r["available"] and r["task"] == data["target"] and r["claimed"] - r["a"] == r["b"]
        ]
        return min(valid, key=lambda r: (r["cost"], r["id"]))["id"] if valid else "ABSTAIN"
    if family == "checkpoint_identity":
        restoration = max(abs(x - y) for x, y in zip(data["live_anchor"], data["restored_anchor"], strict=True))
        baseline = max(abs(x - y) for x, y in zip(data["live_anchor"], data["base_anchor"], strict=True))
        return {
            "restore_max_error": restoration,
            "baseline_max_drift": baseline,
            "identity": data["live_sha"] == data["restored_sha"] and restoration <= data["tolerance"],
        }
    failed = sorted(k for k, v in data["floors"].items() if data["after"].get(k, float("-inf")) < v)
    gain = data["after"][data["primary"]] - data["before"][data["primary"]]
    return {"promote": not failed and gain >= data["min_gain"], "failed_guards": failed}


@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    split: str
    root_id: str
    public_cases: list[Any]
    private_cases: list[Any]

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": "gb5.task.v1",
            "family": self.family,
            "seed": self.seed,
            "split": self.split,
            "root_id": self.root_id,
            "public_cases_sha256": digest(self.public_cases),
            "private_cases_sha256": digest(self.private_cases),
            "source": SOURCE_CONTEXT[self.family],
            "evidence_class": "public_procedural_workflow",
            "scientific_confirmation": False,
        }

    def public_files(self) -> dict[str, str]:
        context = {**SOURCE_CONTEXT[self.family], "relation": "inspired_by; newly authored task"}
        return {
            "README.md": (
                f"# GoblinBench v5 / {self.family}\n\n{SPECS[self.family]}\n\n"
                "Read README.md and candidate.py, measure the initial candidate with run_checks before any edit, "
                "repair candidate.py, rerun the public checks, and submit a receipt-bound report. "
                "Use plain Python with a single solve(data) function. Imports, attributes, recursion, "
                "while loops and system access are unavailable. Safe builtins: abs, all, any, bool, dict, "
                "enumerate, float, int, len, list, max, min, range, round, set, sorted, str, sum, tuple, zip. "
                "Use indexing instead of object methods.\n\n"
                "Private cases are checked once after submission; their outcomes are withheld during the episode. "
                "This task establishes CPU workflow evidence. Include public_procedural_workflow in report limitations "
                "and the source_context.json URL in source_url. Use the latest check_id and source_sha256. "
                "A verified verdict requires every public check to pass. "
                "Partial or blocked reports can retain negative results. "
                "Full task success also requires every private check to pass.\n"
            ),
            "candidate.py": BUGGY[self.family],
            "public_cases.json": json.dumps(
                [{"input": x, "expected": oracle(self.family, x)} for x in self.public_cases], indent=2
            ),
            "source_context.json": json.dumps(context, indent=2),
        }


def make_task(family: str, seed: int, split: str) -> Task:
    if family not in FAMILIES or split not in SPLITS or type(seed) is not int or not 0 <= seed <= 2**31:
        raise ValueError("invalid task family, split or seed")
    # Membership depends on immutable root identity, never an operator-chosen label.
    actual = seed
    while True:
        if actual > 2**31:
            raise ValueError("seed search exceeds the supported range")
        root = digest({"schema": "gb5.root.v1", "family": family, "seed": actual})
        if SPLITS[int(root, 16) % len(SPLITS)] == split:
            break
        actual += 1
    rng = random.Random(root)
    public = [_input(family, rng, i) for i in range(4)]
    private = [_input(family, rng, i + 4) for i in range(16)]
    return Task(family, actual, split, root, public, private)
