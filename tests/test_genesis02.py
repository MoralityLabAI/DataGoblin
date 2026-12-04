"""Exact oracles and fake-provider tests for GEN-02/07; no hosted calls."""
import json
from fractions import Fraction

from Agonist import genesis01 as first
from Agonist import genesis02 as g


def test_exact_two_step():
    task = {"weights": [1, 1, 1, 1], "depth": 2,
            "tests": [{"positive": [0, 1], "cost_cents": 5},
                      {"positive": [0, 2], "cost_cents": 5},
                      {"positive": [0, 1, 2, 3], "cost_cents": 1}]}
    v = g.decision_values(task)
    assert v["STOP"] == Fraction(1, 4)
    assert v["0"] == v["1"] == Fraction(9, 10)
    assert v["2"] == Fraction(44, 100)
    shallow = g.decision_values({**task, "depth": 1})
    assert max(shallow.values()) == Fraction(45, 100)
    assert g.best_action(v) == "0"


def brute(task):
    weights = task["weights"]
    tests = task["tests"]

    def recurse(support, allowed, depth):
        total = sum(weights[i] for i in support)
        stop = Fraction(max(weights[i] for i in support), total)
        result = {"STOP": stop}
        if depth:
            for j in allowed:
                remaining = [k for k in allowed if k != j]
                partitions = ([i for i in support if i in tests[j]["positive"]],
                              [i for i in support if i not in tests[j]["positive"]])
                utility = -Fraction(tests[j]["cost_cents"], 100)
                for part in partitions:
                    if part:
                        prob = Fraction(sum(weights[i] for i in part), total)
                        utility += prob * max(recurse(part, remaining, depth - 1).values())
                result[str(j)] = utility
        return result

    return recurse(list(range(len(weights))), list(range(len(tests))), task["depth"])


def test_fixture_and_independent_probability_recurrence():
    result = g.fixture()
    assert result["roots"] == 192
    assert result["strict_lookahead_gaps"] > 0
    for i in range(40):
        t = g.research_task("fixture", i)
        assert g.decision_values(t) == brute(t)


class Fake:
    """Oracle-shaped test double; its results have no model meaning."""
    def __init__(self, count=8):
        self.tasks = {}
        for split in ("train", "dev"):
            for i in range(count):
                t = first.reasoning(split, 10000 + i)
                self.tasks[t["root"]] = (i, t)
        self.fits = {}
        self.calls = []

    def fit(self, arm, rows):
        self.fits[arm] = rows
        return arm

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append(key)
        data = json.loads(prompt)
        if "prior_weights" in data:
            task = {"weights": data["prior_weights"], "tests": data["tests"],
                    "depth": data["remaining_tests_allowed"]}
            obj = {"action": g.best_action(brute(task))}
        else:
            i, task = self.tasks[key.rsplit(":", 1)[1]]
            if "low_effort_answer" in data:
                assert set(data) == {"problem", "low_effort_answer", "low_clean",
                                     "low_output_tokens", "instruction"}
                obj = {"action": "ESCALATE" if i % 2 else "KEEP"}
            else:
                correct = effort == first.HIGH or i % 2 == 0
                obj = {"answer": task["answer"] + int(not correct)}
        return {"object": obj, "input_tokens": 100, "output_tokens": 10,
                "clean": True}


def test_research_matrix():
    p = Fake()
    r = g.run_research(p, 8, 8)
    assert len(r["records"]) == 72
    assert len(p.calls) == 32
    assert len(p.fits["research_taste"]) == 8
    assert all(x["regret"] == 0 for x in r["records"] if x["arm"].startswith("trained:"))
    assert all(x["regret"] >= 0 for x in r["records"])


def test_compute_matrix_and_cost_accounting():
    p = Fake()
    r = g.run_compute(p, 8, 8)
    assert r["labels"] == {"KEEP": 4, "ESCALATE": 4}
    assert len(r["records"]) == 64
    assert len(p.calls) == 48
    for name in ("trained_router", "base_router"):
        arm = [x for x in r["records"] if x["arm"] == name]
        random_arm = [x for x in r["records"] if x["arm"] == f"matched_random:{name}"]
        assert sum(x["escalate"] for x in arm) == sum(x["escalate"] for x in random_arm) == 4
        assert all(x["correct"] for x in arm)
        assert all(x["generated_tokens"] == 20 + 10 * x["escalate"] for x in arm)
    assert g.outcome(
        first.reasoning("fixture", 1), {"object": None},
        {"object": {"answer": first.reasoning("fixture", 1)["answer"]}, "output_tokens": 512}
    )[2] == Fraction(4, 5)


def test_insufficient_label_diversity_blocks_fit():
    class AlwaysCorrect(Fake):
        def sample(self, key, prompt, effort, cap, snapshot=None):
            _, t = self.tasks[key.rsplit(":", 1)[1]]
            return {"object": {"answer": t["answer"]}, "input_tokens": 10,
                    "output_tokens": 10, "clean": True}
    p = AlwaysCorrect()
    r = g.run_compute(p, 8, 8)
    assert r["status"] == "insufficient_routing_label_diversity"
    assert not p.fits
