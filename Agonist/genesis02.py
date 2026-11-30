"""GEN-02 research taste and GEN-07 conditional compute, bounded Inky pilots."""
from __future__ import annotations

import argparse
import json
import math
import random
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from Agonist.genesis01 import (
    FREE,
    HIGH,
    LOW,
    FreeProvider,
    grade_reason,
    reason_prompt,
    reasoning,
    sft_row,
)
from Agonist.tinker_gym import Journal, canonical, digest

VERSION = "genesis02-07.v1"
CAP = 512
# Utility penalty of 0.2 per CAP generated tokens; input costs reported separately.
LAMBDA = Fraction(1, 5)


def research_task(split, index):
    if split not in {"train", "dev", "fixture"}:
        raise ValueError("invalid split")
    root = digest([VERSION, "research", split, index])
    rng = random.Random(int(root[:16], 16))
    n = 6 + index % 3
    weights = [rng.randint(1, 12) for _ in range(n)]
    tests = []
    for _ in range(5):
        mask = rng.sample(range(n), rng.randint(1, n - 1))
        tests.append({"positive": sorted(mask), "cost_cents": rng.randint(1, 15)})
    return {"root": root, "split": split, "weights": weights, "tests": tests,
            "depth": 1 + index % 2}


def decision_values(task):
    """Exact expected classification utility, with deterministic binary tests.

    Each recursive value is multiplied by prior mass in that state. This avoids
    repeated renormalization and gives exact rational ties and regret.
    """
    weights = task["weights"]
    tests = task["tests"]

    @lru_cache(None)
    def mass(support):
        return sum(weights[i] for i in support)

    @lru_cache(None)
    def values(support, remaining, depth):
        stop = Fraction(max(weights[i] for i in support))
        out = {"STOP": stop}
        if depth:
            for j in remaining:
                yes = tuple(i for i in support if i in tests[j]["positive"])
                no = tuple(i for i in support if i not in tests[j]["positive"])
                if not yes or not no:
                    # Non-informative tests cannot improve positive-cost utility.
                    out[str(j)] = stop - Fraction(tests[j]["cost_cents"], 100) * mass(support)
                    continue
                rest = tuple(k for k in remaining if k != j)
                future = (max(values(yes, rest, depth - 1).values())
                          + max(values(no, rest, depth - 1).values()))
                out[str(j)] = future - Fraction(tests[j]["cost_cents"], 100) * mass(support)
        return out

    support = tuple(range(len(weights)))
    result = values(support, tuple(range(len(tests))), task["depth"])
    return {a: v / mass(support) for a, v in result.items()}


def best_action(values):
    # Prefer stopping when tied, then lowest numeric test ID.
    return min(values, key=lambda a: (-values[a], a != "STOP", a))


def information_greedy(task):
    """One-step entropy reduction (bits), penalized by test cost in utility units.

    The exchange rate of one bit to one utility unit is a fixed heuristic.
    STOP has score zero. This is deliberately not the task's Bellman objective.
    """
    weights = task["weights"]
    total = sum(weights)
    scores = {"STOP": 0.0}
    for j, test in enumerate(task["tests"]):
        p = sum(weights[i] for i in test["positive"]) / total
        h = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        scores[str(j)] = h - test["cost_cents"] / 100
    return best_action(scores)


def research_prompt(task):
    return canonical({
        "prior_weights": task["weights"],
        "tests": task["tests"],
        "remaining_tests_allowed": task["depth"],
        "instruction": (
            "One hidden hypothesis has probability proportional to its prior weight. "
            "Test j costs cost_cents/100 reward units and returns true exactly when "
            "the hidden zero-based hypothesis index is in positive. "
            "At STOP the maximum-posterior hypothesis is chosen, earning 1 if correct. "
            "Maximize expected final reward minus all test costs, allowing adaptive "
            "future tests within the remaining depth. Return JSON with action equal "
            "to STOP or a test index encoded as a string."
        ),
    })


def action_of(obj, allowed):
    a = obj.get("action") if isinstance(obj, dict) else None
    return a if isinstance(a, str) and a in allowed else None


def run_research(provider, ntrain, ndev):
    rows = []
    for i in range(ntrain):
        task = research_task("train", i)
        action = best_action(decision_values(task))
        rows.append(sft_row(task, research_prompt(task), {"action": action}))
    sampler = provider.fit("research_taste", rows)
    records = []
    for i in range(ndev):
        task = research_task("dev", i)
        values = decision_values(task)
        shallow = decision_values({**task, "depth": 1})
        oracle = best_action(values)
        rng = random.Random(int(task["root"][:16], 16))
        decisions = {
            "stop": ("STOP", 0, True),
            "random": (rng.choice(sorted(values)), 0, True),
            "entropy": (information_greedy(task), 0, True),
            "one_step": (best_action(shallow), 0, True),
            "oracle": (oracle, 0, True),
        }
        for name, snapshot in (("base", None), ("trained", sampler)):
            for effort in (LOW, HIGH):
                arm = f"{name}:{effort}"
                out = provider.sample(f"research:{arm}:{task['root']}",
                                      research_prompt(task), effort, CAP, snapshot)
                decisions[arm] = (action_of(out["object"], values),
                                  out["output_tokens"], out["clean"])
        for arm, (action, tokens, clean) in decisions.items():
            # Fail-closed invalid choice is evaluated as STOP, with validity retained.
            executed = action if action is not None else "STOP"
            records.append({"root": task["root"], "depth": task["depth"],
                            "arm": arm, "action": action, "executed": executed,
                            "valid": action is not None, "clean": clean,
                            "optimal": action is not None and values[executed] == values[oracle],
                            "utility": float(values[executed]),
                            "regret": float(values[oracle] - values[executed]),
                            "output_tokens": tokens})
    return {"status": "complete", "records": records}


def routing_prompt(task, low):
    # No correctness bit, oracle answer, high-effort outcome or certificate is shown.
    obj = low["object"]
    visible = obj.get("answer") if isinstance(obj, dict) else None
    if type(visible) is not int:
        visible = None
    return canonical({
        "problem": task["public"], "low_effort_answer": visible,
        "low_clean": low["clean"], "low_output_tokens": low["output_tokens"],
        "instruction": (
            "Choose KEEP to retain the current answer or ESCALATE to buy an independent "
            "higher-effort answer that will replace it. Correct answer earns 1. "
            "Every additional 512 generated tokens cost 0.2 reward units. "
            "Return JSON with action KEEP or ESCALATE."
        ),
    })


def outcome(task, low, high):
    a = int(grade_reason(task, low["object"]))
    b = int(grade_reason(task, high["object"]))
    return a, b, Fraction(b - a) - LAMBDA * high["output_tokens"] / CAP


def paired_samples(provider, split, count):
    result = []
    for i in range(count):
        # Disjoint from GEN-01's 0..63 pilot namespaces.
        task = reasoning(split, 10000 + i)
        low = provider.sample(f"route:{split}:low:{task['root']}",
                              reason_prompt(task), LOW, CAP)
        high = provider.sample(f"route:{split}:high:{task['root']}",
                               reason_prompt(task), HIGH, CAP)
        result.append((task, low, high))
    return result


def run_compute(provider, ntrain, ndev):
    train = paired_samples(provider, "train", ntrain)
    rows = []
    label_counts = {"KEEP": 0, "ESCALATE": 0}
    for task, low, high in train:
        _, _, delta = outcome(task, low, high)
        action = "ESCALATE" if delta > 0 else "KEEP"
        label_counts[action] += 1
        rows.append(sft_row(task, routing_prompt(task, low), {"action": action}))
    # A single-class data set cannot qualify a learned conditional policy.
    if min(label_counts.values()) == 0:
        return {"status": "insufficient_routing_label_diversity", "labels": label_counts}
    sampler = provider.fit("compute_router", rows)
    dev = paired_samples(provider, "dev", ndev)
    predictions = {}
    for name, snapshot in (("base_router", None), ("trained_router", sampler)):
        preds = []
        for task, low, _ in dev:
            out = provider.sample(f"route:{name}:{task['root']}",
                                  routing_prompt(task, low), LOW, 128, snapshot)
            a = action_of(out["object"], {"KEEP", "ESCALATE"})
            preds.append((a == "ESCALATE", a is not None,
                          out["input_tokens"], out["output_tokens"]))
        predictions[name] = preds

    # Match each learned router's realized number of escalations, independently
    # of the held-out correctness labels. This is a retrospective control.
    matched = {}
    for name, preds in predictions.items():
        k = sum(x[0] for x in preds)
        indices = list(range(ndev))
        random.Random(20261130).shuffle(indices)
        matched[name] = set(indices[:k])

    records = []
    for i, (task, low, high) in enumerate(dev):
        a, b, delta = outcome(task, low, high)
        policies = {"keep": (False, True, 0, 0), "always": (True, True, 0, 0),
                    "invalid_only": (not low["clean"] or
                                     type(low["object"].get("answer")
                                          if isinstance(low["object"], dict) else None) is not int,
                                     True, 0, 0),
                    "hindsight_oracle": (delta > 0, True, 0, 0)}
        for name, preds in predictions.items():
            policies[name] = preds[i]
            policies[f"matched_random:{name}"] = (i in matched[name], True, 0, 0)
        for arm, (escalate, valid, ri, ro) in policies.items():
            correct = b if escalate else a
            generated = low["output_tokens"] + ro + (high["output_tokens"] if escalate else 0)
            inputs = low["input_tokens"] + ri + (high["input_tokens"] if escalate else 0)
            utility = Fraction(correct) - LAMBDA * generated / CAP
            records.append({"root": task["root"], "family": task["family"],
                            "arm": arm, "valid": valid, "escalate": escalate,
                            "correct": bool(correct), "low_correct": bool(a),
                            "high_correct": bool(b), "router_output_tokens": ro,
                            "generated_tokens": generated, "input_tokens": inputs,
                            "utility": float(utility)})
    return {"status": "complete", "labels": label_counts, "records": records}


def fixture():
    roots = set()
    lookahead_gaps = 0
    for split in ("train", "dev", "fixture"):
        for i in range(64):
            task = research_task(split, i)
            assert task["root"] not in roots
            roots.add(task["root"])
            vals = decision_values(task)
            shallow = decision_values({**task, "depth": 1})
            assert set(vals) == {"STOP", "0", "1", "2", "3", "4"}
            assert max(vals.values()) >= max(shallow.values())
            lookahead_gaps += max(vals.values()) > max(shallow.values())
            assert all(v <= 1 for v in vals.values())
            assert "root" not in json.loads(research_prompt(task))
    return {"status": "fixture_pass", "roots": len(roots),
            "strict_lookahead_gaps": lookahead_gaps, "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "research", "compute"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--dev", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not 4 <= args.train <= 64 or not 4 <= args.dev <= 64:
        parser.error("train and dev must be 4..64")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "train": args.train, "dev": args.dev,
                                       "lambda": str(LAMBDA), "cap": CAP})
    provider = FreeProvider(journal)
    result = (run_research if args.mode == "research" else run_compute)(
        provider, args.train, args.dev)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
