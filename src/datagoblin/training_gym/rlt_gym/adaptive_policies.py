"""Offline DG-RLT-02 policy comparisons on independently replayed paired outcomes."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np

from datagoblin.hashing import sha256_file

from .adaptive_audit import audit
from .adaptive_repair import ARMS, CAPTURE_SPLITS, FAMILIES, SHRINK, features, paired_contrast, write_json
from .corpus import records
from .tasks import load_suite

TOKEN_PRICES = (0.0, 1 / 8192, 1 / 4096, 1 / 2048)
POLICIES = ("direct", "global_fixed", "family_static", "random", "smoothed", "linear_bandit", "logistic", "mlp")


def observations(row, task, codes):
    example = row["example"]
    candidate = example["answer"]
    return [
        1.0, *(float(row["family"] == family) for family in FAMILIES),
        *(float(example["receipt"]["code"] == code) for code in codes),
        float(candidate is not None), min(len(candidate or {}), 16) / 16,
        math.log1p(example["tokens"][1]) / 6, math.log1p(example["tokens"][0]) / 9,
        math.log1p(len(task["prompt"])) / 9,
    ]


def bandit_and_predictors(rows, tasks, hits):
    codes = sorted({row["example"]["receipt"]["code"] for row in rows})
    x = np.array([observations(row, tasks[row["root"]], codes) for row in rows])
    gram = x.T @ x + 2 * np.eye(x.shape[1])
    # Ridge posterior mean for a linear contextual bandit. Every action is observed at every root.
    linear = np.linalg.solve(gram, x.T @ hits)
    logistic = np.zeros((x.shape[1], len(ARMS)))
    rng = np.random.default_rng(17)
    hidden = rng.normal(scale=0.1, size=(x.shape[1], 12))
    readout = np.zeros((12, len(ARMS)))
    bias = np.zeros(len(ARMS))

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    for _ in range(200):
        logistic -= 0.5 * (x.T @ (sigmoid(x @ logistic) - hits) / len(x) + 0.02 * logistic)
        activations = np.tanh(x @ hidden)
        residual = (sigmoid(activations @ readout + bias) - hits) / len(x)
        dhidden = x.T @ ((residual @ readout.T) * (1 - activations ** 2))
        hidden -= 0.5 * (dhidden + 0.02 * hidden)
        readout -= 0.5 * (activations.T @ residual + 0.02 * readout)
        bias -= 0.5 * residual.sum(axis=0)

    def evaluate(row):
        one = np.array(observations(row, tasks[row["root"]], codes))
        return {
            "linear_bandit": np.clip(one @ linear, 0, 1),
            "logistic": sigmoid(one @ logistic),
            "mlp": sigmoid(np.tanh(one @ hidden) @ readout + bias),
        }

    return evaluate


def fit_policies(train, tasks):
    if not train or any(row["split"] != "train" for row in train):
        raise ValueError("policy comparison trains on train roots only")
    failures = [row for row in train if not row["example"]["passed"]]
    if not failures:
        return lambda _row, _price: dict.fromkeys(POLICIES[1:], "stop")
    hits = np.array([[row["forks"][arm]["passed"] for arm in ARMS] for row in failures], dtype=float)
    costs = np.array([[sum(row["forks"][arm]["tokens"]) for arm in ARMS] for row in failures])
    means = costs.mean(axis=0)
    predictions = bandit_and_predictors(failures, tasks, hits)

    def action_rank(row, price):
        utilities = hits - price * costs
        global_mean = utilities.mean(axis=0)
        family = np.array([r["family"] == row["family"] for r in failures])
        group = np.array([features(r) == features(row) for r in failures])
        return {
            "global_fixed": global_mean,
            "family_static": utilities[family].mean(axis=0) if family.any() else global_mean,
            "smoothed": (utilities[group].sum(axis=0) + SHRINK * global_mean) / (group.sum() + SHRINK),
            **{name: p - price * means for name, p in predictions(row).items()},
        }

    def choose(row, price):
        if row["example"]["passed"]:
            return dict.fromkeys(POLICIES[1:], "stop")
        choices = {name: ARMS[int(np.argmax(score))] for name, score in action_rank(row, price).items()}
        choices["random"] = random.Random(row["example"]["request_digest"]).choice(ARMS)
        return choices

    return choose


def scores(rows, choose, price):
    results = {name: [] for name in POLICIES}
    for row in rows:
        example = row["example"]
        direct = row["direct"]
        results["direct"].append((direct["passed"], direct["normalized_pass"], sum(direct["tokens"])))
        for name, action in choose(row, price).items():
            arm = row["forks"][action]
            results[name].append((arm["passed"], arm["normalized_pass"], sum(example["tokens"]) + sum(arm["tokens"])))
    report = {}
    for name, choices in results.items():
        solves, normalized, tokens = map(sum, zip(*choices, strict=True))
        report[name] = {
            "solves": solves, "normalized_solves": normalized, "tokens": tokens,
            "utility": (solves - price * tokens) / len(rows),
        }
    return report, results


def _frontier(report):
    return [
        name for name, point in report.items()
        if not any(other["tokens"] <= point["tokens"] and other["solves"] >= point["solves"]
                   and (other["tokens"], other["solves"]) != (point["tokens"], point["solves"])
                   for other in report.values())
    ]


def compare(suite, capture, out):
    _, all_tasks = load_suite(suite)
    tasks = {task["lineage_id"]: task for task in all_tasks}

    def cohort(split):
        evidence = audit(suite, capture, split=split)["splits"][split]
        if not evidence["complete"]:
            raise ValueError(f"{split} capture is incomplete")
        return list(records(capture / f"{split}.jsonl"))

    train = cohort("train")
    choose = fit_policies(train, tasks)
    cal = cohort("calibration")
    frozen = {}
    for price in TOKEN_PRICES:
        report, _ = scores(cal, choose, price)
        winner = max(POLICIES, key=lambda name: report[name]["utility"])
        if report[winner]["utility"] - report["direct"]["utility"] < 0.03:
            winner = "direct"
        frozen[str(price)] = {"winner": winner, "calibration": report, "pareto": _frontier(report)}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "frozen_comparison.json", {
        "train_sha256": sha256_file(capture / "train.jsonl"),
        "calibration_sha256": sha256_file(capture / "calibration.jsonl"),
        "source_sha256": sha256_file(Path(__file__)),
        "prices": frozen,
    })
    for split in CAPTURE_SPLITS[2:]:
        rows = cohort(split)
        confirmation = {}
        for price in TOKEN_PRICES:
            report, choices = scores(rows, choose, price)
            winner = frozen[str(price)]["winner"]
            pairs = [
                {"family": row["family"], "example": {"passed": False},
                 "forks": {"winner": {"passed": w[0]}, "direct": {"passed": d[0]}}}
                for row, w, d in zip(rows, choices[winner], choices["direct"], strict=True)
            ]
            confirmation[str(price)] = {
                "winner": winner, "policies": report, "pareto": _frontier(report),
                "paired_vs_direct": paired_contrast(pairs, "winner", "direct"),
            }
        write_json(out / f"{split}_comparison.json", confirmation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not (args.capture / "completed.json").is_file():
        parser.error("policy comparison requires a complete capture")
    compare(args.suite, args.capture, args.out)


if __name__ == "__main__":
    main()
