"""Independent receipt-only audit of FG-X5.10 real-model campaigns.

No model, training, or native runtime is loaded. The raw JSONL sequence is
preserved for timing-order sensitivity. Repeats share a root and are not
independent statistical samples.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "receipts" / "fg-x5-10-20261130"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(pairs):
    return sum(base for base, _ in pairs) / sum(arm for _, arm in pairs)


def throughput(rows):
    return sum(r["tokens"] for r in rows) / sum(r["total_s"] for r in rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode_accounting(row):
    """Count fed positions, not emitted tokens; the final token is not fed."""
    stat = row["stats"]
    committed = row["tokens"] - 1
    proposed = stat.get("proposed_guesses", 0)
    accepted = stat.get("accepted_guesses", 0)
    rounds = stat.get("rounds", committed)
    target_rows = stat.get("target_rows", committed)
    require(0 <= accepted <= proposed, "invalid accepted/proposed count")
    require(rounds + accepted == committed, "committed row accounting mismatch")
    require(rounds + proposed == target_rows, "target row accounting mismatch")
    require(stat.get("committed_rows", committed) == committed, "explicit committed count mismatch")
    require(stat.get("rejected_suffix_rows", proposed - accepted) == proposed - accepted,
            "explicit rejected count mismatch")
    require(rounds > 0 and committed > 0, "invalid decode denominator")
    return rounds, target_rows, committed


def economics(rows, groups, arm):
    """Exact factorization of observed decode speedup into progress and round cost.

    Counts are row-equivalents, not MAC counts or independent measures of
    memory traffic. Timings retain the original host and workload variation.
    """
    rounds = target_rows = committed = 0
    for row in rows:
        r, t, c = decode_accounting(row)
        rounds += r
        target_rows += t
        committed += c
    base = [g["ordinary"] for g in groups.values()]
    baseline_rows = sum(r["tokens"] - 1 for r in base)
    base_s = sum(r["stats"]["decode_seconds"] for r in base)
    arm_s = sum(r["stats"]["decode_seconds"] for r in rows)
    require(baseline_rows == committed and base_s > 0 and arm_s > 0, "invalid paired decode denominator")
    progress = committed / rounds
    relative_cost = (arm_s / rounds) / (base_s / baseline_rows)
    speedup = base_s / arm_s
    require(math.isclose(speedup, progress / relative_cost, rel_tol=1e-12), "factorization mismatch")
    draft_s = sum(r["stats"].get("draft_seconds", 0.) for r in rows)
    return {
        "rounds": rounds, "committed_rows": committed, "target_rows": target_rows,
        "rejected_rows": target_rows - committed,
        "committed_per_round": progress, "target_row_amplification": target_rows / committed,
        "round_latency_ratio": relative_cost, "decode_speedup": speedup,
        "draft_fraction_of_decode": draft_s / arm_s,
        "diagnostic_oracle": arm.startswith("oracle_"),
    }


def metric(rows, groups, arm):
    pairs = []
    by_root = defaultdict(list)
    before, after = [], []
    for group in groups.values():
        order = list(group)
        base, candidate = group["ordinary"], group[arm]
        pair = (base["total_s"], candidate["total_s"])
        pairs.append(pair)
        by_root[base["root"]].append(pair)
        if order.index(arm) < order.index("ordinary"):
            before.append(pair[0] / pair[1])
        elif order.index(arm) > order.index("ordinary"):
            after.append(pair[0] / pair[1])
    ratios = [a / b for a, b in pairs]
    middle = len(pairs) // 2
    result = {
        "aggregate_speedup": ratio(pairs),
        "median_pair_speedup": statistics.median(ratios),
        "faster_pairs": sum(x > 1 for x in ratios),
        "pair_count": len(pairs),
        "faster_roots": sum(ratio(v) > 1 for v in by_root.values()),
        "root_count": len(by_root),
        "min_pair_speedup": min(ratios),
        "max_pair_speedup": max(ratios),
        "before_baseline": {"count": len(before), "median": statistics.median(before) if before else None},
        "after_baseline": {"count": len(after), "median": statistics.median(after) if after else None},
        "first_half_speedup": ratio(pairs[:middle]) if middle else None,
        "second_half_speedup": ratio(pairs[middle:]),
        "request_tps": throughput(rows),
        "first_half_tps": throughput(rows[:middle]) if middle else None,
        "second_half_tps": throughput(rows[middle:]),
        "accepted": sum(r["stats"].get("accepted_guesses", 0) for r in rows),
        "proposed": sum(r["stats"].get("proposed_guesses", 0) for r in rows),
        "diagnostic_oracle": arm.startswith("oracle_"),
        "decode_economics": economics(rows, groups, arm),
    }
    return result


def audit_cells(cells, plan, saved, steps):
    expected = plan["expected"]
    roots = set(plan["test_roots"])
    require(set(expected) == set(saved), "saved arm set differs from plan")
    require("ordinary" in expected, "missing baseline plan")
    require(len(cells) == sum(expected.values()), "total denominator mismatch")
    groups = defaultdict(dict)
    frozen = {}
    for r in cells:
        key = (r["root"], r["repeat"])
        arm = r["arm"]
        require(r["steps"] == steps and r["root"] in roots, "out-of-plan request")
        require(arm in expected and arm not in groups[key], "unknown or duplicate arm")
        require(r["status"] == "complete" and r["parity"] and r["tokens"] == steps, "incomplete cell")
        require(math.isfinite(r["total_s"]) and r["total_s"] > 0, "invalid timing")
        require(r["output_sha256"] == r["reference_sha256"], "output/reference hash mismatch")
        require(frozen.setdefault(r["root"], r["reference_sha256"]) == r["reference_sha256"],
                "reference changed across repeats")
        groups[key][arm] = r
    require({root for root, _ in groups} == roots, "missing root")
    require(all(set(group) == set(expected) for group in groups.values()), "incomplete matched group")
    results = {}
    for arm, count in expected.items():
        rows = [r for r in cells if r["arm"] == arm]
        require(len(rows) == count, f"arm denominator mismatch: {arm}")
        result = metric(rows, groups, arm)
        summary = saved[arm]
        require(summary["eligible"] and summary["parity_runs"] == count, f"invalid saved result: {arm}")
        require(math.isclose(result["aggregate_speedup"], summary["speedup"], rel_tol=1e-9),
                f"speedup mismatch: {arm}")
        require(math.isclose(result["request_tps"], summary["request_tps"], rel_tol=1e-9),
                f"throughput mismatch: {arm}")
        require(result["accepted"] == summary["accepted"] and result["proposed"] == summary["proposed"],
                f"guess accounting mismatch: {arm}")
        results[arm] = result
    return {
        "steps": steps, "cells": len(cells), "arms": len(expected),
        "roots": len(roots), "root_repeat_groups": len(groups),
        "hash_parity": True, "summary_reproduced": True, "metrics": results,
    }


def audit(directory):
    campaigns = []
    for name, subdir, budgets in (
        ("100m_smoke", "smoke/100m", (16,)),
        ("400m_smoke", "smoke/latest", (16,)),
        ("400m_standard", "standard-400m/latest", (32, 64)),
    ):
        path = directory / subdir
        rows = [json.loads(line) for line in (path / "held.jsonl").read_text(encoding="utf-8").splitlines()]
        require({r["steps"] for r in rows} == set(budgets), "unexpected budget")
        for steps in budgets:
            result = audit_cells(
                [r for r in rows if r["steps"] == steps],
                load_json(path / f"plan-{steps}.json"),
                load_json(path / f"summary-{steps}.json")["summary"],
                steps,
            )
            campaigns.append({"campaign": name, **result})
    return {
        "source_receipt_commit": "535dae9b88cc14dc6b891398c8fb0513977d5f7d",
        "total_held_cells": sum(c["cells"] for c in campaigns),
        "campaigns": campaigns,
        "limits": [
            "Raw receipts are not independent reruns; hashes establish recorded parity only.",
            "First/second-half comparisons also change root mix; host load is not identified causally.",
            "Perfect-draft oracle is diagnostic and cannot be deployed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.receipts)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {report['total_held_cells']} held cells across {len(report['campaigns'])} budgets.")
    for result in report["campaigns"]:
        metric_row = result["metrics"]["fused_adaptive"]
        print(f"{result['campaign']} n={result['steps']}: "
              f"{metric_row['aggregate_speedup']:.4f}x aggregate, "
              f"{metric_row['median_pair_speedup']:.4f}x median paired")


if __name__ == "__main__":
    main()
