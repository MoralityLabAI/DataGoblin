"""GENESIS development receipt analysis: paired contrasts clustered by root.

Consumes local result.json outputs only; no provider calls or model promotion.
Intervals are descriptive, conditional on the realized training runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

VERSION = "genesis-analysis.v1"
MAX_BYTES = 32 * 1024 * 1024
# (strata, within-root observation keys, primary metric, named contrasts)
# A contrast is candidate minus comparator, or a difference in differences.
SPECS = {
    "01": (("family", "effort"), ("root", "effort"), "correct", {
        "direct_vs_base": {"teacher_direct": 1, "base": -1},
        "certificate_vs_direct": {"same_root_certificate": 1, "teacher_direct": -1},
        "selection_vs_random": {"teacher_direct": 1, "random_oracle_direct": -1},
    }),
    "02": (("depth",), ("root",), "utility", {
        "trained_low_vs_base_low": {"trained:0.1": 1, "base:0.1": -1},
        "trained_high_vs_base_high": {"trained:0.9": 1, "base:0.9": -1},
        "trained_low_vs_greedy": {"trained:0.1": 1, "one_step": -1},
        "trained_low_vs_entropy": {"trained:0.1": 1, "entropy": -1},
    }),
    "03": (("distractors",), ("root",), "correct", {
        "trained_vs_base_compressor": {"trained_compressor": 1, "base_compressor": -1},
        "trained_vs_full": {"trained_compressor": 1, "full": -1},
        "trained_vs_exact": {"trained_compressor": 1, "exact": -1},
    }),
    "04": (("cohort", "hops", "shared_new", "replayed_old"), ("root", "query"), "correct", {
        "replay_vs_filler_after": {"replay:after": 1, "filler:after": -1},
        "replay_vs_filler_change": {"replay:after": 1, "replay:before": -1,
                                   "filler:after": -1, "filler:before": 1},
        "new_only_vs_replay_after": {"new_only:after": 1, "replay:after": -1},
    }),
    "05": (("panel", "family", "band"), ("root",), "correct", {
        "affine_vs_base": {"affine": 1, "base": -1},
        "pointer_vs_base": {"pointer": 1, "base": -1},
        "mixed_vs_base": {"mixed": 1, "base": -1},
        "certificate_vs_mixed": {"mixed_certificate": 1, "mixed": -1},
    }),
    "06": (("family", "band"), ("root",), "correct", {
        "failure_vs_uniform": {"failure_first": 1, "uniform": -1},
        "failure_vs_success": {"failure_first": 1, "success_first": -1},
        "failure_vs_base": {"failure_first": 1, "base": -1},
    }),
    "07": (("family",), ("root",), "utility", {
        "trained_vs_base_router": {"trained_router": 1, "base_router": -1},
        "trained_vs_matched_random": {"trained_router": 1, "matched_random:trained_router": -1},
        "trained_vs_keep": {"trained_router": 1, "keep": -1},
        "trained_vs_always": {"trained_router": 1, "always": -1},
    }),
    "08": (("domain", "band"), ("root", "domain"), "correct", {
        "array_vs_base": {"array": 1, "base": -1},
        "graph_vs_base": {"graph": 1, "base": -1},
        "mixed_vs_base": {"mixed": 1, "base": -1},
        "mixed_vs_array": {"mixed": 1, "array": -1},
        "mixed_vs_graph": {"mixed": 1, "graph": -1},
    }),
}
OPTIONAL_METRICS = {
    "01": ("output_tokens",),
    "02": ("regret", "optimal"),
    "03": ("reader_input", "reader_output"),
    "04": ("output_tokens",),
    "05": ("output_tokens",),
    "06": ("output_tokens",),
    "07": ("correct", "generated_tokens", "input_tokens"),
    "08": ("output_tokens", "input_tokens"),
}


def percentile(sorted_values, p):
    index = p * (len(sorted_values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def interval(values, replicates=2000, seed=20261130):
    if not values:
        raise ValueError("empty contrast")
    result = {"mean_delta": statistics.fmean(values), "independent_roots": len(values),
              "bootstrap_95": None}
    if len(values) >= 4:
        rng = random.Random(seed)
        means = sorted(statistics.fmean(rng.choices(values, k=len(values)))
                       for _ in range(replicates))
        result["bootstrap_95"] = [percentile(means, 0.025), percentile(means, 0.975)]
    return result


def numeric(row, metric):
    value = row.get(metric)
    if type(value) not in (int, float, bool) or not math.isfinite(value):
        raise ValueError("missing or invalid metric: " + metric)
    return float(value)


def compare(rows, keys, weights, metric, replicates):
    by_arm = {arm: {} for arm in weights}
    for row in rows:
        arm = row["arm"]
        if arm in by_arm:
            key = tuple(row[k] for k in keys)
            if key in by_arm[arm]:
                raise ValueError("duplicate arm/observation identity")
            by_arm[arm][key] = numeric(row, metric)
    all_keys = set().union(*(set(v) for v in by_arm.values()))
    shared = set.intersection(*(set(v) for v in by_arm.values()))
    if all_keys != shared or not shared:
        return {"status": "incomplete_pairing", "union_observations": len(all_keys),
                "paired_observations": len(shared),
                "arm_counts": {k: len(v) for k, v in by_arm.items()}}
    # Average repeated presentations within a latent root before bootstrapping.
    by_root = defaultdict(list)
    for key in sorted(shared):
        by_root[key[0]].append(sum(weight * by_arm[arm][key] for arm, weight in weights.items()))
    root_means = [statistics.fmean(vals) for _, vals in sorted(by_root.items())]
    result = interval(root_means, replicates)
    result.update({"status": "complete", "paired_observations": len(shared),
                   "positive_roots": sum(v > 0 for v in root_means),
                   "negative_roots": sum(v < 0 for v in root_means),
                   "tie_roots": sum(v == 0 for v in root_means),
                   "weights": weights})
    return result


def analyze(study, result, replicates=2000):
    if study not in SPECS or not 100 <= replicates <= 10000:
        raise ValueError("invalid analysis parameters")
    report = {"schema": VERSION, "study": study, "run_status": result.get("status"),
              "confirmation": False, "replicates": replicates, "contrasts": []}
    if result.get("status") != "complete":
        return report
    strata, keys, primary, contrasts = SPECS[study]
    rows = result.get("records")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 20000:
        raise ValueError("invalid record count")
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("root"), str) or not isinstance(row.get("arm"), str):
            raise ValueError("invalid record identity")
        if any(k not in row for k in (*strata, *keys)):
            raise ValueError("missing pairing/stratification identity")
        key = (row["arm"], *(row[k] for k in keys))
        if key in seen:
            raise ValueError("duplicate record identity")
        seen.add(key)
        group = tuple(row[k] for k in strata)
        groups[group].append(row)
    # Complete strata and a pooled root-clustered result. Pooled GEN-04 and
    # GEN-08 weights presentations within each root equally, not domains.
    partitions = [(None, rows), *sorted(groups.items())]
    for group, data in partitions:
        scope = {} if group is None else dict(zip(strata, group, strict=True))
        for name, weights in contrasts.items():
            if sum(weights.values()) != 0:
                raise ValueError("contrast weights must sum to zero")
            for metric in (primary, *OPTIONAL_METRICS[study]):
                outcome = compare(data, keys, weights, metric, replicates)
                report["contrasts"].append({"contrast": name, "stratum": scope,
                                            "metric": metric, **outcome})
    # Ensure a row-level input digest is reproducible without retaining model output.
    report["record_count"] = len(rows)
    report["root_count"] = len({row["root"] for row in rows})
    report["notes"] = [
        "Descriptive development intervals; no multiplicity correction.",
        "One realized training seed per arm; intervals do not cover training variability.",
        "Incomplete pairings have no estimate; insufficient-data campaigns remain visible.",
        "Positive delta means larger metric, including costs and regret.",
    ]
    return report


def load_result(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("result file exceeds bounded size")
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError("result file exceeds bounded size")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("result must be a JSON object")
    return result, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=sorted(SPECS), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output path must be fresh")
    data, source = load_result(args.result)
    report = analyze(args.study, data, args.replicates)
    report["source_sha256"] = source
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
