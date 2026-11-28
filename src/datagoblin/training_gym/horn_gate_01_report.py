"""Aggregate exact corpus receipts and matched pilot outcomes without torch."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from .horn_gate_01 import digest

ARMS = ("legacy_bag", "legacy_flat", "legacy_reread", "local_one",
        "local_terminal", "local_trace", "local_shuffled")
SEEDS = (137, 163, 211)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_delta(a, b):
    if len(a) != len(b) or len(a) % 2:
        raise ValueError("unaligned paired outcomes")
    values = [(a[i] + a[i+1] - b[i] - b[i+1])/2 for i in range(0, len(a), 2)]
    se = statistics.stdev(values)/math.sqrt(len(values)) if len(values) > 1 else None
    return {"delta": statistics.mean(values), "paired_se": se, "pairs": len(values)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    qual = a.artifacts/"horn-gate-01-qualification"
    manifest = read(qual/"qualification.json")
    gold = {}
    for s in ("train", "dev", "ood"):
        m = manifest["splits"][s]
        gp = qual/f"{s}.gold.jsonl"
        pp = qual/f"{s}.public.jsonl"
        assert sha(gp) == m["gold_sha256"] and sha(pp) == m["public_sha256"]
        rows = [json.loads(line) for line in gp.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == m["rows"]
        assert digest([r["id"] for r in rows]) == m["ids_sha256"]
        assert m["kernel"]["positive_proofs"] == m["kernel"]["negative_refutations"] == len(rows)
        assert m["kernel"]["all_axiom_free"]
        assert all(rows[i]["pair_id"] == rows[i+1]["pair_id"] for i in range(0, len(rows), 2))
        gold[s] = rows
    result = {"schema": "dg.horn_gate01.report.v1", "qualification": manifest,
              "seeds": list(SEEDS), "cells": [], "paired_contrasts": [],
              "promotion": "blocked_pending_compute_matched_and_broader_topology_controls"}
    for seed in SEEDS:
        root = a.artifacts/f"horn-gate-01-seed-{seed}"
        protocol = read(root/"protocol.json")
        assert protocol["seed"] == seed and protocol["data_seed"] == manifest["data_seed"]
        assert protocol["split_ids_sha256"] == {s: m["ids_sha256"] for s,m in manifest["splits"].items()}
        hits = {}
        for arm in ARMS:
            record = read(root/f"{arm}.json")
            assert record["arm"] == arm and record["seed"] == seed
            for s in ("dev", "ood"):
                for k, metrics in record["splits"][s].items():
                    preds = read(root/f"{arm}-{s}-k{k}-predictions.json")
                    assert preds["ids"] == [r["id"] for r in gold[s]]
                    outcomes = [int(y == r["gold"]["target"])
                                for y,r in zip(preds["predictions"], gold[s], strict=True)]
                    assert abs(sum(outcomes)/len(outcomes) - metrics["accuracy"]) < 1e-12
                    hits[(arm,s,k)] = outcomes
            result["cells"].append(record)
        for s in ("dev", "ood"):
            for arm in ("local_terminal", "local_trace", "local_shuffled"):
                for other, k in ((arm,"1"),("local_one","1"),("legacy_bag","1"),
                                 ("legacy_flat","1"),("legacy_reread","12"),
                                 ("local_shuffled","12")):
                    if other == arm and k == "12":
                        continue
                    result["paired_contrasts"].append({"seed": seed, "split": s, "arm": arm,
                        "visits": 12, "control": other, "control_visits": int(k),
                        **paired_delta(hits[(arm,s,"12")], hits[(other,s,k)])})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    lines = ["# HORN-GATE-01: qualified pilot", "",
             f"Kernel-certified states: {sum(m['rows'] for m in manifest['splits'].values())}",
             f"Completed cells: {len(result['cells'])}/21", "",
             "Mean accuracies across three training seeds on shared evaluation pairs.", "",
             "| Arm | K | Dev | Depth OOD |", "|---|---:|---:|---:|"]
    for arm in ARMS:
        records = [r for r in result["cells"] if r["arm"] == arm]
        for k in records[0]["splits"]["dev"]:
            dev = statistics.mean(r["splits"]["dev"][k]["accuracy"] for r in records)
            ood = statistics.mean(r["splits"]["ood"][k]["accuracy"] for r in records)
            lines.append(f"| {arm} | {k} | {dev:.4f} | {ood:.4f} |")
    lines.extend(["", "Pair-level standard errors are conditional on each trained seed.",
                  "Shared test pairs must not be counted as independent across seeds.",
                  "No compute-matched promotion claim: graph models receive parsed graphs;",
                  "legacy models receive lexical input. These are restricted Horn templates.",
                  "Search replay counts applications in an exact synthetic simulator, not live tactic invocations.",
                  "No teacher data or archived evaluation output enters training."])
    summary = "\n".join(lines)+"\n"
    (a.out/"REPORT.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
