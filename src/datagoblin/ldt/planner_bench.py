"""Offline development comparison of active and passive membership acquisition.

No model calls, no training export, no sealed roots. All candidates go through
exactly the same environment-owned proof interface. Output stays operator-local.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from itertools import product
from pathlib import Path
from statistics import mean

from .server import Service
from .service import Investigation


def teacher(seed: int) -> dict:
    rng = random.Random(seed)
    n = 2 + seed % 4
    alphabet = (2, 4, 8)[seed % 3]
    return {"task_id": f"public-planner-{seed}", "version": "1", "split": "dev",
            "state_bound": n + (seed % 7 == 0), "alphabet": alphabet,
            "teacher": {"T": [[rng.randrange(n) for _ in range(alphabet)] for _ in range(n)],
                        "Y": [rng.randrange(2) for _ in range(n)], "start": rng.randrange(n)}}


def run(config: dict, budget: int, mode: str, path: Path) -> dict:
    inv = Investigation({**config, "query_budget": budget, "tool_budget": 1024}, path)
    svc = Service(inv)
    passive = (w for length in range(inv.max_length + 1)
               for w in product(range(inv.alphabet), repeat=length))
    start = time.perf_counter_ns()
    # Planner invoked in both arms; only the query-selection decision changes.
    # One verifier attempt after the table is ready; never read private teacher.
    while inv.calls < inv.max_calls - 2:
        plan = svc.call("ldt_learn_plan", {"limit": 16})
        if plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                svc.call("ldt_submit_cover", {
                    "representatives": plan["representatives"], "suffixes": plan["suffixes"],
                })
            else:
                svc.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
            if inv.state != "verified":
                raise RuntimeError("planner proposed rejected proof")
            break
        if plan["status"] != "needs_evidence":
            break
        words = plan["words"]
        if mode == "passive":
            remaining = min(16, budget - len(inv.ledger))
            words = [list(next(passive)) for _ in range(remaining)]
        if not words:
            break
        svc.call("ldt_query", {"words": words})
    if inv.state == "open":
        svc.call("ldt_abstain", {})
    elapsed = time.perf_counter_ns() - start
    return {"task_id": config["task_id"], "bound": config["state_bound"], "alphabet": config["alphabet"],
            "budget": budget, "mode": mode, "verified": inv.state == "verified",
            "proof_type": inv.outcome.get("proof_type"), "queries": len(inv.ledger), "symbols": inv.symbols,
            "tool_calls": inv.calls, "elapsed_ns": elapsed, "metrics": dict(inv.metrics)}


def benchmark(count: int = 96) -> dict:
    rows = []
    with tempfile.TemporaryDirectory(prefix="ldt-planner-dev-") as directory:
        root = Path(directory)
        for seed in range(41001, 41001 + count):
            config = teacher(seed)
            for budget in (64, 256, 512):
                for mode in ("active", "passive"):
                    rows.append(run(config, budget, mode, root / f"{seed}-{budget}-{mode}"))
    summary = []
    for budget in (64, 256, 512):
        for mode in ("active", "passive"):
            values = [r for r in rows if r["budget"] == budget and r["mode"] == mode]
            solved = [r for r in values if r["verified"]]
            summary.append({"budget": budget, "mode": mode, "cases": len(values), "verified": len(solved),
                            "mean_queries": mean(r["queries"] for r in values),
                            "mean_symbols": mean(r["symbols"] for r in values),
                            "mean_elapsed_ms": mean(r["elapsed_ns"] for r in values) / 1e6,
                            "mean_planner_ms": mean(r["metrics"]["planner_ns"] for r in values) / 1e6,
                            "mean_solved_queries": mean(r["queries"] for r in solved) if solved else None})
    return {"evidence": "exposed synthetic development; generated roots may have equivalent behavior",
            "roots": count, "summary": summary, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=96, choices=range(1, 97))
    args = parser.parse_args()
    result = benchmark(args.count)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"roots": result["roots"], "summary": result["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
