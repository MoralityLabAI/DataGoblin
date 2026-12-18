"""Exposed development comparison of warm conformance, cover repair and cold learning.

Outputs are operator-local; never a training or promotion receipt. Each mode
uses the same independent environment verifier and actual resource budgets.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import tempfile
import time
from pathlib import Path
from statistics import mean

from .planner_bench import teacher
from .server import Service
from .service import Investigation


def task(seed: int) -> dict:
    config = teacher(seed)
    rng = random.Random(seed + 92011)
    source = config["teacher"]
    n, alphabet = len(source["Y"]), config["alphabet"]
    proposal = copy.deepcopy(source)
    family = ("correct", "one_cell", "unrelated")[(seed // 3) % 3]
    if family == "one_cell":
        i, j = rng.randrange(n), rng.randrange(alphabet)
        proposal["T"][i][j] = (proposal["T"][i][j] + 1 + rng.randrange(n - 1)) % n
    elif family == "unrelated":
        proposal = {"T": [[rng.randrange(n) for _ in range(alphabet)] for _ in range(n)],
                    "Y": [rng.randrange(2) for _ in range(n)], "start": rng.randrange(n)}
    # This generator exposes a controlled donor to the planner by design.
    # The teacher and its actual labels remain private to the worker.
    return {**config, "task_id": f"public-portfolio-{seed}", "proposal": proposal,
            "proposal_family": family}


def run(config, budget, strategy, path):
    inv = Investigation({**config, "query_budget": budget, "tool_budget": 1024}, path)
    svc = Service(inv)
    start = time.perf_counter_ns()
    routes = {}
    for _ in range(256):
        plan = svc.call("ldt_portfolio_plan", {"strategy": strategy, "limit": 16})
        route = plan["route"]
        routes[route] = routes.get(route, 0) + 1
        if plan["status"] == "needs_evidence":
            if not plan["words"]:
                raise RuntimeError("empty acquisition plan")
            svc.call("ldt_query", {"words": plan["words"]})
        elif plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                svc.call("ldt_submit_cover", {"representatives": plan["representatives"],
                                              "suffixes": plan["suffixes"]})
            else:
                svc.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
            if inv.state != "verified":
                raise RuntimeError("portfolio proof rejected")
            break
        else:
            break
    if inv.state == "open":
        svc.call("ldt_abstain", {})
    return {"task_id": config["task_id"], "family": config["proposal_family"], "strategy": strategy,
            "budget": budget, "verified": inv.state == "verified", "queries": len(inv.ledger),
            "symbols": inv.symbols, "elapsed_ns": time.perf_counter_ns() - start,
            "routes": routes, "proof_type": inv.outcome.get("proof_type"), "metrics": dict(inv.metrics)}


def benchmark(count=96):
    rows = []
    with tempfile.TemporaryDirectory(prefix="ldt-portfolio-dev-") as directory:
        root = Path(directory)
        for seed in range(42001, 42001 + count):
            config = task(seed)
            for budget in (64, 256, 512):
                modes = ["cold", "proposal", "repair"]
                random.Random(seed + budget).shuffle(modes)
                for strategy in modes:
                    rows.append(run(config, budget, strategy, root / f"{seed}-{budget}-{strategy}"))
    summary = []
    for budget in (64, 256, 512):
        for strategy in ("cold", "proposal", "repair"):
            for family in ("all", "correct", "one_cell", "unrelated"):
                values = [r for r in rows if r["budget"] == budget and r["strategy"] == strategy
                          and (family == "all" or family == r["family"])]
                if not values:
                    continue
                summary.append({"budget": budget, "strategy": strategy, "family": family,
                                "cases": len(values), "verified": sum(r["verified"] for r in values),
                                "queries": mean(r["queries"] for r in values),
                                "symbols": mean(r["symbols"] for r in values),
                                "elapsed_ms": mean(r["elapsed_ns"] for r in values) / 1e6,
                                "planner_ms": mean(r["metrics"]["portfolio_ns"] for r in values) / 1e6})
    return {"evidence": "exposed synthetic development; possibly equivalent teacher behaviors",
            "roots": count, "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 97), default=96)
    args = parser.parse_args()
    result = benchmark(args.count)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"roots": result["roots"], "summary": result["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
