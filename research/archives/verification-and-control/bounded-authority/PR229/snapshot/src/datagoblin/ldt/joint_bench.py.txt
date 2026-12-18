"""Matched public development benchmark for state-cover acquisition variants."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from statistics import mean

from training.rlt_gym.ldt35.gym import Machine, Session

from .dispatch import dispatch_plan
from .joint import joint_plan
from .local_repair import portfolio_plan as local_plan
from .planner_bench import teacher
from .service import equivalent

MODES = ("cold", "proposal", "repair", "short_cover", "joint", "local_full",
         "local_ledger_cap", "local_edit", "adaptive_0", "adaptive_100", "adaptive_1000")


def task(seed):
    config = teacher(seed)
    rng = random.Random(seed + 39271)
    target = config["teacher"]
    n, a = len(target["Y"]), config["alphabet"]
    family = ("correct", "one_cell", "unrelated")[(seed // 3) % 3]
    proposal = copy.deepcopy(target)
    if family == "one_cell":
        i, j = rng.randrange(n), rng.randrange(a)
        proposal["T"][i][j] = (proposal["T"][i][j] + 1 + rng.randrange(n - 1)) % n
    elif family == "unrelated":
        proposal = {"T": [[rng.randrange(n) for _ in range(a)] for _ in range(n)],
                    "Y": [rng.randrange(2) for _ in range(n)], "start": rng.randrange(n)}
    return {**config, "proposal": proposal, "family": family}


def run(config, budget, mode):
    a, n = config["alphabet"], config["state_bound"]
    target = Machine.parse(config["teacher"], a, n)
    session = Session(config["teacher"], n, a, budget, 64)
    ledger = {}
    symbols = 0
    local_queries = 0
    routes = {}
    proof_type = None
    verified = False
    start = time.perf_counter_ns()
    planner_ns = 0
    for turn in range(1, 513):
        turns = turn
        args = dict(alphabet=a, bound=n, max_length=64, remaining_queries=budget - len(ledger),
                    remaining_symbols=32768 - symbols, limit=16)
        before = time.perf_counter_ns()
        if mode == "local_full":
            result = local_plan(ledger, proposal=config["proposal"], strategy="repair", membership_cost_us=100,
                                local_queries=local_queries, **args)
            route = result["strategy"]
            if result.get("phase") == "distinguish":
                local_queries += len(result["words"])
        else:
            fn = joint_plan if mode in {"short_cover", "joint"} else dispatch_plan
            strategy = mode
            if mode.startswith("adaptive_"):
                strategy = "adaptive"
            elif mode == "local_ledger_cap":
                strategy = "local_edit"
            price = int(mode.split("_")[-1]) if strategy == "adaptive" else 1000
            extra = {} if fn is joint_plan else {"local_queries": len(ledger) if mode == "local_ledger_cap"
                                                else local_queries}
            result = fn(ledger, config["proposal"], strategy=strategy, query_price_us=price,
                        initial_budget=budget, **args, **extra)
            route = result["route"]
            if result.get("phase") == "distinguish":
                local_queries += len(result["words"])
        planner_ns += time.perf_counter_ns() - before
        routes[route] = routes.get(route, 0) + 1
        if result["status"] == "needs_evidence":
            words = [tuple(w) for w in result["words"]]
            assert words and len(set(words)) == len(words)
            for w in words:
                assert w not in ledger
                ledger[w] = session.query(w)
                symbols += len(w)
            assert len(ledger) <= budget and symbols <= 32768
        elif result["status"] == "ready":
            proof_type = result["proof_type"]
            proof = {"type": proof_type}
            if proof_type == "cover":
                proof.update(representatives=result["representatives"], suffixes=result["suffixes"])
            else:
                proof["hyp"] = result["hypothesis"]
            outcome = session.submit(proof)
            assert outcome.verified and outcome.compiled is not None, (mode, config["task_id"], proof)
            assert equivalent(outcome.compiled, target)
            verified = True
            break
        else:
            break
    elapsed = time.perf_counter_ns() - start
    return {"mode": mode, "family": config["family"], "task_id": config["task_id"],
            "budget": budget, "verified": verified, "queries": len(ledger), "symbols": symbols,
            "elapsed_ns": elapsed, "planner_ns": planner_ns, "routes": routes, "proof_type": proof_type,
            "turns": turns}


def benchmark(start, count):
    rows = []
    for seed in range(start, start + count):
        cfg = task(seed)
        for budget in (64, 256, 512):
            order = list(MODES)
            random.Random(seed * budget).shuffle(order)
            for mode in order:
                rows.append(run(cfg, budget, mode))
    summary = []
    for budget in (64, 256, 512):
        for mode in MODES:
            for family in ("all", "correct", "one_cell", "unrelated"):
                subset = [r for r in rows if r["budget"] == budget and r["mode"] == mode
                          and (family == "all" or family == r["family"])]
                if subset:
                    summary.append({"budget": budget, "mode": mode, "family": family, "cases": len(subset),
                                    "verified": sum(r["verified"] for r in subset),
                                    "queries": mean(r["queries"] for r in subset),
                                    "symbols": mean(r["symbols"] for r in subset),
                                    "elapsed_us": mean(r["elapsed_ns"] for r in subset) / 1000,
                                    "planner_us": mean(r["planner_ns"] for r in subset) / 1000})
    return {"evidence": "exposed finite development, no model inference or sealed roots",
            "roots": count, "summary": summary, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, choices=range(1, 97), default=96)
    p.add_argument("--panel", choices=("dev", "fresh", "dispatch", "final"), default="fresh")
    a = p.parse_args()
    result = benchmark({"dev": 43001, "fresh": 43201, "dispatch": 43401, "final": 43601}[a.panel], a.count)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"roots": result["roots"], "summary": [r for r in result["summary"] if r["family"] == "all"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
