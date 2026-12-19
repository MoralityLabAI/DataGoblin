"""Operator-local matched LDT controller-option benchmark; no model or promotion."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from training.rlt_gym.ldt35.gym import Machine

from .joint_bench import task
from .rollout_audit import semantic_fingerprint
from .server import Service
from .service import Investigation

ACTIONS = ("abstain", "cold", "proposal", "repair", "local_edit", "adaptive", "acquire")
PRICES = {0: 1, 100: 4, 1000: 16}
BUDGETS = (64, 256, 512)
REWARD = 1000


def public_state(inv):
    """Only information available through status and evidence; omit IDs and timing."""
    ledger = sorted(inv.ledger.items())
    proposal = inv.proposal
    mismatch = 0
    if proposal is not None:
        machine = Machine.parse(proposal, inv.alphabet, inv.bound)
        mismatch = sum(machine.reply(w) != reply for w, reply in ledger)
    return {
        "bound": inv.bound, "alphabet": inv.alphabet, "budget": inv.budget,
        "symbol_budget": inv.symbol_budget, "max_word_length": inv.max_length,
        "price": inv.query_price_us, "remaining_queries": inv._remaining()[0],
        "remaining_symbols": inv._remaining()[1], "remaining_tools": inv.max_calls - inv.calls,
        "local_probes": inv.metrics["local_probe_recommendations"], "proposal": proposal,
        "ledger": [[list(w), reply] for w, reply in ledger], "mismatch": mismatch,
    }


def open_worker(config, path):
    inv = Investigation(config, path)
    return inv, Service(inv)


def prefix_events(config, path):
    """Empty prefix and one common paid cold acquisition, when available."""
    inv, svc = open_worker(config, path)
    prefixes = [([], public_state(inv))]
    args = {"strategy": "cold", "limit": 8}
    plan = svc.call("ldt_portfolio_plan", args)
    if plan["status"] == "needs_evidence" and plan["words"]:
        query = {"words": plan["words"]}
        svc.call("ldt_query", query)
        prefixes.append(([("ldt_portfolio_plan", args), ("ldt_query", query)], public_state(inv)))
    return prefixes


def extra_words(state, limit=4):
    """Independent shortlex acquisition control, strictly from public information."""
    seen = {tuple(w) for w, _ in state["ledger"]}
    remaining = state["remaining_symbols"]
    cap = min(limit, state["remaining_queries"])
    words = []
    if cap <= 0:
        return words
    for length in range(min(state["max_word_length"], remaining) + 1):
        for w in product(range(state["alphabet"]), repeat=length):
            if len(w) > remaining:
                return words
            if w in seen:
                continue
            words.append(list(w))
            remaining -= length
            if len(words) == cap:
                return words
    return words


def utility(result, price):
    """Predeclared dimensionless utility; price is a scenario, not wall time."""
    return (
        REWARD * int(result["verified"])
        - PRICES[price] * result["queries"]
        - result["symbols"]
        - 2 * result["tools"]
    )


def run_arm(config, events, expected, action, path):
    if action not in ACTIONS:
        raise ValueError("unknown controller action")
    inv, svc = open_worker(config, path)
    for name, args in events:
        svc.call(name, args)
    if public_state(inv) != expected:
        raise RuntimeError("counterfactual prefix mismatch")
    initial = len(inv.ledger), inv.symbols, inv.calls
    extra = 0
    if action == "acquire" and inv.max_calls - inv.calls >= 2:
        words = extra_words(expected)
        if words:
            svc.call("ldt_query", {"words": words})
            extra = len(words)
    if action != "abstain":
        strategy = "adaptive" if action == "acquire" else action
        for _ in range(256):
            # Reserve an explicit terminal abstention, even after a failed proof.
            if inv.max_calls - inv.calls < 3:
                break
            plan = svc.call("ldt_portfolio_plan", {"strategy": strategy, "limit": 16})
            if plan["status"] == "needs_evidence" and plan["words"]:
                words = [tuple(w) for w in plan["words"]]
                if len(set(words)) != len(words) or set(words) & inv.ledger.keys():
                    raise RuntimeError("planner proposed duplicate membership")
                svc.call("ldt_query", {"words": plan["words"]})
            elif plan["status"] == "ready":
                if plan["proof_type"] == "cover":
                    svc.call("ldt_submit_cover", {"representatives": plan["representatives"],
                                                 "suffixes": plan["suffixes"]})
                elif plan["proof_type"] == "conformance":
                    svc.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
                else:
                    raise RuntimeError("unknown proof type")
                break
            else:
                break
    if inv.state == "open":
        svc.call("ldt_abstain", {})
    if inv.state not in {"verified", "abstained"}:
        raise RuntimeError("invalid terminal state")
    if any(x < 0 for x in inv._remaining()) or inv.calls > inv.max_calls:
        raise RuntimeError("resource budget exceeded")
    result = {
        "verified": inv.state == "verified",
        "queries": len(inv.ledger) - initial[0], "symbols": inv.symbols - initial[1],
        "tools": inv.calls - initial[2], "extra_acquisition": extra,
        "rejected_proofs": inv.metrics["rejected_submissions"],
        "total_queries": len(inv.ledger), "total_symbols": inv.symbols, "total_tools": inv.calls,
    }
    return {**result, "utility": utility(result, expected["price"])}


def feature_keys(s):
    """Hierarchical, public-only bins. No family, seed, fingerprint or future labels."""
    known = len(s["ledger"])
    mismatch = min(2, s["mismatch"])
    remaining = s["remaining_queries"]
    return (
        ("full", s["price"], s["budget"], s["bound"], s["alphabet"], int(known > 0), mismatch,
         remaining // 32, s["remaining_symbols"] // 256, s["remaining_tools"] // 16),
        ("medium", s["price"], s["budget"], s["bound"], int(known > 0), mismatch),
        ("coarse", s["price"], s["budget"], int(known > 0), mismatch),
        ("price", s["price"]),
        ("global",),
    )


def split_groups(roots):
    groups = sorted(set(roots))
    if len(groups) < 2:
        raise ValueError("need at least two distinct semantic groups")
    return set(groups[::4])


def fit(rows):
    """Fit group-balanced mean option utility on development-fit groups only."""
    per_group = defaultdict(list)
    for row in rows:
        for key in feature_keys(row["state"]):
            for action in ACTIONS:
                per_group[key, action, row["group"]].append(row["arms"][action]["utility"])
    pools = defaultdict(list)
    for (key, action, _), values in per_group.items():
        pools[key, action].append(mean(values))
    return {k: (len(v), mean(v)) for k, v in pools.items()}


def choose(model, state):
    for key in feature_keys(state):
        required = 1 if key == ("global",) else 3
        if all(model.get((key, a), (0, 0))[0] >= required for a in ACTIONS):
            return max(ACTIONS, key=lambda a: model[key, a][1])
    return "abstain"


def evaluate(rows, model):
    policies = (*ACTIONS, "learned", "oracle")
    out = {}
    for policy in policies:
        grouped = defaultdict(list)
        counts = defaultdict(int)
        for row in rows:
            arms = row["arms"]
            best = max(ACTIONS, key=lambda a, arms=arms: arms[a]["utility"])
            selected = (choose(model, row["state"]) if policy == "learned" else
                        best if policy == "oracle" else policy)
            arm = arms[selected]
            counts[selected] += 1
            grouped[row["group"]].append({
                **{k: arm[k] for k in ("utility", "verified", "queries", "symbols", "tools")},
                "regret": arms[best]["utility"] - arm["utility"],
            })
        fields = ("utility", "verified", "queries", "symbols", "tools", "regret")
        out[policy] = {
            "groups": len(grouped), "decisions": len(rows), "selected": dict(counts),
            **{k: mean(mean(r[k] for r in v) for v in grouped.values()) for k in fields},
        }
    return out


def benchmark(count=32, budgets=BUDGETS, prices=tuple(PRICES)):
    if not 2 <= count <= 96 or not budgets or not prices:
        raise ValueError("invalid panel size")
    if set(budgets) - set(BUDGETS) or set(prices) - PRICES.keys():
        raise ValueError("invalid cost or budget")
    configs = [task(seed) for seed in range(46001, 46001 + count)]
    groups = [semantic_fingerprint(cfg) for cfg in configs]
    holdout = split_groups(groups)
    rows = []
    generation_queries = 0
    with tempfile.TemporaryDirectory(prefix="ldt-controller-dev-") as directory:
        root = Path(directory)
        for index, (cfg, group) in enumerate(zip(configs, groups, strict=True)):
            for budget, price in product(budgets, prices):
                config = {**cfg, "query_budget": budget, "query_price_us": price,
                          "symbol_budget": 8 * budget, "tool_budget": 128}
                cell = root / f"{index}-{budget}-{price}"
                prefixes = prefix_events(config, cell / "prefix")
                generation_queries += len(prefixes[-1][1]["ledger"])
                for prefix, (events, state) in enumerate(prefixes):
                    arms = {a: run_arm(config, events, state, a, cell / f"{prefix}-{a}") for a in ACTIONS}
                    rows.append({"group": group, "state": state, "arms": arms})
    train = [r for r in rows if r["group"] not in holdout]
    test = [r for r in rows if r["group"] in holdout]
    model = fit(train)
    return {
        "schema": "ldt.controller-bench.v1", "evidence": "exposed synthetic grouped development",
        "roots": count, "fit_groups": len(set(groups) - holdout), "heldout_groups": len(holdout),
        "fit_decisions": len(train), "heldout_decisions": len(test), "branches": len(rows) * len(ACTIONS),
        "offline_membership_queries": generation_queries + sum(
            a["total_queries"] for r in rows for a in r["arms"].values()
        ),
        "heldout": evaluate(test, model),
        "by_cell": [
            {"budget": b, "price": p, "policies": evaluate(
                [r for r in test if r["state"]["budget"] == b and r["state"]["price"] == p], model)}
            for b, p in product(budgets, prices)
        ],
        "training_ready": False, "promotion_eligible": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, choices=range(2, 97), default=32)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS, default=BUDGETS)
    p.add_argument("--prices", nargs="+", type=int, choices=tuple(PRICES), default=tuple(PRICES))
    args = p.parse_args()
    result = benchmark(args.count, tuple(dict.fromkeys(args.budgets)), tuple(dict.fromkeys(args.prices)))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
