"""DG-META-01: bounded offline research-policy development fixture."""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import deque

ARMS = ("sync", "forward", "reverse", "alternate", "frontier")
TRAIN = ("chain", "branch")
HOLDOUT = ("layered", "cyclic")


def problem(family, seed, index):
    rng = random.Random(f"dg-meta-01:{family}:{seed}:{index}")
    n = rng.randint(12, 32)
    edges = [(i, i + 1) for i in range(n - 1)]
    if family == "branch":
        edges = [(rng.randrange(i), i) for i in range(1, n)]
        edges += [(i, j) for i in range(n) for j in range(i + 2, n) if rng.random() < 0.08]
    if family == "layered":
        edges += [(i, j) for i in range(n) for j in range(i + 2, min(n, i + 6)) if rng.random() < 0.5]
    if family == "cyclic":
        edges += [(i, j) for i in range(n) for j in range(n) if i != j and rng.random() < 0.08]
    order = list(range(n))
    mode = rng.randrange(3)
    if mode == 1:
        order.reverse()
    elif mode == 2:
        rng.shuffle(order)
    graph = sorted({(order[i], order[j], rng.randint(1, 9)) for i, j in edges})
    cap = max(1, int(len(graph) * rng.choice((0.5, 1.0, 1.5, 2.0))))
    return n, order[0], graph, cap


def exact(n, root, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    d = [math.inf] * n
    d[root] = 0
    queue = [(0, root)]
    while queue:
        cost, u = heapq.heappop(queue)
        if cost == d[u]:
            for v, w in adj[u]:
                if cost + w < d[v]:
                    d[v] = cost + w
                    heapq.heappush(queue, (d[v], v))
    return d


def execute(p, arm):
    n, root, edges, cap = p
    d = [math.inf] * n
    d[root] = 0
    visits = 0
    if arm == "frontier":
        adj = [[] for _ in range(n)]
        for u, v, w in edges:
            adj[u].append((v, w))
        queue = deque([root])
        pending = {root}
        while queue and visits < cap:
            u = queue.popleft()
            pending.remove(u)
            for v, w in adj[u]:
                if visits == cap:
                    break
                visits += 1
                if d[u] + w < d[v]:
                    d[v] = d[u] + w
                    if v not in pending:
                        queue.append(v)
                        pending.add(v)
    elif arm in ARMS:
        sweep = 0
        while visits < cap:
            before = d.copy()
            reverse = arm == "reverse" or (arm == "alternate" and sweep % 2)
            for u, v, w in reversed(edges) if reverse else edges:
                if visits == cap:
                    break
                visits += 1
                source = before if arm == "sync" else d
                d[v] = min(d[v], source[u] + w)
            if d == before:
                break
            sweep += 1
    else:
        raise ValueError("unknown arm")
    target = exact(n, root, edges)
    reachable = [i for i in range(n) if i != root and target[i] < math.inf]
    score = sum(d[i] == target[i] for i in reachable) / len(reachable)
    return score, visits


def features(p):
    n, root, edges, cap = p
    return (n / 32, root / n, len(edges) / n / 5,
            sum(u < v for u, v, _ in edges) / len(edges), cap / len(edges) / 2)


def training(seed, roots):
    rows = []
    for family in TRAIN:
        for i in range(roots):
            p = problem(family, seed, i)
            rows.append((features(p), {arm: execute(p, arm)[0] for arm in ARMS}))
    return rows


def action(x, receipts, rows, adaptive):
    """Nearest-neighbor expected improvement from public features and optional receipts."""
    def distance(row):
        y, outcomes = row
        dist = sum((a - b) ** 2 for a, b in zip(x, y, strict=True))
        if adaptive:
            dist += sum((value - outcomes[arm]) ** 2 for arm, value in receipts.items())
        return dist

    neighbors = sorted(rows, key=distance)[:16]
    incumbent = max(receipts.values(), default=0.0)
    return max((arm for arm in ARMS if arm not in receipts),
               key=lambda arm: sum(max(0.0, outcomes[arm] - incumbent) for _, outcomes in neighbors))


def episode(p, policy, rows, rng, trials=2):
    receipts = {}
    total = 0
    x = features(p)
    for _ in range(trials):
        remaining = [arm for arm in ARMS if arm not in receipts]
        if policy == "random":
            arm = rng.choice(remaining)
        elif policy == "fixed":
            arm = next(a for a in ("frontier", "forward", "reverse", "alternate", "sync") if a in remaining)
        elif policy == "direction":
            preferred = "forward" if x[3] >= 0.5 else "reverse"
            arm = preferred if preferred in remaining else "frontier"
        elif policy in ("static", "adaptive"):
            arm = action(x, receipts, rows, policy == "adaptive")
        else:
            raise ValueError("unknown policy")
        value, visits = execute(p, arm)
        receipts[arm] = value
        total += visits
    return max(receipts.values()), total, receipts


def report(train_seed, eval_seed, roots):
    if not 1 <= roots <= 512 or train_seed == eval_seed:
        raise ValueError("require distinct seeds and 1-512 roots")
    rows = training(train_seed, roots)
    result = {}
    for family in (*TRAIN, *HOLDOUT):
        group = {}
        for policy in ("random", "fixed", "direction", "static", "adaptive"):
            quality = regret = hits = visits = 0.0
            for i in range(roots):
                p = problem(family, eval_seed, i)
                ceiling = max(execute(p, arm)[0] for arm in ARMS)
                value, work, _ = episode(p, policy, rows, random.Random(f"{eval_seed}:{family}:{i}"))
                quality += value
                regret += ceiling - value
                hits += value == ceiling
                visits += work
            group[policy] = dict(quality=quality / roots, regret=regret / roots,
                                 hits=int(hits), mean_visits=visits / roots)
        result[family] = group
    return {"schema": "dg-meta-01.dev.v1", "roots_per_family": roots, "trials": 2,
            "promotion_authorized": False, "results": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seed", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--roots", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(report(args.train_seed, args.eval_seed, args.roots), indent=2))


if __name__ == "__main__":
    main()
