"""Original candidate-only stateful games and checked combinatorial reasoning."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import random
import tempfile
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

NAMESPACE = "aleph-checked-reasoning-games-v3-20261130"
SEED = 202611301610
GAMES = "games_verified_synthetic"
FRONTIER = "frontier_reasoning"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def need(test, message):
    if not test:
        raise ValueError(message)


def shortest(start, goal, moves, minimum):
    """Queue-based predecessor search, then independent layer-set closure and replay."""
    pred = {start: None}
    q = deque([start])
    end = None
    while q:
        s = q.popleft()
        if goal(s):
            end = s
            break
        for t in moves(s):
            if t not in pred:
                pred[t] = s
                q.append(t)
    if end is None:
        return None
    path = [end]
    while pred[path[-1]] is not None:
        path.append(pred[path[-1]])
    path.reverse()
    distance = len(path) - 1
    if distance < minimum:
        return None
    reached, layer = {start}, {start}
    widths = [1]
    for _ in range(distance):
        need(not any(goal(s) for s in layer), "earlier goal")
        layer = {t for s in layer for t in moves(s)} - reached
        reached.update(layer)
        widths.append(len(layer))
    need(any(goal(s) for s in layer), "missing minimal goal")
    need(all(t in set(moves(s)) for s, t in zip(path, path[1:])), "illegal replay")
    need(goal(path[-1]), "incorrect terminal state")
    return path, widths


def adjacent(p):
    x, y = p
    return ((x - 1, y), (x, y - 1), (x, y + 1), (x + 1, y))


def keydoor(rng):
    w, h = rng.randint(5, 7), rng.randint(5, 7)
    split = rng.randint(2, w - 3)
    door = (split, rng.randrange(h))
    cells = [(x, y) for x in range(w) for y in range(h)]
    start, key = rng.sample([p for p in cells if p[0] < split], 2)
    goal = rng.choice([p for p in cells if p[0] > split])
    walls = {p for p in cells if p[0] == split and p != door}
    walls.update(p for p in cells if p not in {start, key, goal, door} and rng.random() < .13)
    free = set(cells) - walls

    def moves(s):
        p, has = s
        return [(q, has or q == key) for q in adjacent(p)
                if q in free and (q != door or has)]

    solved = shortest((start, False), lambda s: s[0] == goal, moves, 8)
    if solved is None:
        return None
    path, widths = solved
    need(path[-1][1] and any(p == door for p, _ in path), "door bypass")
    inst = {"size": [w, h], "walls": sorted(walls), "start": start,
            "key": key, "door": door, "goal": goal}
    ans = {"minimum_moves": len(path) - 1, "trajectory": path}
    task = ("Navigate the grid using unit cardinal moves. Collect the key before entering the "
            "door; it remains held. Avoid walls. Give a shortest state path (position, key held).")
    return inst, ans, task, f"First-visit layer widths {widths}; first goal at {len(path)-1}.", len(path)-1


def crate(rng):
    w, h = rng.randint(5, 6), rng.randint(5, 6)
    cells = [(x, y) for x in range(w) for y in range(h)]
    box = rng.choice([p for p in cells if 0 < p[0] < w-1 and 0 < p[1] < h-1])
    player, goal = rng.sample([p for p in cells if p != box], 2)
    walls = {p for p in cells if p not in {box, player, goal} and rng.random() < .12}
    free = set(cells) - walls

    def moves(s):
        p, b = s
        result = []
        for q in adjacent(p):
            if q not in free:
                continue
            if q == b:
                dst = (2*b[0]-p[0], 2*b[1]-p[1])
                if dst in free:
                    result.append((q, dst))
            else:
                result.append((q, b))
        return result

    solved = shortest((player, box), lambda s: s[1] == goal, moves, 7)
    if solved is None:
        return None
    path, widths = solved
    pushes = sum(a[1] != b[1] for a, b in zip(path, path[1:]))
    if pushes < 2:
        return None
    inst = {"size": [w, h], "walls": sorted(walls), "player": player, "crate": box, "goal": goal}
    ans = {"minimum_moves": len(path)-1, "pushes_on_path": pushes, "trajectory": path}
    task = ("Move the player one cardinal step per turn. A step into the crate pushes it one "
            "step if the destination is free. No pulling. Find a minimum-move path to put the "
            "crate on the goal; states are (player position, crate position).")
    return inst, ans, task, f"Reachability layer widths {widths}; replay has {pushes} pushes.", len(path)-1


def river(rng):
    n = rng.randint(5, 7)
    full = (1 << n) - 1
    weights = [rng.randint(1, 3) for _ in range(n)]
    cap = rng.randint(max(weights)+1, max(weights)+3)
    conflicts = sorted(rng.sample(list(itertools.combinations(range(n), 2)), rng.randint(1, 3)))
    masks = [(1 << a) | (1 << b) for a, b in conflicts]
    loads = [m for m in range(1, full+1)
             if sum(weights[i] for i in range(n) if m >> i & 1) <= cap]

    def moves(s):
        right, boat = s
        bank = right if boat else full ^ right
        for m in loads:
            if m & bank != m:
                continue
            nxt, side = right ^ m, 1-boat
            unattended = full ^ nxt if side else nxt
            if all(unattended & c != c for c in masks):
                yield nxt, side

    solved = shortest((0, 0), lambda s: s == (full, 1), moves, 5)
    if solved is None:
        return None
    path, widths = solved
    trips = [[i for i in range(n) if (a[0] ^ b[0]) >> i & 1]
             for a, b in zip(path, path[1:])]
    inst = {"weights": weights, "capacity": cap, "conflicts": conflicts}
    ans = {"minimum_crossings": len(trips), "trajectory": trips, "states": path}
    task = ("All objects and an operator start on the left bank. The operator takes a nonempty "
            "load within capacity across, then alternates banks. The unattended bank cannot "
            "contain both members of a conflict pair. Move everything right in minimum crossings. "
            "States use a right-bank bitmask and boat side (0 left, 1 right).")
    return inst, ans, task, f"Distinct-state layers {widths}; legal loads are {trips}.", len(trips)


def courier(rng):
    n = rng.randint(6, 8)
    xy = rng.sample(list(itertools.product(range(9), repeat=2)), n+1)
    costs = [[0 if i == j else abs(xy[i][0]-xy[j][0])+abs(xy[i][1]-xy[j][1])
              + rng.randint(0, 3) for j in range(n+1)] for i in range(n+1)]
    order = rng.sample(list(range(1, n+1)), n)
    edges = sorted(rng.sample(list(itertools.combinations(order, 2)), rng.randint(2, 5)))
    req = [0]*(n+1)
    for a, b in edges:
        req[b] |= 1 << (a-1)
    full = (1 << n)-1

    @lru_cache(None)
    def dp(mask, at):
        if mask == full:
            return costs[at][0], ()
        options = []
        for j in range(1, n+1):
            bit = 1 << (j-1)
            if mask & bit or req[j] & mask != req[j]:
                continue
            value, route = dp(mask | bit, j)
            options.append((costs[at][j]+value, (j,)+route))
        return min(options)

    best = dp(0, 0)
    brute = None
    legal = 0
    for perm in itertools.permutations(range(1, n+1)):
        ranks = {v: i for i, v in enumerate(perm)}
        if any(ranks[a] >= ranks[b] for a, b in edges):
            continue
        route = (0,)+perm+(0,)
        value = sum(costs[a][b] for a, b in zip(route, route[1:]))
        candidate = value, perm
        legal += 1
        if brute is None or candidate < brute:
            brute = candidate
    need(best == brute, "subset DP and enumeration differ")
    inst = {"travel_costs": costs, "precedence": edges, "depot": 0}
    ans = {"minimum_cost": best[0], "trajectory": (0,)+best[1]+(0,)}
    task = ("Collect each relic once and return to depot 0. A precedence pair requires the "
            "first relic before the second. Minimize total directed travel cost, breaking ties "
            "by the lexicographically first relic order.")
    check = f"Subset DP evaluated {dp.cache_info().currsize} states; enumerated {legal} legal orders."
    return inst, ans, task, check, n


def cover(rng):
    n = rng.randint(6, 10)
    m = rng.randint(10, 15)
    sets = sorted(rng.sample(list(range(1, 1 << n)), m))
    # Include a disjoint partition on half the roots, leaving genuinely unsatisfiable cases.
    if rng.randrange(2):
        order = rng.sample(list(range(n)), n)
        cuts = [0]+sorted(rng.sample(range(1, n), rng.randint(2, 3)))+[n]
        sets = sorted(set(sets) | {sum(1 << x for x in order[a:b])
                                  for a, b in zip(cuts, cuts[1:])})
    full = (1 << n)-1

    @lru_cache(None)
    def dp(mask):
        if mask == full:
            return 1, ()
        pivot = (full ^ mask) & -(full ^ mask)
        count, best = 0, None
        for i, s in enumerate(sets):
            if s & pivot and not s & mask:
                k, w = dp(mask | s)
                count += k
                if k:
                    v = tuple(sorted((i,)+w))
                    if best is None or v < best:
                        best = v
        return count, best

    def enumerate_subsets(i, mask, chosen):
        if mask == full:
            yield chosen
            return
        if i == len(sets):
            return
        yield from enumerate_subsets(i+1, mask, chosen)
        if not sets[i] & mask:
            yield from enumerate_subsets(i+1, mask | sets[i], chosen+(i,))

    count, best = dp(0)
    brute = list(enumerate_subsets(0, 0, ()))
    need((count, best) == (len(brute), min(brute, default=None)), "exact cover disagreement")
    inst = {"universe_size": n, "sets": [[i for i in range(n) if m >> i & 1] for m in sets]}
    ans = {"solution_count": count, "lexicographic_cover": best}
    task = ("Count the subsets of indexed sets that cover every universe element exactly once. "
            "Return the lexicographically smallest sorted index list, or null if infeasible.")
    check = f"First-uncovered-element recursion used {dp.cache_info().currsize} masks; "
    check += f"independent include/exclude enumeration found {len(brute)} covers."
    return inst, ans, task, check, "feasible" if count else "infeasible"


def difference(rng):
    n = rng.randint(6, 10)
    potential = [rng.randint(-15, 15) for _ in range(n)]
    keys = rng.sample([(a, b) for a in range(n) for b in range(n) if a != b], 2*n)
    edges = {(a, b): potential[b]-potential[a]+rng.randint(0, 8) for a, b in keys}
    if rng.randrange(2):
        cycle = rng.sample(range(n), rng.randint(3, 5))
        for i, (a, b) in enumerate(zip(cycle, cycle[1:]+cycle[:1])):
            edges[a, b] = potential[b]-potential[a] - int(i == 0)
    es = sorted((a, b, w) for (a, b), w in edges.items())
    d, pred = [0]*n, [-1]*n
    changed = -1
    for _ in range(n):
        changed = -1
        for a, b, w in es:
            if d[b] > d[a]+w:
                d[b], pred[b], changed = d[a]+w, a, b
        if changed == -1:
            break
    inf = 10**9
    f = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    for a, b, w in es:
        f[a][b] = min(f[a][b], w)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if f[i][k] != inf and f[k][j] != inf:
                    f[i][j] = min(f[i][j], f[i][k]+f[k][j])
    feasible = changed == -1
    need(feasible == all(f[i][i] >= 0 for i in range(n)), "negative cycle test disagreement")
    if feasible:
        need(all(d[b] <= d[a]+w for a, b, w in es), "invalid potential")
        ans = {"feasible": True, "potential": d}
        check = f"All {len(es)} inequalities hold; Floyd-Warshall diagonal is {[f[i][i] for i in range(n)]}."
    else:
        v = changed
        for _ in range(n):
            v = pred[v]
            need(v >= 0, "predecessor chain broke")
        cycle = [v]
        u = pred[v]
        while u != v:
            need(u >= 0 and len(cycle) < n, "invalid cycle")
            cycle.append(u)
            u = pred[u]
        cycle = list(reversed(cycle))
        cycle.append(cycle[0])
        total = sum(edges[a, b] for a, b in zip(cycle, cycle[1:]))
        need(total < 0, "cycle witness not negative")
        ans = {"feasible": False, "negative_cycle": cycle, "cycle_weight": total}
        check = f"Cycle weights {[edges[a,b] for a,b in zip(cycle, cycle[1:])]} sum to {total}."
    inst = {"variables": n, "edges": es}
    task = ("Each edge (u,v,w) requires x_v <= x_u+w over the integers. Determine feasibility. "
            "Give a satisfying potential or a directed negative cycle with its weight.")
    return inst, ans, task, check, "feasible" if feasible else "negative_cycle"


FAMILIES = {
    "keydoor_maze": (GAMES, keydoor),
    "crate_push": (GAMES, crate),
    "constrained_river": (GAMES, river),
    "precedence_courier": (GAMES, courier),
    "exact_cover": (FRONTIER, cover),
    "difference_constraints": (FRONTIER, difference),
}


def instance(family, seed):
    lane, fn = FAMILIES[family]
    item = fn(random.Random(seed))
    if item is None:
        return None
    inst, ans, task, check, difficulty = item
    root = "checked-v3:"+family+":"+sha(compact(inst))
    text = task+"\nInstance: "+compact(inst)+"\nCheck: "+check+"\nAnswer: "+compact(ans)
    proof = sha(compact({"instance": inst, "answer": ans}))
    return root, text, proof, lane, str(difficulty)


def self_test():
    for family in FAMILIES:
        accepted = 0
        for i in range(48):
            a = instance(family, SEED+i)
            need(a == instance(family, SEED+i), "nondeterminism")
            if a:
                accepted += 1
                need(len(a[2]) == 64 and "\nAnswer: " in a[1], "invalid row")
        need(accepted >= 4, f"insufficient valid instances: {family}: {accepted}")
        print(compact({"family": family, "valid": accepted, "attempted": 48}), flush=True)


def generate(indexes, out, budget, max_attempts):
    import numpy as np
    from audit_checked_v2_diversity import disposition, prior_keys, restore_family
    from dedup import window_keys
    from generate_checked_v2 import FAMILIES as OLD_FAMILIES
    from harvest_public_code import tokenizer

    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    source_sha = sha(Path(__file__).read_bytes())
    old_roots, old_hashes, old_windows, prior = prior_keys(indexes, tok)
    v2 = Counter()
    with tempfile.TemporaryDirectory(prefix="aleph-v3-prior-") as td:
        for family in OLD_FAMILIES:
            path, manifest = restore_family(family, Path(td))
            counts = Counter()
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                     dtype=np.uint32)
                    need(len(ids) == row["frozen_tokenizer_positions"], "v2 token mismatch")
                    need(sha(row["text"]) == row["source_sha256"], "v2 source digest mismatch")
                    need(row["root"] not in old_roots, "v2 repeated root")
                    old_roots.add(row["root"])
                    old_hashes.add(sha(ids.tobytes()))
                    old_windows.update(int(x) for x in window_keys(ids))
                    counts["rows"] += 1
                    counts["positions"] += len(ids)
            need(counts["rows"] == manifest["unique_roots"], "v2 row count")
            need(counts["positions"] == manifest["counts"]["positions"], "v2 token count")
            v2.update(counts)
    need(v2["rows"] == 63098 and v2["positions"] == 15997276, "incomplete v2 corpus")
    roots, hashes, windows = set(), set(), set()
    total, reports = Counter(), []
    for j, (family, (lane, _)) in enumerate(FAMILIES.items()):
        dest = out / family
        dest.mkdir()
        path = dest / "rows.jsonl.gz"
        counts, levels = Counter(), Counter()
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            for i in range(max_attempts):
                if counts["selected_positions"] >= budget-512:
                    break
                counts["attempts"] += 1
                seed = SEED+j*10_000_000+i
                item = instance(family, seed)
                if item is None:
                    counts["difficulty_or_unsolved_hold"] += 1
                    continue
                root, text, proof, actual_lane, difficulty = item
                need(lane == actual_lane, "lane mismatch")
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                n = len(ids)
                if not 96 <= n <= min(8192, budget-counts["selected_positions"]):
                    counts["length_or_budget_hold"] += 1
                    continue
                row = {
                    "root": root, "canonical_root": root, "doc_id": root, "family": family,
                    "lane": lane, "parent_lane": "open_reasoning", "objective": "next_token",
                    "view": "checked_solution" if lane == FRONTIER else "verified_game_trajectory",
                    "verification": "dual_exact_check", "source_repo": "MoralityLabAI/DataGoblin",
                    "source_uri": "generated:"+NAMESPACE, "source_revision": source_sha,
                    "source_path": f"{family}/{i}", "source_sha256": sha(text),
                    "verification_receipt_sha256": proof, "generator_seed": seed,
                    "generator_namespace": NAMESPACE, "rights": "original_generated_synthetic",
                    "rights_status": "pending_intake_review", "custody": "candidate",
                    "train_designated": True, "text": text, "frozen_tokenizer_positions": n,
                }
                why, key, keys = disposition(row, ids, old_roots, old_hashes, old_windows,
                                             roots, hashes, windows)
                counts[why+"_rows"] += 1
                counts[why+"_positions"] += n
                if why != "selected":
                    continue
                roots.add(root)
                hashes.add(key)
                windows.update(keys)
                levels[difficulty] += 1
                f.write((compact(row)+"\n").encode())
        # Check the exact persisted rows, seed identities, token counts and answers again.
        checked = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                seed = row["generator_seed"]
                a = instance(family, seed)
                need(a is not None and a[:4] == (row["root"], row["text"],
                     row["verification_receipt_sha256"], lane), "regeneration mismatch")
                need(row["source_sha256"] == sha(row["text"]), "digest mismatch")
                need(row["custody"] == "candidate", "custody violation")
                n = len(tok.encode(row["text"], add_special_tokens=False).ids)
                need(n == row["frozen_tokenizer_positions"], "token count mismatch")
                checked["positions"] += n
                checked["rows"] += 1
        need(checked["positions"] == counts["selected_positions"]
             and checked["rows"] == counts["selected_rows"], "persisted count mismatch")
        need(path.stat().st_size <= 20*1024*1024, "compressed shard exceeds safe Git size")
        report = {"family": family, "lane": lane, "counts": dict(counts),
                  "difficulty_rows": dict(levels), "compressed_sha256": sha(path.read_bytes()),
                  "compressed_bytes": path.stat().st_size, "full_regeneration_verified": True}
        (dest / "receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        reports.append(report)
        total[lane] += checked["positions"]
        print(compact(report), flush=True)
    result = {"schema": "aleph.checked-v3.screened.v1", "namespace": NAMESPACE,
              "generator_sha256": source_sha, "tokenizer_sha256": TOKENIZER_SHA,
              "budget_per_family": budget, "max_attempts_per_family": max_attempts,
              "prior_v1": prior, "prior_v2_all_original_rows": dict(v2),
              "prior_overlap_threshold": .20, "cross_overlap_threshold": .50,
              "families": reports, "positions_by_lane": dict(total),
              "candidate_positions": sum(total.values()), "unique_roots": len(roots),
              "admitted_positions": 0, "training_ready": False,
              "boundary": "Candidate-only; exact solvers share task rules; private historical/eval "
                          "dedup and source-composition qualification remain mandatory."}
    (out / "SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--positions", type=int, default=2_000_000)
    p.add_argument("--max-attempts", type=int, default=30_000)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        if a.indexes is None or a.out is None or not 10_000 <= a.positions <= 2_000_000:
            p.error("--indexes, --out, and positions between 10K and 2M required")
        generate(a.indexes, a.out, a.positions, a.max_attempts)
