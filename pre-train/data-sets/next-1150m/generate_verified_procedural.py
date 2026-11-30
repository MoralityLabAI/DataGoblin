"""Fresh train-designated procedural candidates for Aleph's verified games lane.

Original deterministic instances, paired exact solution checks, content-derived
roots and a replayable manifest. No teacher/model calls or private eval inputs.
The generated data still needs corpus-wide dedup and explicit intake approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from collect_candidates import PartWriter
from harvest_public_code import tokenizer

SEED = 202611300517
NAMESPACE = "aleph-procedural-research-20261130-v1"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
FAMILIES = ("circuit", "dag_path", "affine_composition", "pointer_cycle", "subtraction_game", "gf2")


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def circuit(rng):
    n = rng.randrange(5, 10)
    bits = [rng.randrange(2) for _ in range(n)]
    gates = []
    for i in range(rng.randrange(8, 17)):
        op = rng.choice(("AND", "OR", "XOR", "NOT"))
        a = rng.randrange(n + i)
        b = rng.randrange(n + i) if op != "NOT" else None
        gates.append((op, a, b))
    out = n + len(gates) - 1

    def forward(inputs):
        values = list(inputs)
        for op, a, b in gates:
            x = values[a]
            y = values[b] if b is not None else 0
            values.append({"AND": x & y, "OR": x | y, "XOR": x ^ y, "NOT": 1 - x}[op])
        return values

    def reference(inputs):
        @lru_cache(None)
        def get(i):
            if i < n:
                return bool(inputs[i])
            op, a, b = gates[i - n]
            x = get(a)
            if op == "NOT":
                return not x
            y = get(b)
            if op == "AND":
                return x and y
            if op == "OR":
                return x or y
            return x != y
        return [int(get(i)) for i in range(n + len(gates))]

    trace = forward(bits)
    assert trace == reference(bits)
    sensitive = []
    for i in range(n):
        changed = list(bits)
        changed[i] ^= 1
        actual = forward(changed)
        assert actual == reference(changed)
        if actual[out] != trace[out]:
            sensitive.append(i)
    instance = {"inputs": bits, "gates": gates, "output": out}
    result = {"output": trace[out], "sensitive_input_indices": sensitive, "gate_trace": trace[n:]}
    task = (
        "Evaluate the Boolean circuit. Each gate appends one wire; indices are zero-based. "
        "Find all single-input flips that change the output wire."
    )
    explanation = (
        f"Gate values in topological order: {trace[n:]}. "
        f"The output is {trace[out]}. Re-evaluating after each separate input flip "
        f"changes the output exactly at indices {sensitive}. Recursive evaluation agrees."
    )
    return instance, result, task, explanation


def dag_path(rng):
    n = rng.randrange(6, 12)
    edges = [(i, i + 1, rng.randrange(-7, 13)) for i in range(n - 1)]
    for a in range(n - 2):
        for b in range(a + 2, n):
            if rng.random() < 0.24:
                edges.append((a, b, rng.randrange(-7, 13)))
    edges.sort()
    dist = [None] * n
    paths = [None] * n
    dist[0], paths[0] = 0, (0,)
    for a, b, w in edges:
        if dist[a] is None:
            continue
        new = dist[a] + w
        p = paths[a] + (b,)
        if dist[b] is None or new > dist[b] or (new == dist[b] and p < paths[b]):
            dist[b], paths[b] = new, p
    children = [[] for _ in range(n)]
    for a, b, w in edges:
        children[a].append((b, w))
    all_paths = []

    def enumerate_paths(a, score, path):
        if a == n - 1:
            all_paths.append((score, path))
        for b, w in children[a]:
            enumerate_paths(b, score + w, path + (b,))

    enumerate_paths(0, 0, (0,))
    best = min(all_paths, key=lambda item: (-item[0], item[1]))
    assert best == (dist[-1], paths[-1])
    instance = {"vertices": n, "edges": edges, "start": 0, "goal": n - 1}
    result = {"max_weight": best[0], "path": best[1], "prefix_optima": dist}
    task = (
        "Find a maximum-weight directed path from start to goal. "
        "Each edge is (from, to, weight). Break ties by lexicographically smallest vertex sequence."
    )
    explanation = (
        f"Dynamic programming in increasing vertex order gives {dist}. "
        f"The optimum is {best[0]} on path {list(best[1])}. "
        f"Independent enumeration of all {len(all_paths)} feasible paths confirms the optimum and tie-break."
    )
    return instance, result, task, explanation


def affine_composition(rng):
    p = rng.choice((19, 23, 29, 31, 37, 41, 43, 47))
    ops = [(rng.randrange(1, p), rng.randrange(p)) for _ in range(rng.randrange(5, 15))]
    x = rng.randrange(p)
    y = rng.randrange(p)
    a, b = 1, 0
    coeffs = []
    for u, v in ops:
        a, b = u * a % p, (u * b + v) % p
        coeffs.append((a, b))
    table = list(range(p))
    for u, v in ops:
        table = [(u * z + v) % p for z in table]
    assert table == [(a * z + b) % p for z in range(p)]
    assert len(set(table)) == p
    inverse = next(z for z, image in enumerate(table) if image == y)
    assert inverse == (pow(a, -1, p) * (y - b)) % p
    instance = {"prime": p, "operations": ops, "input": x, "target": y}
    result = {"composition": (a, b), "image": table[x], "preimage": inverse}
    task = (
        "Apply affine maps in the listed order modulo the prime. "
        "Find the composed coefficients, the image of input, and the unique preimage of target."
    )
    explanation = (
        f"Updating (A,B) to (uA,uB+v) modulo {p} gives {coeffs}. "
        f"The composite is {a}x+{b} mod {p}; the input maps to {table[x]}. "
        f"The inverse image is {inverse}. Exhaustive evaluation on all {p} residues checks the formula."
    )
    return instance, result, task, explanation


def pointer_cycle(rng):
    n = rng.randrange(8, 22)
    successor = [rng.randrange(n) for _ in range(n)]
    start = rng.randrange(n)
    steps = rng.randrange(35, 1400)
    route = []
    at = start
    first = {}
    while at not in first:
        first[at] = len(route)
        route.append(at)
        at = successor[at]
    mu = first[at]
    lam = len(route) - mu
    index = steps if steps < mu else mu + (steps - mu) % lam
    result_at = route[index]
    naive = start
    for _ in range(steps):
        naive = successor[naive]
    assert result_at == naive
    instance = {"successor": successor, "start": start, "steps": steps}
    result = {"prefix_length": mu, "period": lam, "endpoint": result_at, "first_visit_order": route}
    task = (
        "Follow the deterministic successor array from start for exactly steps transitions. "
        "Find the transient prefix length, eventual cycle period and endpoint."
    )
    explanation = (
        f"First-visit order is {route}. The next node repeats index {mu}, "
        f"so the period is {lam}. Reducing step {steps} to route index {index} yields node {result_at}. "
        "Direct iteration independently reaches the same endpoint."
    )
    return instance, result, task, explanation


def subtraction_game(rng):
    target = rng.randrange(14, 35)
    moves = sorted(rng.sample(range(1, 9), rng.randrange(3, 6)))
    forbidden = sorted(rng.sample(range(1, target), rng.randrange(2, 6)))
    blocked = set(forbidden)

    def legal(n):
        return [n - s for s in moves if n - s >= 0 and n - s not in blocked]

    win = [False] * (target + 1)
    for n in range(1, target + 1):
        win[n] = any(not win[m] for m in legal(n))

    @lru_cache(None)
    def oracle(n):
        return any(not oracle(m) for m in legal(n))

    assert all(win[n] == oracle(n) for n in range(target + 1))
    winning = [target - m for m in legal(target) if not win[m]]
    instance = {"heap": target, "subtractions": moves, "forbidden_destinations": forbidden}
    result = {"first_player_wins": win[target], "winning_subtractions": winning}
    task = (
        "Normal-play impartial game: subtract a listed move without landing on a forbidden destination. "
        "The player with no legal move loses. Determine the starting outcome and every winning move."
    )
    explanation = (
        f"Positions 0 through {target} have winning flags {list(map(int, win))}. "
        "A state wins iff it has a legal successor with a losing flag. "
        f"At heap {target}, winning subtractions are {winning}. Recursive minimax checks every state."
    )
    return instance, result, task, explanation


def gf2(rng):
    n = rng.randrange(4, 9)
    m = rng.randrange(4, 11)
    masks = [rng.randrange(1, 1 << n) for _ in range(m)]
    rhs = [rng.randrange(2) for _ in masks]
    rows = [mask | (b << n) for mask, b in zip(masks, rhs, strict=True)]
    pivot = 0
    for col in range(n):
        j = next((j for j in range(pivot, m) if (rows[j] >> col) & 1), None)
        if j is None:
            continue
        rows[pivot], rows[j] = rows[j], rows[pivot]
        for j in range(m):
            if j != pivot and (rows[j] >> col) & 1:
                rows[j] ^= rows[pivot]
        pivot += 1
    consistent = (1 << n) not in rows
    count = (1 << (n - pivot)) if consistent else 0
    solutions = [
        bits for bits in product((0, 1), repeat=n)
        if all(sum(bits[i] for i in range(n) if (mask >> i) & 1) % 2 == b
               for mask, b in zip(masks, rhs, strict=True))
    ]
    assert len(solutions) == count
    witness = list(solutions[0]) if solutions else None
    equations = [[i for i in range(n) if (mask >> i) & 1] for mask in masks]
    instance = {"variables": n, "xor_equations": equations, "rhs": rhs}
    result = {"rank": pivot, "consistent": consistent, "solution_count": count, "witness": witness}
    task = (
        "Solve this binary linear system over GF(2). Each equation lists the indices whose XOR "
        "equals its corresponding right-hand side. Give rank, consistency, solution count and a witness."
    )
    explanation = (
        f"Row reduction gives augmented bitmasks {rows}, with {pivot} pivot columns. "
        f"Consistency is {consistent}; the solution count is {count}. "
        f"Enumerating the {1 << n} binary assignments independently confirms the count and witness {witness}."
    )
    return instance, result, task, explanation


GENERATORS = dict(zip(FAMILIES, (circuit, dag_path, affine_composition, pointer_cycle, subtraction_game, gf2),
                      strict=True))


def item(family, seed):
    instance, result, task, explanation = GENERATORS[family](random.Random(seed))
    identity = sha(compact({"family": family, "instance": instance}))
    text = f"{task}\nInstance: {compact(instance)}\n{explanation}\nAnswer: {compact(result)}"
    return identity, text, sha(compact({"instance": instance, "result": result}))


def generate(out, budget):
    out.mkdir(parents=True, exist_ok=False)
    writer = PartWriter(out / "parts")
    tok = tokenizer()
    generator_sha = sha(Path(__file__).read_text(encoding="utf-8"))
    seen = set()
    counts = Counter()
    sequence = Counter()
    rejected_duplicates = 0
    rejected_too_large = 0
    # Equal token quotas rather than equal document counts.
    per_family = {f: budget // len(FAMILIES) for f in FAMILIES}
    per_family[FAMILIES[0]] += budget % len(FAMILIES)
    for family in FAMILIES:
        family_idx = FAMILIES.index(family)
        while counts[family] < per_family[family] - 512:
            i = sequence[family]
            sequence[family] += 1
            seed = SEED + family_idx * 10_000_000 + i
            identity, text, proof_sha = item(family, seed)
            if identity in seen:
                rejected_duplicates += 1
                continue
            n = len(tok.encode(text, add_special_tokens=False).ids)
            if n < 32 or n > per_family[family] - counts[family]:
                rejected_too_large += 1
                continue
            seen.add(identity)
            root = f"procedural:{family}:{identity}"
            writer.write({
                "doc_id": root, "root": root, "canonical_root": root, "family": f"research-{family}",
                "lane": "games_verified_synthetic", "parent_lane": "open_reasoning",
                "objective": "next_token", "view": "checked_solution", "verification": "dual_exact_check",
                "source_repo": "MoralityLabAI/DataGoblin", "source_uri": f"generated:{NAMESPACE}",
                "source_revision": generator_sha, "source_path": f"{family}/{i}",
                "source_sha256": sha(text), "verification_receipt_sha256": proof_sha,
                "generator_seed": seed, "generator_namespace": NAMESPACE,
                "rights": "original_generated_synthetic", "rights_status": "pending_intake_review",
                "custody": "candidate", "train_designated": True, "text": text,
                "frozen_tokenizer_positions": n,
            })
            counts[family] += n
        print(json.dumps({"family": family, "positions": counts[family], "instances": sequence[family]}),
              flush=True)
    writer.close()
    files = []
    for path in sorted((out / "parts").glob("*.jsonl.done")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        files.append({"part": path.name.removesuffix(".done"), **meta})
    result = {
        "schema": "aleph.verified-procedural-tranche.v1", "namespace": NAMESPACE,
        "seed": SEED, "generator_sha256": generator_sha, "tokenizer_sha256": TOKENIZER_SHA,
        "budget_positions": budget, "candidate_positions": sum(counts.values()),
        "rows": writer.total, "unique_roots": len(seen), "by_family": dict(counts),
        "duplicate_instances_rejected": rejected_duplicates, "length_rejections": rejected_too_large,
        "parts": files, "admitted_positions": 0, "training_ready": False,
        "boundary": "Original synthetic candidates; private prior/eval dedup and intake review pending.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "parts"}), flush=True)


def self_test():
    for family in FAMILIES:
        for i in range(64):
            a = item(family, SEED + i)
            assert a == item(family, SEED + i)
            assert len(a[0]) == len(a[2]) == 64 and "Answer:" in a[1]
    print("PASS: 384 deterministic instances and independent exact checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--positions", type=int, default=5_000_000)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.out is None or args.positions < 10_000:
            parser.error("--out and --positions >= 10000 required")
        generate(args.out, args.positions)
