"""Original exact reasoning and finite-game trajectory pilot.

Eight new families, two solvers per instance, deterministic task roots.
Generate only original synthetic data; preserve actual checked solutions
and legal policy trajectories. Private historical/eval dedup remains required.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import random
from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from harvest_public_code import tokenizer

NAMESPACE = "aleph-checked-reasoning-games-v2-20261130"
SEED = 202611300720
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
FAMILY_BUDGET = 2_000_000
FRONTIER = "frontier_reasoning"
GAMES = "games_verified_synthetic"


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ratio(x):
    return [x.numerator, x.denominator]


def dfa(rng):
    # Minimum accepted-word disagreement: product BFS vs independent
    # level-wise reachable-pair dynamic programming.
    n, m = rng.randint(4, 8), rng.randint(4, 8)
    a = [[rng.randrange(n) for _ in range(2)] for _ in range(n)]
    b = [[rng.randrange(m) for _ in range(2)] for _ in range(m)]
    fa = sorted(rng.sample(range(n), rng.randint(1, n - 1)))
    fb = sorted(rng.sample(range(m), rng.randint(1, m - 1)))
    sa, sb = rng.randrange(n), rng.randrange(m)
    start = (sa, sb)
    def disagree(p):
        return (p[0] in fa) != (p[1] in fb)
    queue, seen = deque([(start, "")]), {start}
    witness = None
    while queue:
        pair, word = queue.popleft()
        if disagree(pair):
            witness = word
            break
        for symbol in (0, 1):
            nxt = (a[pair[0]][symbol], b[pair[1]][symbol])
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, word + str(symbol)))
    # Exact-length reachability, keeping the lexicographically first word.
    level = {start: ""}
    oracle = None
    levels = []
    for _ in range(n * m):
        levels.append(len(level))
        hits = [word for p, word in level.items() if disagree(p)]
        if hits:
            oracle = min(hits)
            break
        nxt = {}
        for pair, word in level.items():
            for symbol in (0, 1):
                state = (a[pair[0]][symbol], b[pair[1]][symbol])
                w = word + str(symbol)
                if state not in nxt or w < nxt[state]:
                    nxt[state] = w
        level = nxt
    assert oracle == witness
    inst = {"a": a, "b": b, "accept_a": fa, "accept_b": fb, "start": list(start), "alphabet": [0, 1]}
    result = {"equivalent": witness is None, "shortest_lexicographic_witness": witness}
    task = (
        "Determine whether these binary DFAs recognize the same language. Give the "
        "shortest lexicographically first distinguishing word, or null."
    )
    explain = (
        f"Product-state BFS gives {witness!r}; exact-length reachability set sizes are "
        f"{levels}. The independent bounded product search agrees."
    )
    return inst, result, task, explain


def bayes(rng):
    # A hidden binary chain with noisy observations. Exact rational filtering
    # versus enumeration of every latent history.
    length = rng.randint(5, 9)
    initial = Fraction(rng.randint(1, 9), 10)
    transitions = [[rng.randint(1, 9), rng.randint(1, 9)] for _ in range(length - 1)]
    emissions = [[rng.randint(1, 9), rng.randint(1, 9)] for _ in range(length)]
    evidence = [rng.randrange(2) for _ in range(length)]
    def emission(t, s):
        p = Fraction(emissions[t][s], 10)
        return p if evidence[t] else 1 - p
    alpha = [(1 - initial) * emission(0, 0), initial * emission(0, 1)]
    history = [[ratio(x) for x in alpha]]
    for t in range(1, length):
        nxt = [Fraction(0), Fraction(0)]
        for s in (0, 1):
            p = Fraction(transitions[t - 1][s], 10)
            nxt[0] += alpha[s] * (1 - p) * emission(t, 0)
            nxt[1] += alpha[s] * p * emission(t, 1)
        alpha = nxt
        history.append([ratio(x) for x in alpha])
    mass = [Fraction(0), Fraction(0)]
    for states in itertools.product((0, 1), repeat=length):
        weight = initial if states[0] else 1 - initial
        weight *= emission(0, states[0])
        for t in range(1, length):
            p = Fraction(transitions[t - 1][states[t - 1]], 10)
            weight *= (p if states[t] else 1 - p) * emission(t, states[t])
        mass[states[-1]] += weight
    assert mass == alpha
    post = alpha[1] / sum(alpha)
    inst = {"initial_p1_tenths": int(initial * 10), "transition_p1_tenths": transitions,
            "emission_p1_tenths": emissions, "observed_bits": evidence}
    result = {"evidence_probability": ratio(sum(alpha)), "final_p1": ratio(post)}
    task = (
        "For a binary hidden Markov chain, compute P(observations) and P(final hidden "
        "state=1 | observations). Probabilities are tenths; give reduced "
        "[numerator,denominator] fractions."
    )
    explain = (
        f"Unnormalized forward masses by time are {compact(history)}. Enumerating all "
        f"{2 ** length} latent histories reproduces the terminal masses."
    )
    return inst, result, task, explain


def mincut(rng):
    n = rng.randint(5, 9)
    cap = [[0] * n for _ in range(n)]
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.33:
                cap[u][v] = rng.randint(1, 17)
    for i in range(n - 1):
        cap[i][i + 1] = max(cap[i][i + 1], rng.randint(1, 9))
    residual = [row[:] for row in cap]
    flow = 0
    augment = []
    while True:
        parent = {0: None}
        queue = deque([0])
        while queue and n - 1 not in parent:
            u = queue.popleft()
            for v, c in enumerate(residual[u]):
                if c and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if n - 1 not in parent:
            break
        path = [n - 1]
        while path[-1] != 0:
            path.append(parent[path[-1]])
        path.reverse()
        edges = list(itertools.pairwise(path))
        delta = min(residual[u][v] for u, v in edges)
        for u, v in edges:
            residual[u][v] -= delta
            residual[v][u] += delta
        flow += delta
        augment.append([path, delta])
    reachable = sorted(parent)
    cuts = []
    for mask in range(1 << (n - 2)):
        s = {0} | {i for i in range(1, n - 1) if mask & (1 << (i - 1))}
        weight = sum(cap[u][v] for u in s for v in range(n) if v not in s)
        cuts.append(weight)
    assert flow == min(cuts)
    assert sum(cap[u][v] for u in reachable for v in range(n) if v not in reachable) == flow
    inst = {"capacity": cap, "source": 0, "sink": n - 1}
    result = {"max_flow": flow, "minimum_cut_source_side": reachable}
    task = "Compute maximum directed flow and give a minimum-cut source side. Matrix entries are directed capacities."
    explain = (
        f"Residual augmentations (path, increment): {compact(augment)}. Residual "
        f"reachability is {reachable}; exhaustive enumeration of {len(cuts)} cuts confirms "
        f"value {flow}."
    )
    return inst, result, task, explain


def crt(rng):
    moduli = rng.sample(range(3, 25), rng.randint(3, 5))
    hidden = rng.randrange(math.lcm(*moduli))
    residues = [hidden % m for m in moduli]
    if rng.random() < 0.35:
        i = rng.randrange(len(moduli))
        residues[i] = (residues[i] + rng.randrange(1, moduli[i])) % moduli[i]
    x, modulus = 0, 1
    steps = []
    possible = True
    for m, r in zip(moduli, residues, strict=True):
        g = math.gcd(m, modulus)
        if (r - x) % g:
            possible = False
            break
        reduced = m // g
        t = 0 if reduced == 1 else ((r - x) // g * pow(modulus // g, -1, reduced)) % reduced
        x = (x + modulus * t) % math.lcm(modulus, m)
        modulus = math.lcm(modulus, m)
        steps.append([x, modulus])
    # Independently merge finite residue classes by enumerating extensions.
    candidates = [0]
    period = 1
    for m, r in zip(moduli, residues, strict=True):
        new_period = math.lcm(period, m)
        candidates = [a + k * period for a in candidates for k in range(new_period // period)
                      if (a + k * period) % m == r]
        period = new_period
    assert bool(candidates) == possible
    if possible:
        assert candidates == [x] and modulus == period
    inst = {"moduli": moduli, "residues": residues}
    result = {"consistent": possible, "least_nonnegative_solution": x if possible else None,
              "period": period if possible else None}
    task = (
        "Solve the simultaneous congruences, allowing noncoprime moduli. Return the least "
        "nonnegative solution and full solution period, or inconsistency."
    )
    explain = (
        f"GCD compatibility and modular inverse merges produce {steps}. Enumerating all "
        f"extensions at each combined period independently confirms the result."
    )
    return inst, result, task, explain


def ends_duel(rng):
    values = [rng.randint(-30, 60) for _ in range(rng.randint(8, 19))]
    n = len(values)
    dp = [[0] * n for _ in range(n)]
    for i, value in enumerate(values):
        dp[i][i] = value
    for length in range(2, n + 1):
        for lo in range(n - length + 1):
            hi = lo + length - 1
            dp[lo][hi] = max(values[lo] - dp[lo + 1][hi], values[hi] - dp[lo][hi - 1])
    @lru_cache(None)
    def oracle(lo, hi, turn):
        if lo > hi:
            return 0
        vals = [turn * values[lo] + oracle(lo + 1, hi, -turn),
                turn * values[hi] + oracle(lo, hi - 1, -turn)]
        return max(vals) if turn == 1 else min(vals)
    assert oracle(0, n - 1, 1) == dp[0][n - 1]
    lo, hi, turn, score, trace = 0, n - 1, 1, 0, []
    while lo <= hi:
        left = values[lo] - (dp[lo + 1][hi] if lo < hi else 0)
        right = values[hi] - (dp[lo][hi - 1] if lo < hi else 0)
        assert oracle(lo, hi, turn) == turn * max(left, right)
        action = lo if left >= right else hi
        trace.append([turn, action, values[action], left, right])
        score += turn * values[action]
        if action == lo:
            lo += 1
        else:
            hi -= 1
        turn = -turn
    assert score == dp[0][n - 1]
    return ({"values": values}, {"optimal_score_difference": score, "trajectory": trace},
            "Players alternate taking an end value. Each maximizes own total minus the other "
            "player's total. Replay optimal play, preferring left on ties.",
            "Interval negamax gives the value of both legal actions at every visited state. "
            "Signed minimax agrees at each step; the recorded score equals the initial "
            "optimum.")


def adversarial_dag(rng):
    n = rng.randint(12, 25)
    terminal = {i: rng.randint(-50, 50) for i in range(n - 4, n)}
    turns = [rng.choice((-1, 1)) for _ in range(n)]
    turns[0] = 1
    edges = {}
    for i in range(n - 4):
        edges[i] = sorted(rng.sample(range(i + 1, n), rng.randint(1, min(4, n - i - 1))))
    value = dict(terminal)
    for i in reversed(range(n - 4)):
        v = [value[j] for j in edges[i]]
        value[i] = max(v) if turns[i] == 1 else min(v)
    @lru_cache(None)
    def oracle(i):
        if i in terminal:
            return terminal[i]
        v = [oracle(j) for j in edges[i]]
        return max(v) if turns[i] == 1 else min(v)
    assert all(oracle(i) == value[i] for i in range(n))
    pos, trace = 0, []
    while pos not in terminal:
        nxt = min(j for j in edges[pos] if value[j] == value[pos])
        assert nxt in edges[pos]
        trace.append([pos, turns[pos], [[j, value[j]] for j in edges[pos]], nxt])
        pos = nxt
    assert terminal[pos] == value[0]
    return ({"turns": turns, "edges": edges, "terminal_payoffs": terminal},
            {"value": value[0], "terminal": pos, "trajectory": trace},
            "Solve this acyclic perfect-information zero-sum game. +1 maximizes, -1 minimizes. "
            "Choose the smallest successor on ties and replay from node zero.",
            "Reverse topological values agree with recursive minimax at every node. Each "
            "trajectory successor is legal and preserves the minimax value.")


def two_heap(rng):
    a, b = rng.randint(5, 15), rng.randint(5, 15)
    moves = sorted(rng.sample([(i, j) for i in range(4) for j in range(4) if i + j], rng.randint(4, 9)))
    win = {}
    def options(x, y):
        return [(x - i, y - j) for i, j in moves if i <= x and j <= y]
    for x in range(a + 1):
        for y in range(b + 1):
            win[x, y] = any(not win[p] for p in options(x, y))
    @lru_cache(None)
    def oracle(x, y):
        return any(not oracle(*p) for p in options(x, y))
    assert all(oracle(x, y) == v for (x, y), v in win.items())
    pos, player, trace = (a, b), 1, []
    while opts := options(*pos):
        good = [p for p in opts if not win[p]]
        nxt = min(good or opts)
        trace.append([player, list(pos), win[pos], [list(p) for p in good], list(nxt)])
        assert nxt in opts
        pos, player = nxt, -player
    winner = -player
    assert (winner == 1) == win[a, b]
    return ({"heaps": [a, b], "moves": moves},
            {"first_wins": win[a, b], "winner": winner, "trajectory": trace},
            "Two players alternate subtracting an allowed pair from two nonnegative heaps. No "
            "legal move loses. Choose the lexicographically smallest winning successor, or "
            "smallest legal successor if losing.",
            "The two-dimensional winning-state table agrees with recursive play. Every "
            "recorded transition subtracts an allowed pair, and the terminal loser has no "
            "legal move.")


def budget_duel(rng):
    # Sequential public bidding: one bidder chooses first each round,
    # opponent observes and responds. Ties go to the second bidder.
    a, b = rng.randint(5, 12), rng.randint(5, 12)
    prizes = [rng.randint(1, 20) for _ in range(rng.randint(3, 6))]
    @lru_cache(None)
    def dp(t, x, y):
        if t == len(prizes):
            return 0
        return max(min((prizes[t] if i > j else -prizes[t]) + dp(t + 1, x - i, y - j)
                       for j in range(y + 1)) for i in range(x + 1))
    # Independent backward array, explicit minimization for each first bid.
    table = {(len(prizes), x, y): 0 for x in range(a + 1) for y in range(b + 1)}
    for t in reversed(range(len(prizes))):
        for x in range(a + 1):
            for y in range(b + 1):
                responses = []
                for i in range(x + 1):
                    score = []
                    for j in range(y + 1):
                        score.append((prizes[t] if i > j else -prizes[t]) + table[t + 1, x - i, y - j])
                    responses.append(min(score))
                table[t, x, y] = max(responses)
    x, y, score, trace = a, b, 0, []
    for t, prize in enumerate(prizes):
        def values(i, prize=prize, t=t, x=x, y=y):
            return [(prize if i > j else -prize) + dp(t + 1, x - i, y - j) for j in range(y + 1)]
        options = [min(values(i)) for i in range(x + 1)]
        i = options.index(max(options))
        response = values(i)
        j = response.index(min(response))
        assert dp(t, x, y) == table[t, x, y] == max(options)
        delta = prize if i > j else -prize
        trace.append([t, x, y, options, i, j, delta])
        x, y, score = x - i, y - j, score + delta
    assert score == dp(0, a, b)
    return ({"budgets": [a, b], "prizes": prizes},
            {"value": score, "remaining_budgets": [x, y], "trajectory": trace},
            "In each round A chooses an integer bid, B observes it and responds. Both spend "
            "their bids; A wins the prize only if its bid is strictly larger. Otherwise B "
            "wins. Compute A's optimal worst-case net score and replay, preferring smallest "
            "bids on ties.",
            "Recursive max-min and a backward budget-state table agree. The trajectory records "
            "every first-bid worst-case value, legal bids, and signed prize.")


FAMILIES = {
    "dfa_equivalence": (FRONTIER, dfa),
    "hidden_markov_exact": (FRONTIER, bayes),
    "directed_flow_cut": (FRONTIER, mincut),
    "generalized_crt": (FRONTIER, crt),
    "interval_duel": (GAMES, ends_duel),
    "adversarial_dag": (GAMES, adversarial_dag),
    "two_heap_game": (GAMES, two_heap),
    "sequential_budget_duel": (GAMES, budget_duel),
}


def instance(family, seed):
    lane, make = FAMILIES[family]
    inst, answer, task, explanation = make(random.Random(seed))
    root = "checked-v2:" + family + ":" + sha(compact(inst))
    text = f"{task}\nInstance: {compact(inst)}\nCheck: {explanation}\nAnswer: {compact(answer)}"
    return root, text, sha(compact({"instance": inst, "answer": answer})), lane


def generate(family, out, budget):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seen = set()
    counts = Counter()
    nfamily = list(FAMILIES).index(family)
    lane = FAMILIES[family][0]
    path = out / "rows.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        for i in range(1_000_000):
            if counts["positions"] >= budget - 512:
                break
            seed = SEED + nfamily * 10_000_000 + i
            root, text, proof, actual_lane = instance(family, seed)
            assert lane == actual_lane
            if root in seen:
                counts["duplicate_roots"] += 1
                continue
            n = len(tok.encode(text, add_special_tokens=False).ids)
            if not 128 <= n <= min(8192, budget - counts["positions"]):
                counts["length_or_budget_hold"] += 1
                continue
            seen.add(root)
            row = {
                "root": root, "canonical_root": root, "doc_id": root, "family": family,
                "lane": lane, "parent_lane": "open_reasoning", "objective": "next_token",
                "view": "checked_solution" if lane == FRONTIER else "verified_game_trajectory",
                "verification": "dual_exact_check", "source_repo": "MoralityLabAI/DataGoblin",
                "source_uri": "generated:" + NAMESPACE, "source_revision": source_sha,
                "source_path": f"{family}/{i}", "source_sha256": sha(text),
                "verification_receipt_sha256": proof, "generator_seed": seed,
                "generator_namespace": NAMESPACE, "rights": "original_generated_synthetic",
                "rights_status": "pending_intake_review", "custody": "candidate",
                "train_designated": True, "text": text, "frozen_tokenizer_positions": n,
            }
            f.write((compact(row) + "\n").encode())
            counts["positions"] += n
            counts["rows"] += 1
        else:
            raise ValueError("generation ceiling exhausted")
    receipt = {
        "schema": "aleph.checked-v2.family.v1", "namespace": NAMESPACE, "family": family,
        "lane": lane, "budget_positions": budget, "counts": dict(counts),
        "unique_roots": len(seen), "generator_sha256": source_sha,
        "tokenizer_sha256": TOKENIZER_SHA, "compressed_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "compressed_bytes": path.stat().st_size, "admitted_positions": 0, "training_ready": False,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def verify(root, out):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    totals, seen = Counter(), set()
    reports = []
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for family, (lane, _) in FAMILIES.items():
        base = root / f"checked-v2-{family}"
        receipt = json.loads((base / "receipt.json").read_text())
        path = base / "rows.jsonl.gz"
        if (receipt["family"] != family or receipt["lane"] != lane
                or receipt["generator_sha256"] != source_sha or receipt["tokenizer_sha256"] != TOKENIZER_SHA
                or hashlib.sha256(path.read_bytes()).hexdigest() != receipt["compressed_sha256"]):
            raise ValueError("family receipt mismatch")
        counts = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key, text, proof, verified_lane = instance(family, row["generator_seed"])
                if (key in seen or key != row["root"] or key != row["canonical_root"]
                        or text != row["text"] or sha(text) != row["source_sha256"]
                        or proof != row["verification_receipt_sha256"] or verified_lane != row["lane"]
                        or row["custody"] != "candidate" or row["rights_status"] != "pending_intake_review"):
                    raise ValueError("regeneration/lineage mismatch")
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if n != row["frozen_tokenizer_positions"]:
                    raise ValueError("frozen token count mismatch")
                seen.add(key)
                counts["positions"] += n
                counts["rows"] += 1
        if (counts["positions"] != receipt["counts"]["positions"] or counts["rows"] != receipt["unique_roots"]):
            raise ValueError("family accounting mismatch")
        dest = out / family
        dest.mkdir()
        # Split compressed original synthetic payload to normal Git blobs.
        parts = []
        with path.open("rb") as f:
            while chunk := f.read(20 * 1024 * 1024):
                name = f"rows.jsonl.gz.part-{len(parts):03d}"
                (dest / name).write_bytes(chunk)
                parts.append({"path": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
        manifest = {**receipt, "parts": parts}
        (dest / "SHARDS.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        totals[lane] += counts["positions"]
        reports.append({"family": family, "lane": lane, **dict(counts), "parts": len(parts)})
    report = {
        "schema": "aleph.checked-v2.persisted.v1", "namespace": NAMESPACE, "families": reports,
        "positions_by_lane": dict(totals), "candidate_positions": sum(totals.values()),
        "unique_roots": len(seen), "full_regeneration_verified": True, "admitted_positions": 0,
        "training_ready": False,
        "boundary": "Independent exact checks and legal replay; template diversity and private custody "
        "still need review.",
    }
    (out / "SUMMARY.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report), flush=True)


def self_test():
    for family in FAMILIES:
        for i in range(32):
            row = instance(family, SEED + i)
            assert row == instance(family, SEED + i)
            assert len(row[2]) == 64
    print("PASS: 256 deterministic instances with dual exact checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("self-test", "generate", "verify"))
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--out", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--positions", type=int, default=FAMILY_BUDGET)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "generate":
        generate(a.family, a.out, a.positions)
    else:
        verify(a.input, a.out)
