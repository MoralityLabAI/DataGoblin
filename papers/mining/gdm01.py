"""GDM-01: exact finite mining/search probes; no third-party packages."""
import argparse
import itertools
import json
import math
import random
from collections import Counter
from functools import lru_cache


def mi(rows, selected):
    """Empirical I(Y; selected features), in bits, for finite weighted rows."""
    joint, px, py = Counter(), Counter(), Counter()
    for features, y in rows:
        x = tuple(features[i] for i in selected)
        joint[x, y] += 1
        px[x] += 1
        py[y] += 1
    n = len(rows)
    return math.fsum(c / n * math.log2(c * n / (px[x] * py[y]))
                     for (x, y), c in joint.items())


def make_world(family, seed):
    rng = random.Random(seed)
    if family == 'coverage':
        sets = [set(rng.sample(range(24), rng.randint(2, 9))) for _ in range(8)]
        def value(s):
            return len(set().union(*(sets[i] for i in s))) / 24
        return 8, 3, value, None
    if family not in ('xor2', 'xor3', 'xor2_duplicate'):
        raise ValueError(family)
    k = 3 if family == 'xor3' else 2
    # Uniform latent bits; error=1 in 1/4 of rows. Decoy has positive
    # marginal information, parity inputs have zero singleton information.
    rows = []
    for bits in itertools.product((0, 1), repeat=k + 4):
        y = sum(bits[:k]) % 2
        decoy = y ^ (bits[k] & bits[k + 1])
        features = (*bits[:k], decoy, bits[k + 2], bits[k + 3])
        if family == 'xor2_duplicate':
            features += (decoy,)
        rows.append((features, y))
    perm = list(range(len(rows[0][0])))
    rng.shuffle(perm)
    rows = [(tuple(x[i] for i in perm), y) for x, y in rows]
    return len(perm), k, lambda s: mi(rows, s), tuple(sorted(perm.index(i) for i in range(k)))


def plan(n, budget, raw_value, horizon, seed):
    """Receding-horizon set search; horizon=budget is exhaustive at root."""
    calls = 0
    @lru_cache(maxsize=None)
    def value(s):
        nonlocal calls
        calls += 1
        return raw_value(s)
    chosen = ()
    rng = random.Random(seed)
    while len(chosen) < budget:
        remaining = tuple(i for i in range(n) if i not in chosen)
        if horizon == 0:
            action = rng.choice(remaining)
        else:
            depth = min(horizon, budget - len(chosen))
            # Enumerate all unordered extensions; deterministic tie-break.
            best = None
            best_score = -math.inf
            for extension in itertools.combinations(remaining, depth):
                score = value(tuple(sorted(chosen + extension)))
                if score > best_score + 1e-12:
                    best, best_score = extension, score
            action = best[0]
        chosen = tuple(sorted(chosen + (action,)))
    # Final evaluation is counted for all arms, including random.
    score = value(chosen)
    return chosen, score, calls


def optimum(n, budget, value):
    return max(value(s) for k in range(budget + 1)
               for s in itertools.combinations(range(n), k))


def run(seeds):
    if seeds < 1:
        raise ValueError('seeds must be positive')
    records = []
    for family in ('coverage', 'xor2', 'xor3', 'xor2_duplicate'):
        for seed in range(seeds):
            n, budget, value, target = make_world(family, seed)
            oracle = optimum(n, budget, value)
            for arm, depth in [('random', 0), ('greedy', 1), ('lookahead2', 2), ('full', budget)]:
                selected, score, calls = plan(n, budget, value, depth, seed + 1000)
                records.append(dict(family=family, seed=seed, arm=arm, budget=budget,
                                    selected=selected, score=score, optimum=oracle,
                                    regret=max(0.0, oracle-score), calls=calls,
                                    target_recovered=None if target is None else set(target).issubset(selected)))
    return records


def summary(records):
    out = []
    for family in sorted({r['family'] for r in records}):
        for arm in ('random', 'greedy', 'lookahead2', 'full'):
            group = [r for r in records if r['family'] == family and r['arm'] == arm]
            out.append(dict(family=family, arm=arm, n=len(group),
                            mean_regret=round(math.fsum(r['regret'] for r in group)/len(group), 6),
                            exact=sum(r['regret'] < 1e-9 for r in group),
                            mean_calls=round(sum(r['calls'] for r in group)/len(group), 2)))
    return out


def self_test():
    for seed in range(12):
        for family in ('xor2', 'xor3', 'xor2_duplicate'):
            n, budget, v, target = make_world(family, seed)
            assert abs(v(()) - 0) < 1e-12
            assert abs(v(target) - 1) < 1e-12
            assert all(abs(v((i,))) < 1e-12 for i in target)
            assert v(target) - v(target[:-1]) > v((target[-1],)) - v(()) + .99
            _, g, _ = plan(n, budget, v, 1, seed)
            assert g < .2
            _, f, _ = plan(n, budget, v, budget, seed)
            assert abs(f - 1) < 1e-12
            if budget == 2:
                assert abs(plan(n, budget, v, 2, seed)[1] - 1) < 1e-12
        n, b, v, _ = make_world('coverage', seed)
        assert plan(n, b, v, 1, seed)[1] >= (1 - 1 / math.e) * optimum(n, b, v) - 1e-12
    assert run(2) == run(2)
    for row in run(3):
        assert row['calls'] >= 1 and row['regret'] >= 0
        if row['arm'] == 'full':
            assert row['regret'] < 1e-9


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=32)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--records', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    records = run(args.seeds)
    print(json.dumps({'summary': summary(records), **({'records': records} if args.records else {})}, indent=2))
