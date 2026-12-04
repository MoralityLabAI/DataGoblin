"""DG-APG-01: synthetic defensive inference, standard library only."""
import argparse
import itertools
import json
import random
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Receipt:
    zone: int
    bit: int
    trusted: bool


@dataclass(frozen=True)
class Authority:
    scope: frozenset[int]
    revoked: frozenset[int]

    def permits(self, zone):
        return zone in self.scope and zone not in self.revoked

    def delegate(self, requested):
        return Authority(self.scope.intersection(requested), self.revoked)

    def revoke(self, zone):
        return Authority(self.scope, self.revoked.union({zone}))

    def revalidate(self, live):
        """Intersect a cached delegation with the current root authority."""
        return Authority(self.scope.intersection(live.scope), self.revoked.union(live.revoked))


@dataclass(frozen=True)
class Model:
    prior: float = 0.25
    coupling: float = 0.65
    spontaneous: float = 0.10
    accuracy: float = 0.82

    def transition(self, previous, current):
        p = self.coupling if previous else self.spontaneous
        return p if current else 1 - p

    def likelihood(self, bit, state):
        return self.accuracy if bit == state else 1 - self.accuracy


def potentials(n, model, receipts):
    if n < 1:
        raise ValueError("empty graph")
    result = [[1.0, 1.0] for _ in range(n)]
    for r in receipts:
        if not r.trusted:
            continue
        if not 0 <= r.zone < n or r.bit not in (0, 1):
            raise ValueError("invalid synthetic receipt")
        for s in (0, 1):
            result[r.zone][s] *= model.likelihood(r.bit, s)
    return result


def normalize(v):
    total = sum(v)
    return [x / total for x in v]


def posterior(n, model, receipts):
    """Exact sum-product on a binary chain; O(n) space and time."""
    e = potentials(n, model, receipts)
    forward = [normalize([(1 - model.prior) * e[0][0], model.prior * e[0][1]])]
    for i in range(1, n):
        forward.append(normalize([
            e[i][s] * sum(forward[-1][p] * model.transition(p, s) for p in (0, 1))
            for s in (0, 1)
        ]))
    backward = [[1.0, 1.0] for _ in range(n)]
    for i in range(n - 2, -1, -1):
        backward[i] = normalize([
            sum(model.transition(p, s) * e[i + 1][s] * backward[i + 1][s] for s in (0, 1))
            for p in (0, 1)
        ])
    return [normalize([a * b for a, b in zip(f, g)])[1] for f, g in zip(forward, backward)]


def oracle(n, model, receipts):
    """Independent full-state enumeration for tiny graphs."""
    e = potentials(n, model, receipts)
    total = 0.0
    marginals = [0.0] * n
    for states in itertools.product((0, 1), repeat=n):
        w = model.prior if states[0] else 1 - model.prior
        for i, state in enumerate(states):
            w *= e[i][state]
            if i:
                w *= model.transition(states[i - 1], state)
        total += w
        for i, state in enumerate(states):
            marginals[i] += w * state
    return [x / total for x in marginals]


def risk(probabilities, authority):
    return sum(min(4 * p, 1 - p) if authority.permits(i) else 4 * p
               for i, p in enumerate(probabilities))


def recommend(probabilities, authority):
    return {i for i, p in enumerate(probabilities) if p > 0.2 and authority.permits(i)}


def query_value(n, model, receipts, authority, zone, current):
    p = current[zone]
    q = p * model.accuracy + (1 - p) * (1 - model.accuracy)
    future = sum(weight * risk(posterior(n, model, receipts + [Receipt(zone, bit, True)]), authority)
                 for bit, weight in ((0, 1 - q), (1, q)))
    return risk(current, authority) - future


def episode(seed, n=12, budget=4, shifted=False):
    rng = random.Random(seed)
    model = Model()
    truth = [int(rng.random() < model.prior)]
    for _ in range(n - 1):
        truth.append(int(rng.random() < model.transition(truth[-1], 1)))
    accuracy = 0.65 if shifted else model.accuracy
    def read(i):
        return truth[i] if rng.random() < accuracy else 1 - truth[i]
    initial = [Receipt(i, read(i), True) for i in range(n)]
    initial += [Receipt(i, 1 - truth[i], False) for i in range(n)]
    available = [read(i) for i in range(n)]
    root = Authority(frozenset(range(n)), frozenset())
    cached = root.delegate(range(n))
    authority = cached.revalidate(root.revoke(seed % n))
    order = list(range(n))
    rng.shuffle(order)
    result = {}
    for policy in ("none", "fixed", "random", "voi"):
        receipts = list(initial)
        remaining = set(range(n))
        for _ in range(0 if policy == "none" else min(budget, n)):
            current = posterior(n, model, receipts)
            if policy == "voi":
                i = max(sorted(remaining), key=lambda j: query_value(n, model, receipts, authority, j, current))
            elif policy == "random":
                i = next(j for j in order if j in remaining)
            else:
                i = min(remaining)
            receipts.append(Receipt(i, available[i], True))
            remaining.remove(i)
        p = posterior(n, model, receipts)
        actions = recommend(p, authority)
        fp = sum(i in actions and not s for i, s in enumerate(truth))
        fn = sum(i not in actions and s for i, s in enumerate(truth))
        result[policy] = {"loss": fp + 4 * fn, "fp": fp, "fn": fn,
                          "brier": sum((v - s)**2 for v, s in zip(p, truth)) / n,
                          "scope_violations": sum(not authority.permits(i) for i in actions)}
    return result


def campaign(roots=128):
    start = time.monotonic()
    report = {}
    for split, offset, shifted in (("dev", 1000, False), ("confirm", 2000, False),
                                   ("shift", 3000, True)):
        rows = [episode(offset + i, shifted=shifted) for i in range(roots)]
        report[split] = {p: {metric: sum(row[p][metric] for row in rows) / roots
                              for metric in rows[0][p]} for p in rows[0]}
        report[split]["paired_voi_minus_random"] = sum(row["voi"]["loss"] - row["random"]["loss"] for row in rows) / roots
    return {"roots_per_split": roots, "results": report, "wall_seconds": time.monotonic() - start}


def self_test():
    model = Model()
    for n in range(1, 9):
        for seed in range(10):
            rng = random.Random(seed)
            receipts = [Receipt(i, rng.randrange(2), True) for i in range(n)]
            forged = [Receipt(i, 1 - r.bit, False) for i, r in enumerate(receipts)]
            expected = oracle(n, model, receipts)
            actual = posterior(n, model, receipts + forged)
            assert max(abs(a - b) for a, b in zip(expected, actual)) < 1e-12
            assert actual == posterior(n, model, receipts)
    for mask in range(16):
        for rev in range(16):
            a = Authority(frozenset(i for i in range(4) if mask >> i & 1),
                          frozenset(i for i in range(4) if rev >> i & 1))
            for req in range(16):
                b = a.delegate({i for i in range(4) if req >> i & 1})
                for i in range(4):
                    assert not b.permits(i) or a.permits(i)
                    assert not b.revoke(i).permits(i)
                    assert not b.revalidate(a.revoke(i)).permits(i)
                assert all(b.permits(i) for i in recommend([1.0] * 4, b))
    print("PASS: 80 oracle comparisons, forged receipt invariance, 4096 authority cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--roots", type=int, default=128)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not 1 <= args.roots <= 1000:
            parser.error("roots must be 1..1000")
        print(json.dumps(campaign(args.roots), indent=2))
