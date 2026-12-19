"""Public contract-family transfer pilot; NumPy only, no external models or privileged actions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

N = 6
FULL = (1 << (1 << N)) - 1
MASKS = tuple(sum(1 << w for w in range(1 << N) if w & (1 << i)) for i in range(N))
# Each entry is (action, required signed field indices). 1..6 true, -1..-6 false.
TRAIN = (
    ((0, (1, 2)), (1, (3, 4))),
    ((0, (1, -2)), (1, (1, 3)), (2, (1, -4))),
    ((0, (1, 2)), (1, (-3, 4)), (2, (5, -6))),
    ((0, (-1, 2, 3)), (1, (4, -5, 6))),
)
TEST = (
    ((0, (1, 2, -3)), (1, (-1, 4)), (2, (2, -4, 5))),
    ((0, (1, 2)), (0, (-1, 3)), (1, (-2, -3, 4))),
    ((0, (1, 2, 3)), (0, (-1, 2, 3)), (1, (-4, 5, 6))),
    ((0, (1, -2, 3)), (1, (-1, 2, 4)), (2, (-3, -4, 5)), (3, (2, -5, 6))),
)


def clause_mask(literals):
    mask = FULL
    for lit in literals:
        axis = MASKS[abs(lit) - 1]
        mask &= axis if lit > 0 else FULL ^ axis
    return mask


@dataclass(frozen=True)
class Contract:
    masks: tuple[int, ...]

    @classmethod
    def build(cls, rules):
        masks = [0] * (1 + max(a for a, _ in rules))
        for action, literals in rules:
            masks[action] |= clause_mask(literals)
        return cls(tuple(masks))

    def certified(self, support):
        return next((a for a, mask in enumerate(self.masks) if support and support & mask == support), -1)

    def recoverable(self, world):
        return any(mask & world for mask in self.masks)

    def plan(self, support, budget):
        return optimal_plan(self, support, budget)

    def targets(self, support, budget):
        n = support.bit_count()
        for i, left, right in branches(support):
            a, b, _ = self.plan(left, budget - 1)
            c, d, _ = self.plan(right, budget - 1)
            yield i, (a + c + (b + d - n) / 100) / n

    def features(self, support, budget):
        def stats(s):
            n = s.bit_count()
            coverage = [(s & mask).bit_count() / n for mask in self.masks]
            return (max(coverage), sum(coverage) / len(coverage), float(max(coverage) == 1))

        root = stats(support)
        for i, left, right in branches(support):
            a, b = sorted((stats(left), stats(right)))
            yield i, (budget / N, support.bit_count() / 64, len(self.masks) / 4, *root, *a, *b)


@cache
def optimal_plan(self, support, budget):
    n = support.bit_count()
    if self.certified(support) >= 0:
        return n, 0, -1
    best = (0, 0, -1)
    if budget:
        for i, left, right in branches(support):
            a, b, _ = self.plan(left, budget - 1)
            c, d, _ = self.plan(right, budget - 1)
            candidate = (a + c, b + d - n, i)
            if candidate[:2] > best[:2]:
                best = candidate
    return best


@cache
def branches(support):
    return tuple(
        (i, support & (FULL ^ m), support & m)
        for i, m in enumerate(MASKS)
        if support & m and support & (FULL ^ m)
    )


def all_supports():
    for values in product((-1, 0, 1), repeat=N):
        yield clause_mask(tuple((i + 1) * (1 if v else -1) for i, v in enumerate(values) if v != -1))


def training_data(contracts):
    x, y = [], []
    for c in contracts:
        for support in all_supports():
            if c.certified(support) >= 0:
                continue
            for budget in range(1, N + 1):
                targets = dict(c.targets(support, budget))
                for i, f in c.features(support, budget):
                    x.append(f)
                    y.append(targets[i])
    return np.asarray(x), np.asarray(y)


def train_mlp(x, y, seed=17):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.2, (x.shape[1], 16))
    b = np.zeros(16)
    v = rng.normal(0, 0.2, 16)
    c = 0.0
    for _ in range(45):
        order = rng.permutation(len(y))
        for batch in np.array_split(order, 32):
            xb, yb = x[batch], y[batch]
            h = np.tanh(xb @ w + b)
            err = (h @ v + c - yb) / len(batch)
            grad = err[:, None] * v * (1 - h * h)
            w -= 0.12 * (xb.T @ grad)
            b -= 0.12 * grad.sum(axis=0)
            v -= 0.12 * (h.T @ err)
            c -= 0.12 * err.sum()
    return lambda x: np.tanh(x @ w + b) @ v + c


def train_retrieval(x, y):
    # Deduplicate feature vectors; use exact nearest prototype on misses.
    prototypes, inverse = np.unique(x, axis=0, return_inverse=True)
    sums = np.bincount(inverse, weights=y)
    values = sums / np.bincount(inverse)

    @cache
    def predict_one(f):
        distances = ((prototypes - np.asarray(f)) ** 2).sum(axis=1)
        return float(values[np.argmin(distances)])

    return lambda x: np.asarray([predict_one(tuple(row)) for row in x]), len(prototypes)


def evaluate(c, budget, policy, predict=None):
    @cache
    def query(support, remaining):
        candidates = tuple(c.features(support, remaining))
        if not candidates:
            return -1
        if policy == "fixed":
            return candidates[0][0]
        if policy == "oracle":
            return c.plan(support, remaining)[2]
        features = np.asarray([f for _, f in candidates])
        if policy == "greedy":
            scores = 2 * (features[:, 8] + features[:, 11]) + features[:, 6] + features[:, 9]
        else:
            scores = predict(features)
        best = int(np.argmax(scores))
        # With enough budget to resolve the full support, never abstain while recovery is possible.
        if (
            policy == "retrieval_guard" and scores[best] <= 0
            and remaining >= len(candidates) and any(support & mask for mask in c.masks)
        ):
            return candidates[best][0]
        return candidates[best][0] if policy == "greedy" or scores[best] > 0 else -1

    recovered = queries = possible = rejected = 0
    for w in range(64):
        world = 1 << w
        roots = (FULL, *(m if world & m else FULL ^ m for m in MASKS))
        for support in roots:
            possible += int(c.recoverable(world))
            for remaining in range(budget, -1, -1):
                action = c.certified(support)
                if action >= 0:
                    assert c.masks[action] & world
                    recovered += 1
                    break
                if not remaining:
                    break
                i = query(support, remaining)
                if i == -1:
                    break
                valid = {j for j, _, _ in branches(support)}
                if i not in valid:
                    rejected += 1
                    break
                queries += 1
                m = MASKS[i]
                support &= m if world & m else FULL ^ m
    return {"recovered": recovered, "possible": possible, "queries": queries, "rejected": rejected, "episodes": 448}


def main():
    train = tuple(Contract.build(r) for r in TRAIN)
    test = tuple(Contract.build(r) for r in TEST)
    x, y = training_data(train)
    mlps = tuple(train_mlp(x, y, seed) for seed in (17, 29, 43))
    retrieval, prototypes = train_retrieval(x, y)
    rows = []
    for budget in range(1, 7):
        policies = (
            ("fixed", None), ("greedy", None), ("mlp17", mlps[0]), ("mlp29", mlps[1]),
            ("mlp43", mlps[2]), ("retrieval", retrieval), ("retrieval_guard", retrieval), ("oracle", None),
        )
        for name, predict in policies:
            families = [evaluate(c, budget, name, predict) for c in test]
            rows.append({"budget": budget, "policy": name, **{k: sum(r[k] for r in families) for k in families[0]}})
    print(json.dumps({"train_examples": len(y), "prototypes": prototypes, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
