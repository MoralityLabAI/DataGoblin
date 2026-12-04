"""Exact, offline GF(2) multiplication-tensor pilot."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from functools import lru_cache


def linear(columns, x):
    y = 0
    for i, c in enumerate(columns):
        if (x >> i) & 1:
            y ^= c
    return y


def mul(a, b, modulus, d):
    z = 0
    while b:
        if b & 1:
            z ^= a
        a <<= 1
        b >>= 1
    while z.bit_length() > d:
        z ^= modulus << (z.bit_length() - d - 1)
    return z


def rank_one(term, d):
    u, v, w = term
    return sum(1 << ((i * d + j) * d + k) for i in range(d) for j in range(d)
               for k in range(d) if (u >> i) & (v >> j) & (w >> k) & 1)


def tensor(terms, d):
    out = 0
    for term in terms:
        out ^= rank_one(term, d)
    return out


def schoolbook(modulus, basis):
    d = len(basis)
    inv = {linear(basis, x): x for x in range(1 << d)}
    if len(inv) != 1 << d:
        raise ValueError("singular basis")
    terms = []
    for i, j in itertools.product(range(d), repeat=2):
        w = inv[mul(basis[i], basis[j], modulus, d)]
        if w:
            terms.append((1 << i, 1 << j, w))
    return tuple(terms)


def evaluate(terms, a, b):
    y = 0
    for u, v, w in terms:
        if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1):
            y ^= w
    return y


def verify(terms, modulus, basis):
    d = len(basis)
    if d not in (2, 3) or not (1 << d) <= modulus < (1 << (d + 1)):
        return False
    if any(not 0 < c < 1 << d for c in basis) or len({linear(basis, x) for x in range(1 << d)}) != 1 << d:
        return False
    if any(len(t) != 3 or any(not 0 < x < 1 << d for x in t) for t in terms):
        return False
    return all(linear(basis, evaluate(terms, a, b)) == mul(linear(basis, a), linear(basis, b), modulus, d)
               for a, b in itertools.product(range(1 << d), repeat=2))


def xor_cost(terms, d):
    """Explicit circuit cost: cache identical input forms; sum each output independently."""
    return (sum(u.bit_count() - 1 for u in {t[0] for t in terms})
            + sum(v.bit_count() - 1 for v in {t[1] for t in terms})
            + sum(max(0, sum((t[2] >> k) & 1 for t in terms) - 1) for k in range(d)))


def bases(d):
    for columns in itertools.product(range(1, 1 << d), repeat=d):
        if len({linear(columns, x) for x in range(1 << d)}) == 1 << d:
            yield columns


def map_cost(columns):
    return sum(max(0, sum((c >> k) & 1 for c in columns) - 1) for k in range(len(columns)))


def boundary_cost(basis):
    inv = {linear(basis, x): x for x in range(1 << len(basis))}
    return 2 * map_cost(tuple(inv[1 << k] for k in range(len(basis)))) + map_cost(basis)


@lru_cache(maxsize=1)
def index2():
    """Exhaust all 27 choose <=4 distinct rank-one terms, including the empty sum."""
    atoms = tuple(itertools.product(range(1, 4), repeat=3))
    masks = {t: rank_one(t, 2) for t in atoms}
    best = defaultdict(dict)
    for r in range(5):
        for terms in itertools.combinations(atoms, r):
            target = 0
            for t in terms:
                target ^= masks[t]
            cost = xor_cost(terms, 2)
            if r not in best[target] or (cost, terms) < best[target][r]:
                best[target][r] = (cost, terms)
    return dict(best)


def pairwise(modulus, d):
    """Polynomial convolution via d diagonal products and choose(d,2) cross products."""
    def power(k):
        return mul(1 << k, 1, modulus, d)

    terms = []
    for i in range(d):
        w = power(2 * i)
        for j in range(d):
            if i != j:
                w ^= power(i + j)
        if w:
            terms.append((1 << i, 1 << i, w))
    for i, j in itertools.combinations(range(d), 2):
        w = power(i + j)
        if w:
            terms.append(((1 << i) ^ (1 << j), (1 << i) ^ (1 << j), w))
    return tuple(terms)


def transport(terms, basis):
    """Transport standard-coordinate multiplication terms into an invertible basis."""
    inv = {linear(basis, x): x for x in range(1 << len(basis))}

    def pull(form):
        return sum(((form & c).bit_count() & 1) << i for i, c in enumerate(basis))

    return tuple((pull(u), pull(v), inv[w]) for u, v, w in terms)


def field_lower_bound(modulus, d):
    """Count active forms over all nonzero inputs of a division algebra."""
    q = 1 << d
    if any(mul(a, b, modulus, d) == 0 for a, b in itertools.product(range(1, q), repeat=2)):
        return None
    return max(2 * d - 1, (d * (q - 1) + q // 2 - 1) // (q // 2))


def frontier(rows, cost_key):
    best = []
    for row in sorted(rows, key=lambda r: (r["rank"], r[cost_key], r["basis"], r["terms"])):
        if not any(r["rank"] <= row["rank"] and r[cost_key] <= row[cost_key] for r in best):
            best.append(row)
    return best


def row(terms, modulus, basis, arm):
    if not verify(terms, modulus, basis):
        raise ValueError("invalid certificate")
    cost = xor_cost(terms, len(basis))
    boundary = boundary_cost(basis)
    return dict(arm=arm, modulus=modulus, basis=basis, terms=terms, rank=len(terms),
                xor_native=cost, xor_external=cost + boundary, boundary=boundary)


def run():
    idx = index2()
    cases = []
    for modulus in range(4, 8):
        fixed = (1, 2)
        baseline = row(schoolbook(modulus, fixed), modulus, fixed, "schoolbook")
        rows = []
        for basis in bases(2):
            for _, terms in idx[tensor(schoolbook(modulus, basis), 2)].values():
                rows.append(row(terms, modulus, basis, "exhaustive"))
        fixed_rows = [r for r in rows if r["basis"] == fixed]
        cases.append(dict(modulus=modulus, dimension=2, baseline=baseline,
                          field_lower_bound=field_lower_bound(modulus, 2),
                          fixed_frontier=frontier(fixed_rows, "xor_native"),
                          native_frontier=frontier(rows, "xor_native"),
                          external_frontier=frontier(rows, "xor_external")))
    for modulus in range(8, 16):
        fixed = (1, 2, 4)
        candidates = [row(schoolbook(modulus, fixed), modulus, fixed, "schoolbook"),
                      row(pairwise(modulus, 3), modulus, fixed, "pairwise")]
        rows = []
        for basis in bases(3):
            rows.append(row(schoolbook(modulus, basis), modulus, basis, "schoolbook"))
            rows.append(row(transport(pairwise(modulus, 3), basis), modulus, basis, "pairwise"))
        cases.append(dict(modulus=modulus, dimension=3, candidates=candidates,
                          field_lower_bound=field_lower_bound(modulus, 3),
                          native_frontier=frontier(rows, "xor_native"),
                          external_frontier=frontier(rows, "xor_external")))
    return dict(schema="spectral-algebra-01/v1", exact_dimension_two=True, cases=cases,
                indexed_tensors=len(idx), enumerated_subsets=sum(math.comb(27, r) for r in range(5)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(run(), f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
