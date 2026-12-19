"""PKM-15: exact address-sharing and sparse domain overlay pilot.

All one-hop facts are visible during fitting. No composed queries are used.
This is a deterministic address allocator, not a learned neural PKM router.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

SEEDS = (101, 103, 107, 109, 113, 127, 131, 137)
N = 64
R = 8
S = N * R


def worlds(seed, shared_relations):
    rng = np.random.default_rng(seed)
    base = np.stack([np.arange(N)] + [rng.permutation(N) for _ in range(R - 1)])
    other = base.copy()
    for rel in range(shared_relations, R):
        other[rel] = rng.permutation(N)
    return np.stack([base, other]).astype(np.uint8)


def evaluate(table, truth):
    one = np.mean(table == truth, axis=(1, 2))
    # All ordered nonidentity relation pairs; intermediate outputs come from prediction.
    two = []
    four = []
    for d in range(2):
        pair = [(table[d, b, table[d, a]] == truth[d, b, truth[d, a]]).mean()
                for a, b in itertools.product(range(1, R), repeat=2)]
        path = []
        for rels in itertools.product(range(1, R), repeat=4):
            pred = gold = np.arange(N)
            for rel in rels:
                pred = table[d, rel, pred]
                gold = truth[d, rel, gold]
            path.append(np.mean(pred == gold))
        two.append(float(np.mean(pair)))
        four.append(float(np.mean(path)))
    return dict(one=one.tolist(), two=two, four=four)


def overlay(truth, rows, seed):
    flat = truth.reshape(2, S)
    conflicts = np.flatnonzero(flat[0] != flat[1])
    # Random tie break; no development outcomes determine which conflicts are allocated.
    chosen = np.sort(np.random.default_rng(seed).permutation(conflicts)[:max(0, rows - S)])
    delta = np.full(S, -1, dtype=np.int16)
    delta[chosen] = np.arange(len(chosen), dtype=np.int16)
    values = np.concatenate([flat[0], flat[1, chosen]])
    address = np.arange(S)
    second = np.where(delta >= 0, S + delta, address)
    pred = values[np.stack([address, second])].reshape(2, R, N)
    return pred, len(conflicts), len(chosen), delta.nbytes, values.nbytes


def hashed(truth, rows, seed):
    flat = truth.reshape(-1)
    # Randomized domain-aware slot assignment with a fixed, public mapping.
    # Each logical fact gets a different slot when rows >= 1024.
    perm = np.random.default_rng(seed).permutation(2 * S)
    addresses = perm % rows
    counts = np.zeros((rows, N), dtype=np.int32)
    np.add.at(counts, (addresses, flat), 1)
    values = counts.argmax(axis=1).astype(np.uint8)
    return values[addresses].reshape(2, R, N), values.nbytes, addresses.astype(np.uint16).nbytes


def run(seed, shared, rows):
    truth = worlds(seed, shared)
    pred, conflicts, allocated, directory_bytes, value_bytes = overlay(truth, rows, seed + 1000)
    hp, hash_bytes, hash_directory = hashed(truth, rows, seed + 1000)
    # One-hop ceiling for a fact-address-anchored base and a limited number of overrides.
    ceiling = 1 - max(0, conflicts - (rows - S)) / (2 * S)
    out = evaluate(pred, truth)
    assert abs(np.mean(out['one']) - ceiling) < 1e-12
    return dict(seed=seed, shared_relations=shared, row_budget=rows, conflicts=conflicts,
                allocated=allocated, overlay=out, hashed=evaluate(hp, truth),
                anchored_one_hop_ceiling=ceiling, overlay_value_bytes=value_bytes,
                overlay_directory_bytes=directory_bytes, hash_value_bytes=hash_bytes,
                hash_directory_bytes=hash_directory,
                # Hypothetical 64-wide FP32 learned values, same address metadata.
                overlay_vector_bytes=value_bytes * 64 * 4 + directory_bytes,
                hash_vector_bytes=hash_bytes * 64 * 4 + hash_directory,
                separate_vector_bytes=2 * S * 64 * 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    rows = [run(seed, shared, budget) for seed, shared, budget in
            itertools.product(SEEDS, (1, 3, 5, 7), (512, 640, 768, 896, 1024))]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='exact deterministic allocation; observed one-hop facts only', rows=rows), f, indent=2)


if __name__ == '__main__':
    main()
