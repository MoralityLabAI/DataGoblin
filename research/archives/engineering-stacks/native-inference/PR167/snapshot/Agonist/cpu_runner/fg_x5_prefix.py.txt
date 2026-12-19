"""Prefix-utility optimal proposals for a fixed, unchanged greedy target.

Fit counts on training trajectories. Calibrate source/order/length choices
on separate roots. No runtime target labels beyond committed history.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

H = 8
ORDERS = (1, 2, 3, 4)
LENGTHS = (1, 2, 4, 8)


def prefix_counts(counts: Mapping[tuple[int, ...], int], horizon: int):
    """Count complete prefixes, including multiplicities."""
    if horizon < 1 or any(len(path) < horizon or n <= 0 for path, n in counts.items()):
        raise ValueError("invalid horizon or path counts")
    out: Counter[tuple[int, ...]] = Counter()
    for path, n in counts.items():
        for j in range(1, horizon + 1):
            out[path[:j]] += n
    return out


def optimal_paths(counts: Mapping[tuple[int, ...], int], horizon: int = H):
    """For every length, maximize sum of empirical prefix survival counts.

    Each candidate leaf carries the sum of its ancestor prefix counts.
    Enumerate distinct observed prefixes; O(number of trie nodes) additions
    after prefix counts are built. Ties choose the lexicographically first
    path. An unsupported prefix cannot improve the maximum.
    """
    pc = prefix_counts(counts, horizon)
    values: dict[tuple[int, ...], int] = {(): 0}
    best: dict[int, tuple[tuple[int, ...], int]] = {}
    for j in range(1, horizon + 1):
        for path, count in pc.items():
            if len(path) != j:
                continue
            score = values[path[:-1]] + count
            values[path] = score
            prior = best.get(j)
            if prior is None or score > prior[1] or (score == prior[1] and path < prior[0]):
                best[j] = (path, score)
    return best


def modal_paths(counts: Mapping[tuple[int, ...], int], horizon: int = H):
    """Matched greedy modal-path control, with identical support/counts."""
    pc = prefix_counts(counts, horizon)
    path: tuple[int, ...] = ()
    score = 0
    out = {}
    for j in range(1, horizon + 1):
        path = min(
            (p for p in pc if len(p) == j and p[:-1] == path),
            key=lambda p: (-pc[p], p),
        )
        score += pc[path]
        out[j] = (path, score)
    return out


def fit_tables(records, horizon: int = H):
    """Build both tables from exactly the same fit windows and contexts."""
    counts = defaultdict(Counter)
    for prompt, output in records:
        seq = [*prompt, *output]
        for i in range(len(prompt), len(seq) - horizon):
            future = tuple(seq[i+1:i+1+horizon])
            for order in ORDERS:
                if i+1 >= order:
                    counts[tuple(seq[i-order+1:i+1])][future] += 1
    tables = {"modal": {}, "optimal": {}}
    for key, freq in counts.items():
        support = sum(freq.values())
        for name, fit in (("modal", modal_paths), ("optimal", optimal_paths)):
            paths = fit(freq, horizon)
            tables[name][key] = (
                support, {length: paths[length] for length in LENGTHS if length <= horizon},
            )
    return tables


def choices(table, history: Sequence[int], limit: int, lookup):
    for order in range(min(max(ORDERS), len(history)), 0, -1):
        key = tuple(history[-order:])
        row = table.get(key)
        if row is None or row[0] < 2:
            continue
        for length, (path, _) in row[1].items():
            if length <= limit:
                yield (f"ctx{order}", length), path
    path = tuple(lookup(history, limit))
    for length in LENGTHS:
        if length <= len(path):
            yield ("lookup", length), path[:length]


def accepted(guesses, actual):
    n = 0
    for g, a in zip(guesses, actual, strict=False):
        if g != a:
            break
        n += 1
    return n


def calibrate(table, records, costs, lookup):
    """Expected accepted rows on calibration only, with fixed shrinkage.

    Charge the same measured verifier tariff and support threshold to both
    arms. Actual callback overhead is charged by the full runtime benchmark.
    """
    sums, ns = Counter(), Counter()
    for prompt, output in records:
        seq = [*prompt, *output]
        for i in range(len(prompt), len(seq)-H):
            for cell, guesses in choices(table, seq[:i+1], H, lookup):
                sums[cell] += 1 + accepted(guesses, seq[i+1:])
                ns[cell] += 1
    return {
        cell: (sums[cell]+4)/(ns[cell]+4)/costs[cell[1]]
        for cell in ns if ns[cell] >= 4
    }


class PrefixPolicy:
    def __init__(self, table, calibrated, costs, lookup):
        self.table = table
        self.calibrated = calibrated
        self.serial = 1/costs[0]
        self.lookup = lookup
        self.sources = Counter()

    def __call__(self, history, limit):
        best = self.serial
        chosen = ()
        source = "serial"
        for cell, guesses in choices(self.table, history, limit, self.lookup):
            score = self.calibrated.get(cell, 0.0)
            if score > best:
                best, chosen, source = score, guesses, f"{cell[0]}:{cell[1]}"
        self.sources[source] += 1
        return list(chosen)
