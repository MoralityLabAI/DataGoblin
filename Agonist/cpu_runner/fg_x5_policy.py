"""FG-X5.5: local calibrated prefix survival and causal per-request feedback."""
from __future__ import annotations

from collections import defaultdict

H = 8
LENGTHS = (1, 2, 4, 8)


def prefix_acceptance(guesses, actual):
    count = 0
    for g, a in zip(guesses, actual, strict=False):
        if g != a:
            break
        count += 1
    return count


def options(table, history, limit, lookup):
    for k in range(min(4, len(history)), 0, -1):
        key = tuple(history[-k:])
        row = table.get(key)
        if row is not None and row[1] >= 2:
            yield f"ctx{k}", key, row[0][:limit]
    seq = lookup(history, limit)
    if seq:
        yield "lookup", tuple(history[-4:]), tuple(seq)


def update(cells, key, guesses, n):
    """Track P(prefix j accepted); rejected tails count as failed prefixes."""
    row = cells.setdefault(key, [[0, 0] for _ in range(H)])
    for j in range(len(guesses)):
        row[j][0] += int(j < n)
        row[j][1] += 1


def offline_survival(table, records, lookup):
    global_cells, local_cells = {}, {}
    for prompt, output in records:
        seq = [*prompt, *output]
        for i in range(len(prompt), len(seq)-H):
            for source, key, guesses in options(table, seq[:i+1], H, lookup):
                n = prefix_acceptance(guesses, seq[i+1:])
                update(global_cells, source, guesses, n)
                update(local_cells, (source, key), guesses, n)
    return global_cells, local_cells


def estimate(global_cells, local_cells, online_global, online_local, source, key, length):
    """Expected committed rows: one known token plus prefix survival sum."""
    total = 1.0
    g = global_cells.get(source)
    loc = local_cells.get((source, key))
    og = online_global.get(source)
    ol = online_local.get((source, key))
    for j in range(length):
        gs, gn = g[j] if g else (0, 0)
        prior = (gs + 1)/(gn + 5)
        os, on = og[j] if og else (0, 0)
        prior = (4*prior + os)/(4 + on)
        ls, ln = loc[j] if loc else (0, 0)
        xs, xn = ol[j] if ol else (0, 0)
        total += (4*prior + ls + 3*xs)/(4 + ln + 3*xn)
    return total


class SurvivalPolicy:
    def __init__(self, table, global_cells, local_cells, costs, lookup, *, online):
        self.table = table
        self.global_cells = global_cells
        self.local_cells = local_cells
        self.costs = costs
        self.lookup = lookup
        self.online = online
        self.online_global = {}
        self.online_local = {}
        self.pending = None
        self.sources = defaultdict(int)
        self.feedback = 0
        self.feedback_accepted = 0
        self.feedback_proposed = 0

    def observe(self, history):
        if self.pending is None:
            return
        pos, source, key, guesses = self.pending
        actual = history[pos:pos+len(guesses)]
        n = prefix_acceptance(guesses, actual)
        # A visible mismatch determines all longer prefix failures.
        # Otherwise wait for enough committed tokens; never use reference output.
        if n == len(actual) and len(actual) < len(guesses):
            return
        update(self.online_global, source, guesses, n)
        update(self.online_local, (source, key), guesses, n)
        self.feedback += 1
        self.feedback_accepted += n
        self.feedback_proposed += len(guesses)
        self.pending = None

    def __call__(self, history, limit):
        if self.online:
            self.observe(history)
        best = (1/self.costs[0], "serial", (), ())
        for source, key, guesses in options(self.table, history, limit, self.lookup):
            for length in LENGTHS:
                if length > len(guesses):
                    continue
                expected = estimate(self.global_cells, self.local_cells,
                                    self.online_global, self.online_local,
                                    source, key, length)
                score = expected/self.costs[length]
                if score > best[0]:
                    best = (score, source, key, guesses[:length])
        _, source, key, guesses = best
        self.sources[source] += 1
        if self.online and guesses:
            if self.pending is not None:
                raise RuntimeError("previous proposal feedback unresolved")
            self.pending = (len(history), source, key, guesses)
        return list(guesses)
