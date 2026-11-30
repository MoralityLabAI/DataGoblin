"""Anytime weighted recovery: exact support, local witnesses and global regret bounds."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from random import Random
from time import perf_counter

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_approx as sa


@dataclass(frozen=True)
class Record:
    lower: int
    upper: int
    expanded: bool = False
    query: int = -1
    recover: bool = False


@dataclass(frozen=True)
class Hint:
    query: int
    outcome: int
    horizon: int
    mass: int
    lower: int
    upper: int


class Domain:
    def __init__(self, p, penalty):
        self.p = p
        self.penalty = Fraction(penalty)
        if self.penalty < 0:
            raise ValueError('negative query penalty')
        self.a, self.b = self.penalty.numerator, self.penalty.denominator
        self.union = 0
        for mask in p.masks:
            self.union |= mask

    def mass(self, s):
        return self.p.mass(s)

    def base(self, s, h):
        if not s or s & ~self.p.support or not 0 <= h <= self.p.n:
            raise ValueError('invalid state')
        terminal = self.p.terminal(s, h)
        if terminal is not None:
            value = self.b * terminal[0]
            return Record(value, value, recover=bool(value))
        # Any nonhalt policy must first pay for one query on the entire support.
        upper = max(0, self.b * self.p.mass(s & self.union) - self.a * self.p.mass(s))
        return Record(0, upper)

    def edges(self, s, h):
        if h:
            for i, axis in enumerate(self.p.axes):
                lo, hi = s & ~axis, s & axis
                if lo and hi:
                    yield i, (lo, h - 1), (hi, h - 1)

    def backup(self, key, edges, records):
        s, _ = key
        base = self.base(*key)
        cost = self.a * self.p.mass(s)
        lower, upper, choice = 0, 0, -1
        for i, lo, hi in edges:
            l = records[lo].lower + records[hi].lower - cost
            u = records[lo].upper + records[hi].upper - cost
            if l > lower:
                lower, choice = l, i
            upper = max(upper, u)
        return Record(lower, min(base.upper, upper), True, choice)


class Anytime:
    """A proposer can schedule refinement; only the environment computes intervals."""

    def __init__(self, p, penalty=Fraction(1, 20), proposer=None):
        self.domain = Domain(p, penalty)
        self.proposer = proposer
        self.records = {}
        self.graph = {}
        self.parents = defaultdict(set)
        self.stats = Counter()

    def ensure(self, key):
        if key not in self.records:
            self.records[key] = self.domain.base(*key)
            self.stats['states'] += 1
        return self.records[key]

    def expand(self, key):
        old = self.ensure(key)
        if old.expanded or old.lower == old.upper:
            raise ValueError('state cannot be refined')
        edges = tuple(self.domain.edges(*key))
        self.graph[key] = edges
        for _, lo, hi in edges:
            for child in (lo, hi):
                self.ensure(child)
                self.parents[child].add(key)
        self.stats['expansions'] += 1
        self.stats['edges_created'] += len(edges)
        # Every dependency strictly decreases horizon; recompute affected ancestors bottom up.
        ancestors, pending = {key}, [key]
        while pending:
            for parent in self.parents[pending.pop()]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.append(parent)
        for parent in sorted(ancestors, key=lambda k: k[1]):
            prior = self.records[parent]
            record = self.domain.backup(parent, self.graph[parent], self.records)
            assert prior.lower <= record.lower <= record.upper <= prior.upper
            self.records[parent] = record
            self.stats['edge_updates'] += len(self.graph[parent])

    def frontier(self, root):
        key = root
        while self.records[key].expanded:
            record = self.records[key]
            assert record.upper > record.lower
            # Descend through an optimistic alternative. Cost is identical for every query here.
            i, lo, hi = max(self.graph[key], key=lambda edge: (
                sum(self.records[c].upper for c in edge[1:]),
                sum(self.records[c].lower for c in edge[1:]), -edge[0]))
            choices = tuple((outcome, c) for outcome, c in enumerate((lo, hi))
                            if self.records[c].upper > self.records[c].lower)
            assert choices
            best = max(range(len(choices)), key=lambda j, choices=choices: (
                self.records[choices[j][1]].upper - self.records[choices[j][1]].lower, -j))
            if self.proposer is not None and len(choices) > 1:
                hints = tuple(Hint(i, outcome, c[1], self.domain.mass(c[0]),
                                   self.records[c].lower, self.records[c].upper) for outcome, c in choices)
                try:
                    proposed = self.proposer(hints)
                except Exception:
                    proposed = None
                if type(proposed) is int and 0 <= proposed < len(choices):
                    best = proposed
                    self.stats['accepted_hints'] += 1
                else:
                    self.stats['rejected_hints'] += 1
            key = choices[best][1]
        return key

    def refine(self, s, h, epsilon=Fraction(0), max_expansions=None):
        epsilon = Fraction(epsilon)
        if epsilon < 0 or (max_expansions is not None and
                           (type(max_expansions) is not int or max_expansions < 0)):
            raise ValueError('invalid stopping budget')
        root = s, h
        record = self.ensure(root)
        target = epsilon * self.domain.b * self.domain.mass(s)
        used = 0
        while record.upper - record.lower > target:
            if max_expansions is not None and used >= max_expansions:
                break
            self.expand(self.frontier(root))
            record = self.records[root]
            used += 1
        return record

    def policy(self, key):
        record = self.records[key]
        if record.query < 0:
            return ad.Policy(recover=record.recover)
        _, lo, hi = next(edge for edge in self.graph[key] if edge[0] == record.query)
        return ad.Policy(record.query, children=(self.policy(lo), self.policy(hi)))

    def certificate(self, root):
        result, pending = {}, [root]
        while pending:
            key = pending.pop()
            if key not in result:
                result[key] = self.records[key]
                if result[key].expanded:
                    pending.extend(child for edge in self.graph[key] for child in edge[1:])
        return result


def check(p, penalty, root, certificate):
    """Reconstruct every local alternative; no search or proposer calls during admission."""
    domain = Domain(p, penalty)
    verified = {}

    def visit(key):
        if key in verified:
            return verified[key]
        if key not in certificate:
            raise ValueError('missing certificate state')
        record = certificate[key]
        if (type(record) is not Record or type(record.lower) is not int or type(record.upper) is not int
                or type(record.expanded) is not bool or type(record.recover) is not bool
                or type(record.query) is not int):
            raise ValueError('invalid record')
        base = domain.base(*key)
        if record.expanded:
            if base.lower == base.upper:
                raise ValueError('expanded closed state')
            edges = tuple(domain.edges(*key))
            for _, lo, hi in edges:
                visit(lo)
                visit(hi)
            expected = domain.backup(key, edges, verified)
        else:
            expected = base
        if record != expected:
            raise ValueError('invalid interval or witness')
        verified[key] = record
        return record

    result = visit(root)
    if len(verified) != len(certificate):
        raise ValueError('unreachable certificate state')
    return result


class IntegerExact:
    """Matched integer-score full dynamic programming, with the same base bounds."""

    def __init__(self, p, penalty):
        self.domain = Domain(p, penalty)
        self.memo = {}
        self.stats = Counter()

    def solve(self, s, h):
        key = s, h
        if key in self.memo:
            return self.memo[key]
        self.stats['states'] += 1
        base = self.domain.base(s, h)
        best = base.lower
        if base.upper > base.lower:
            cost = self.domain.a * self.domain.mass(s)
            for _, lo, hi in self.domain.edges(s, h):
                best = max(best, self.solve(*lo) + self.solve(*hi) - cost)
                self.stats['backups'] += 1
        self.memo[key] = best
        return best


def shallow(hints):
    return min(range(len(hints)), key=lambda i: (hints[i].mass, i))


def fixture(n, strength, seed):
    p = sa.fixture(n, strength, seed)
    # A harder structural variant with disjoint three- and two-field predicates.
    first = sum(1 << w for w in range(1 << n) if w & 7 == 7)
    second = sum(1 << w for w in range(1 << n) if w & 24 == 24)
    return sa.Problem(n, (first, second), p.weights)


def campaign():
    rows = []
    penalty = Fraction(1, 20)
    for width, strength, variant in product((6, 7), (1, 4, 16), ('base', 'changed')):
        p = sa.fixture(width, strength) if variant == 'base' else fixture(width, strength, 11)
        for h in (2, 3, 4):
            root = p.support, h
            oracle = sa.Planner(p, penalty=penalty)
            exact = oracle.solve(*root)
            opt = exact[0] * 20 + exact[1]
            matched = IntegerExact(p, penalty)
            start = perf_counter()
            assert matched.solve(*root) == opt
            exact_s = perf_counter() - start
            for mode in ('gap', 'small_mass'):
                planner = Anytime(p, penalty, None if mode == 'gap' else shallow)
                # One run is refined progressively; each row is cumulative work at that tolerance.
                elapsed = 0.0
                for eps in (Fraction(1, 4), Fraction(1, 10), Fraction(1, 20), Fraction(0)):
                    start = perf_counter()
                    got = planner.refine(*root, eps)
                    elapsed += perf_counter() - start
                    start = perf_counter()
                    assert check(p, penalty, root, planner.certificate(root)) == got
                    check_s = perf_counter() - start
                    claim = ad.replay(p, *root, planner.policy(root))
                    assert claim[0] * 20 + claim[1] == got.lower
                    assert got.lower <= opt <= got.upper
                    denom = 20 * p.mass(root[0])
                    assert Fraction(got.upper - got.lower, denom) <= eps
                    rows.append({'width': width, 'strength': strength, 'variant': variant, 'horizon': h,
                                 'mode': mode, 'epsilon': float(eps), 'regret': (opt - got.lower) / denom,
                                 'gap': (got.upper - got.lower) / denom, 'seconds': elapsed,
                                 'exact_seconds': exact_s, 'exact_backups': matched.stats['backups'],
                                 'exact_states': matched.stats['states'], 'check_seconds': check_s,
                                 'reference_backups': oracle.stats['backups'], **planner.stats})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
