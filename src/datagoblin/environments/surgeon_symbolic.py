"""Symbolic cube planning with exact, independently admitted policy libraries."""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from time import perf_counter
from types import MappingProxyType
from typing import NamedTuple

FALSE = (0,)
TRUE = (1,)
ZERO = Fraction(0)
ONE = Fraction(1)


def node(i, lo, hi):
    return lo if lo == hi else (2, i, lo, hi)


@cache
def union(a, b):
    if a == TRUE or b == TRUE:
        return TRUE
    if a == FALSE or a == b:
        return b
    if b == FALSE:
        return a
    i = min(a[1], b[1])
    al, ar = a[2:] if a[1] == i else (a, a)
    bl, br = b[2:] if b[1] == i else (b, b)
    return node(i, union(al, bl), union(ar, br))


@cache
def restrict(t, i, bit):
    if t[0] != 2 or t[1] > i:
        return t
    if t[1] == i:
        return t[2 + bit]
    return node(t[1], restrict(t[2], i, bit), restrict(t[3], i, bit))


@cache
def variables(t):
    if t[0] != 2:
        return frozenset()
    return frozenset({t[1]}) | variables(t[2]) | variables(t[3])


def normalize(roots):
    values = set(roots) - {FALSE}
    return (TRUE,) if TRUE in values else tuple(sorted(values))


def build(width, rules):
    if type(width) is not int or width < 0:
        raise ValueError("invalid width")
    actions = {}
    for action, literals in rules:
        assigned = {}
        contradictory = False
        for lit in literals:
            i = abs(lit) - 1
            if not 0 <= i < width:
                raise ValueError("literal outside width")
            bit = int(lit > 0)
            if i in assigned and assigned[i] != bit:
                contradictory = True
            assigned[i] = bit
        root = FALSE if contradictory else TRUE
        if not contradictory:
            for i, bit in sorted(assigned.items(), reverse=True):
                root = node(i, FALSE, root) if bit else node(i, root, FALSE)
        actions[action] = union(actions.get(action, FALSE), root)
    return normalize(actions.values())


@cache
def active(roots):
    return tuple(sorted({i for t in roots for i in variables(t)}))


@cache
def canonical(roots):
    axes = active(roots)
    mapping = {i: j for j, i in enumerate(axes)}

    @cache
    def rename(t):
        return t if t[0] != 2 else node(mapping[t[1]], rename(t[2]), rename(t[3]))

    return normalize(rename(t) for t in roots), axes


def split(roots, i, bit):
    return normalize(restrict(t, i, bit) for t in roots)


class Claim(NamedTuple):
    recovery: Fraction
    negcost: Fraction
    query: int


HALT = Claim(ZERO, ZERO, -1)
RECOVER = Claim(ONE, ZERO, -1)


def terminal(roots, h):
    if roots == (TRUE,):
        return RECOVER
    if not roots or not h:
        return HALT
    return None


def backup(a, b, i):
    return Claim((a.recovery + b.recovery) / 2, (a.negcost + b.negcost) / 2 - 1, i)


def key_for(roots, h):
    normalized, axes = canonical(roots)
    return (normalized, min(h, len(axes))), axes


class Planner:
    def __init__(self, *, compact=True, admitted=None):
        if admitted is not None and not compact:
            raise ValueError("admitted library requires canonical states")
        self.compact = compact
        self.admitted = admitted
        self.memo = {}
        self.stats = Counter()

    def solve(self, roots, h):
        if h < 0:
            raise ValueError("negative budget")
        if self.compact:
            key, axes = key_for(roots, h)
        else:
            axes = active(roots)
            key = roots, min(h, len(axes))
        result = self.solve_key(key)
        if self.compact and result.query >= 0:
            return result._replace(query=axes[result.query])
        return result

    def solve_key(self, key):
        if key in self.memo:
            self.stats['memo_hits'] += 1
            return self.memo[key]
        if self.admitted is not None and key in self.admitted:
            self.stats['library_hits'] += 1
            return self.admitted[key]
        self.stats['states'] += 1
        roots, h = key
        result = terminal(roots, h)
        if result is None:
            self.stats['expanded'] += 1
            result = HALT
            for i in active(roots):
                a = self.solve(split(roots, i, 0), h - 1)
                b = self.solve(split(roots, i, 1), h - 1)
                candidate = backup(a, b, i)
                self.stats['backups'] += 1
                if candidate[:2] > result[:2]:
                    result = candidate
        self.memo[key] = result
        return result


def admit(entries):
    """Check all Bellman alternatives; accept only a closed, exact certificate DAG.

    The proof is a finite collection of immutable (state, horizon, claim) entries.
    The checker reconstructs transitions, never calls Planner, and accepts a tied optimum.
    Only its immutable returned mapping should be used for online transport.
    """
    table = {}
    for key, claim in entries:
        if key in table:
            raise ValueError("duplicate certificate state")
        table[key] = claim
    checked = {}
    stats = Counter()

    @cache
    def validate_tree(t, lower=-1):
        if t in (FALSE, TRUE):
            return
        if (not isinstance(t, tuple) or len(t) != 4 or t[0] != 2
                or type(t[1]) is not int or t[1] <= lower or t[2] == t[3]):
            raise ValueError("invalid ordered reduced decision diagram")
        validate_tree(t[2], t[1])
        validate_tree(t[3], t[1])

    def verify(key):
        if key in checked:
            return checked[key]
        if key not in table:
            raise ValueError("missing child certificate")
        roots, h = key
        for t in roots:
            validate_tree(t)
        if type(h) is not int or h < 0 or key_for(roots, h)[0] != key:
            raise ValueError("noncanonical certificate state")
        claim = table[key]
        if (not isinstance(claim, Claim) or not isinstance(claim.recovery, Fraction)
                or not isinstance(claim.negcost, Fraction) or type(claim.query) is not int):
            raise ValueError("invalid claim")
        expected = terminal(roots, h)
        if expected is not None:
            if claim != expected:
                raise ValueError("invalid terminal claim")
        else:
            options = [HALT]
            for i in active(roots):
                a = verify(key_for(split(roots, i, 0), h - 1)[0])
                b = verify(key_for(split(roots, i, 1), h - 1)[0])
                options.append(backup(a, b, i))
                stats['backups'] += 1
            if claim not in options or claim[:2] != max(x[:2] for x in options):
                raise ValueError("invalid Bellman witness")
        checked[key] = claim
        stats['states'] += 1
        return claim

    for key in table:
        verify(key)
    return MappingProxyType(checked), dict(stats)


TRAIN = (
    ((0, (1, 2)), (1, (3, -4))),
    ((0, (1, -2, 3)), (0, (-1, 2, -3)), (1, (4, 5)), (2, (-4, 6))),
    ((0, (1, 2, 3)), (1, (-1, 4, 5)), (2, (-2, -4, 6))),
    ((0, (1, 2)), (0, (-1, -2)), (1, (3, 4, -5)), (2, (-3, 6))),
)
TEST = (
    ((0, (1, 2, -3)), (1, (-1, 4)), (2, (2, -4, 5))),
    ((0, (1, 2)), (0, (-1, 3)), (1, (-2, -3, 4))),
    ((0, (1, 2, 3, 4)), (1, (-1, 2, -3, 5)), (2, (-2, 4, 6)), (3, (-4, -5, -6))),
    ((0, (1, 2, 7)), (0, (-1, 3, 8)), (1, (-2, -3, 4)), (2, (5, 6, -7))),
)


def embed(width, rules):
    k = max(abs(lit) for _, ls in rules for lit in ls)
    axes = tuple(1 + i * (width - 1) // max(1, k - 1) for i in range(k))
    return tuple((a, tuple((1 if lit > 0 else -1) * axes[abs(lit) - 1] for lit in ls)) for a, ls in rules)


def clear_caches():
    for f in (union, restrict, variables, active, canonical):
        f.cache_clear()


def campaign():
    clear_caches()
    start = perf_counter()
    offline = Planner()
    for rules in TRAIN:
        roots = build(8, rules)
        for h in range(1, 7):
            offline.solve(roots, h)
    build_s = perf_counter() - start
    start = perf_counter()
    admitted, verify_stats = admit(tuple(offline.memo.items()))
    verify_s = perf_counter() - start
    rows = []
    total_checks = 0
    for name, rulesets in (('renamed', TRAIN), ('structural', TEST)):
        cases = [(width, rules, h) for width in (16, 32, 64) for rules in rulesets for h in range(1, 7)]
        expected = None
        for mode in ('raw', 'canonical', 'admitted'):
            clear_caches()
            planner = Planner(compact=mode != 'raw', admitted=admitted if mode == 'admitted' else None)
            start = perf_counter()
            answers = []
            for width, rules, h in cases:
                roots = build(width, embed(width, rules))
                answers.append(planner.solve(roots, h))
            elapsed = perf_counter() - start
            rows.append({'cohort': name, 'mode': mode, 'roots': len(cases), **planner.stats, 'seconds': elapsed})
            if expected is None:
                expected = answers
            oracle = Planner(compact=False)
            for (width, rules, h), got, target in zip(cases, answers, expected, strict=True):
                assert got[:2] == target[:2]
                if got.query >= 0:
                    roots = build(width, embed(width, rules))
                    assert got.query in active(roots)
                    a = oracle.solve(split(roots, got.query, 0), h - 1)
                    b = oracle.solve(split(roots, got.query, 1), h - 1)
                    assert backup(a, b, got.query) == got
                total_checks += 1
    return {'library_entries': len(admitted), 'offline': dict(offline.stats), 'offline_s': build_s,
            'verifier': verify_stats, 'verifier_s': verify_s, 'comparisons': total_checks, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
