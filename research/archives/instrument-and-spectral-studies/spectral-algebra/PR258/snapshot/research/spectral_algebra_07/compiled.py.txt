"""Compile mini-bucket structure separately from numeric evidence."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from research.spectral_algebra_05.structural import order_for


@dataclass(frozen=True)
class Step:
    inputs: tuple
    shapes: tuple
    shape: tuple
    axis: int
    remainder: tuple
    output: int
    variable: int


@dataclass(frozen=True)
class Program:
    scopes: tuple
    order: tuple
    cap: int
    steps: tuple
    final: tuple
    splits: tuple


def compile_program(scopes, order, cap):
    if cap < 1 or len(set(order)) != len(order):
        raise ValueError('invalid cap or order')
    if set(order) != {v for s in scopes for v in s}:
        raise ValueError('order does not cover variables')
    if any(tuple(sorted(set(s))) != s or len(s) > cap for s in scopes):
        raise ValueError('invalid input scope')
    active = list(enumerate(scopes))
    steps, splits = [], []
    next_id = len(scopes)
    for v in order:
        selected = sorted(((i, s) for i, s in active if v in s), key=lambda f: (-len(f[1]), f[1]))
        active = [(i, s) for i, s in active if v not in s]
        buckets = []
        for i, scope in selected:
            for union, group in buckets:
                if len(union | set(scope)) <= cap:
                    union.update(scope)
                    group.append((i, scope))
                    break
            else:
                buckets.append((set(scope), [(i, scope)]))
        if len(buckets) > 1:
            splits.append(v)
        for union, group in buckets:
            scope = tuple(sorted(union))
            rest = tuple(k for k in scope if k != v)
            steps.append(Step(tuple(i for i, _ in group),
                              tuple(tuple(3 if k in s else 1 for k in scope) for _, s in group),
                              (3,) * len(scope), scope.index(v), rest, next_id, v))
            active.append((next_id, rest))
            next_id += 1
    if any(s for _, s in active):
        raise ValueError('incomplete program')
    return Program(scopes, order, cap, tuple(steps), tuple(i for i, _ in active), tuple(splits))


def evaluate(program, factors):
    """Run a structural program on fresh numerical factors, without numeric reuse."""
    if tuple(s for s, _ in factors) != program.scopes:
        raise ValueError('scope mismatch')
    if any(a.shape != (3,) * len(s) or not np.issubdtype(a.dtype, np.integer) for s, a in factors):
        raise ValueError('invalid cost table')
    tables = {i: a for i, (_, a) in enumerate(factors)}
    trace, entries = [], 0
    for step in program.steps:
        total = np.zeros(step.shape, dtype=np.int64)
        for i, shape in zip(step.inputs, step.shapes, strict=True):
            total += tables.pop(i).reshape(shape)
            entries += total.size
        tables[step.output] = total.min(axis=step.axis)
        if not program.splits:
            trace.append((step.variable, step.remainder, total.argmin(axis=step.axis)))
    lower = sum(int(tables[i]) for i in program.final)
    solution = None
    if not program.splits:
        solution = {}
        for v, scope, argmin in reversed(trace):
            solution[v] = int(argmin[tuple(solution[k] for k in scope)])
    return lower, solution, list(program.splits), entries


class StructuralCache:
    """Bounded entry-count LRU; only symbolic objects are cached."""
    def __init__(self, limit=128):
        if limit < 0:
            raise ValueError('negative cache limit')
        self.limit = limit
        self.orders, self.programs = OrderedDict(), OrderedDict()
        self.order_hits = self.program_hits = 0

    def _store(self, cache, key, value):
        if self.limit:
            cache[key] = value
            if len(cache) > self.limit:
                cache.popitem(last=False)
        return value

    def order(self, factors, variables):
        key = (variables, tuple(s for s, _ in factors))
        if key in self.orders:
            self.order_hits += 1
            self.orders.move_to_end(key)
            return self.orders[key]
        return self._store(self.orders, key, order_for(factors, variables))

    def get(self, factors, order, cap):
        key = (tuple(s for s, _ in factors), tuple(order), cap)
        if key in self.programs:
            self.program_hits += 1
            self.programs.move_to_end(key)
            program = self.programs[key]
        else:
            program = self._store(self.programs, key, compile_program(*key))
        return evaluate(program, factors)
