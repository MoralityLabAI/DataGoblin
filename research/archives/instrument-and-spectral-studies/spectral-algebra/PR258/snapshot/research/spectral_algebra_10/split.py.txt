"""Split-local integer moment matching; deterministic replay of zero-sum moves."""
import itertools

import numpy as np

from research.spectral_algebra_07.compiled import compile_program
from research.spectral_algebra_08.dual import apply_shift, rebalance


def evaluate(factors, order, cap, moves=None):
    """Run shifted mini-bucket elimination; replay validates the supplied moves.

    Each split is reparameterized *after* summing its constituent factors. For
    a fixed residual assignment, the sum of the shifted group functions is
    unchanged; minimizing each separately remains a lower bound.
    """
    program = compile_program(tuple(s for s, _ in factors), tuple(order), cap)
    tables = {i: a for i, (_, a) in enumerate(factors)}
    evidence, entries = [], 0
    supplied = None if moves is None else iter(moves)
    for v, batch in itertools.groupby(program.steps, key=lambda step: step.variable):
        steps = list(batch)
        groups = []
        for step in steps:
            total = np.zeros(step.shape, dtype=np.int64)
            for i, shape in zip(step.inputs, step.shapes, strict=True):
                total += tables.pop(i).reshape(shape)
                entries += total.size
            scope = list(step.remainder)
            scope.insert(step.axis, v)
            groups.append((tuple(scope), total))
        if len(groups) > 1:
            if supplied is None:
                groups, shifts = rebalance(groups, (v,), 1)
                shifts = shifts[0][1] if shifts else [[0, 0, 0] for _ in groups]
            else:
                row = next(supplied, None)
                if row is None or row['variable'] != v:
                    raise ValueError('missing or wrong split record')
                if tuple(map(tuple, row['scopes'])) != tuple(s for s, _ in groups):
                    raise ValueError('split scopes mismatch')
                shifts = row['shifts']
                groups = apply_shift(groups, v, shifts)
            evidence.append(dict(variable=v, scopes=[s for s, _ in groups], shifts=shifts))
        for step, (_, total) in zip(steps, groups, strict=True):
            tables[step.output] = total.min(axis=step.axis)
    if supplied is not None and next(supplied, None) is not None:
        raise ValueError('extra split records')
    return sum(int(tables[i]) for i in program.final), evidence, entries
