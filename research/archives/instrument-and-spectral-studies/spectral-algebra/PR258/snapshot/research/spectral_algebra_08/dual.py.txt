"""Integer min-marginal cost shifting; independently check each zero-sum move."""

import numpy as np


def unary_bound(factors):
    return sum(int(a.min()) for _, a in factors)


def touching(factors, v):
    return [i for i, (s, _) in enumerate(factors) if v in s]


def marginal(s, a, v):
    axes = tuple(i for i, u in enumerate(s) if u != v)
    return a.min(axis=axes)


def apply_shift(factors, v, shifts):
    """Check exact zero-sum shifts before applying; values use signed int64."""
    ids = touching(factors, v)
    if len(ids) != len(shifts) or any(len(x) != 3 for x in shifts):
        raise ValueError('invalid shift shape')
    if any(type(x) is not int for row in shifts for x in row):
        raise ValueError('noninteger shift')
    if any(sum(row[j] for row in shifts) != 0 for j in range(3)):
        raise ValueError('nonzero total shift')
    out = list(factors)
    for i, row in zip(ids, shifts, strict=True):
        s, a = factors[i]
        # The declared tiny integer costs fit easily; guard against overflow for tampered receipts.
        if max(map(abs, row)) > 10**9 or int(a.min()) < -10**9 or int(a.max()) > 10**9:
            raise ValueError('shift or factor exceeds integer safety limit')
        shape = tuple(3 if u == v else 1 for u in s)
        out[i] = (s, a.astype(np.int64) + np.asarray(row, dtype=np.int64).reshape(shape))
    return out


def rebalance(factors, order, sweeps=1):
    if not 0 <= sweeps <= 4:
        raise ValueError('invalid sweep count')
    out = list(factors)
    moves = []
    for _ in range(sweeps):
        for v in order:
            ids = touching(out, v)
            if len(ids) < 2:
                continue
            ms = [marginal(*out[i], v) for i in ids]
            totals = [sum(int(m[x]) for m in ms) for x in range(3)]
            qr = [divmod(x, len(ids)) for x in totals]
            shifts = [[q + int(j < r) - int(m[x]) for x, (q, r) in enumerate(qr)]
                      for j, m in enumerate(ms)]
            if not any(any(row) for row in shifts):
                continue
            out = apply_shift(out, v, shifts)
            moves.append((v, shifts))
    return out, moves


def replay(factors, moves):
    out = list(factors)
    for v, shifts in moves:
        out = apply_shift(out, v, shifts)
    return out
