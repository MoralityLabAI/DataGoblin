"""Exact finite-state speculative sampling contract; standard library only."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from typing import Callable

Prefix = tuple[int, ...]
Distribution = tuple[Q, ...]
Kernel = Callable[[Prefix], Distribution]


def validate(p: Distribution) -> None:
    if not p or sum(p) != 1 or any(x < 0 for x in p):
        raise ValueError('expected normalized nonnegative probabilities')


def transition(p: Distribution, q: Distribution) -> tuple[Distribution, Distribution]:
    """Joint masses for accepting a proposed token and rejecting/correcting it."""
    validate(p)
    validate(q)
    if len(p) != len(q):
        raise ValueError('vocabulary mismatch')
    return tuple(min(a, b) for a, b in zip(p, q)), tuple(max(a-b, Q(0)) for a, b in zip(p, q))


def cycle(p: Kernel, q: Kernel, prefix: Prefix, width: int) -> dict[Prefix, Q]:
    """Enumerate emitted blocks, including correction or bonus, integrating proposals out.

    q is the true conditional draft kernel; independent parallel slots can use
    q(prefix) that ignores previously proposed tokens. Width must be positive.
    """
    if width < 1:
        raise ValueError('width must be positive')
    out: dict[Prefix, Q] = defaultdict(Q)
    live = {(): Q(1)}
    for _ in range(width):
        nxt: dict[Prefix, Q] = defaultdict(Q)
        for suffix, mass in live.items():
            accept, residual = transition(p(prefix+suffix), q(prefix+suffix))
            for token, a in enumerate(accept):
                if a:
                    nxt[suffix+(token,)] += mass*a
            for token, r in enumerate(residual):
                if r:
                    out[suffix+(token,)] += mass*r
        live = nxt
    for suffix, mass in live.items():
        dist = p(prefix+suffix)
        validate(dist)
        for token, prob in enumerate(dist):
            if prob:
                out[suffix+(token,)] += mass*prob
    assert sum(out.values()) == 1
    return dict(out)


def complete(p: Kernel, q: Kernel, prefix: Prefix, width: int, length: int) -> dict[Prefix, Q]:
    """Repeat cycles, clipping the final block at the requested output length."""
    @lru_cache(None)
    def rec(h: Prefix, remaining: int) -> dict[Prefix, Q]:
        if remaining == 0:
            return {(): Q(1)}
        out: dict[Prefix, Q] = defaultdict(Q)
        for block, mass in cycle(p, q, h, min(width, remaining)).items():
            block = block[:remaining]
            for tail, prob in rec(h+block, remaining-len(block)).items():
                out[block+tail] += mass*prob
        return dict(out)
    return rec(prefix, length)


def autoregressive(p: Kernel, prefix: Prefix, length: int, vocab: int) -> dict[Prefix, Q]:
    out = {}
    for seq in product(range(vocab), repeat=length):
        mass = Q(1)
        for i, token in enumerate(seq):
            mass *= p(prefix+seq[:i])[token]
        if mass:
            out[seq] = mass
    return out


def exhaustive() -> dict[str, int]:
    """All binary first-order kernels with probabilities 0, 1/2, 1."""
    kernels = list(product((Q(0), Q(1, 2), Q(1)), repeat=3))
    def make(k: tuple[Q, ...]) -> Kernel:
        def at(h: Prefix) -> Distribution:
            a = k[h[-1]+1] if h else k[0]
            return a, 1-a
        return at
    cases = 0
    for a, b in product(kernels, repeat=2):
        p, q = make(a), make(b)
        ref = autoregressive(p, (), 4, 2)
        for width in (1, 2, 3):
            assert complete(p, q, (), width, 4) == ref, (a,b,width)
            cases += 1
    return {'kernel_pairs': len(kernels)**2, 'block_widths': 3, 'complete_sequence_checks': cases}


if __name__ == '__main__':
    print(exhaustive())
