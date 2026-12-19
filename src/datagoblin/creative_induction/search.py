"""Cost-bounded bottom-up enumeration and observation-scored beam search."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from time import monotonic

from .language import Expr, run


@dataclass
class Work:
    expansions: int = 0
    evaluations: int = 0
    retained: int = 0
    stop: str = "size_limit"


def _partitions(total, slots):
    if slots == 0:
        if total == 0:
            yield ()
        return
    for head in range(1, total - slots + 2):
        for tail in _partitions(total - head, slots - 1):
            yield (head, *tail)


def synthesize(signature, observations, library, *, method="flat", size_limit=8,
               expansion_limit=3000, beam_width=12, seconds=2.0, probes=None):
    if method not in {"flat", "beam", "semantic"}:
        raise ValueError(f"unknown synthesis method {method}")
    rows, expected = zip(*observations, strict=True)
    search_rows = tuple(dict.fromkeys((*rows, *(probes or ()))))
    deadline = monotonic() + seconds
    work = Work()
    seen = defaultdict(set)
    levels = defaultdict(list)
    for size in range(1, size_limit + 1):
        candidates = defaultdict(list)
        expressions = (
            (Expr(index), typ) for index, typ in enumerate(signature.inputs)
        ) if size == 1 else ()
        for expr, typ in _expressions(expressions, size, levels, library):
            if work.expansions >= expansion_limit or monotonic() >= deadline:
                work.stop = "expansion_limit" if work.expansions >= expansion_limit else "wall_limit"
                return None, work
            work.expansions += 1
            if typ != signature.output and method != "semantic":
                candidates[typ].append((0, expr))
                continue
            work.evaluations += len(search_rows)
            try:
                outputs = tuple(run(expr, row, library) for row in search_rows)
            except ValueError:
                continue
            score = sum(a == b for a, b in zip(outputs[:len(rows)], expected, strict=True))
            if typ == signature.output and score == len(rows):
                work.stop = "matched_observations"
                return expr, work
            if method == "semantic":
                if outputs in seen[typ]:
                    continue
                seen[typ].add(outputs)
            candidates[typ].append((score, expr))
        for typ, ranked in candidates.items():
            if method == "beam":
                ranked = sorted(ranked, key=lambda row: -row[0])[:beam_width]
            levels[size, typ] = [expr for _, expr in ranked]
            work.retained += len(ranked)
    return None, work


def _expressions(leaves, size, levels, library):
    yield from leaves
    for name, op in library.items():
        for sizes in _partitions(size - 1, len(op.signature.inputs)):
            buckets = [levels.get((n, t), ()) for n, t in zip(sizes, op.signature.inputs, strict=True)]
            for args in product(*buckets):
                yield Expr(name, args), op.signature.output


def repair(signature, initial, observations, library, challenge, *, rounds=4, expansion_limit=3000, seconds=2):
    """Search again after a verifier supplies a concrete failed input-output pair."""
    samples = dict(observations)
    candidate = initial
    receipts, counterexamples = [], []
    work = Work()
    deadline = monotonic() + seconds
    for _ in range(rounds + 1):
        if candidate is None:
            left = deadline - monotonic()
            if left <= 0 or work.expansions >= expansion_limit:
                break
            candidate, cost = synthesize(signature, tuple(samples.items()), library, method="semantic",
                                         expansion_limit=expansion_limit - work.expansions, seconds=left)
            work.expansions += cost.expansions
            work.evaluations += cost.evaluations
            work.retained += cost.retained
            work.stop = cost.stop
        if candidate is None:
            break
        receipt = challenge(candidate)
        receipts.append(receipt)
        witness = receipt["counterexample"]
        if witness is None:
            return candidate, receipts, counterexamples, work
        counterexamples.append(witness)
        samples[tuple(witness["input"])] = witness["expected"]
        candidate = None
    return None, receipts, counterexamples, work
