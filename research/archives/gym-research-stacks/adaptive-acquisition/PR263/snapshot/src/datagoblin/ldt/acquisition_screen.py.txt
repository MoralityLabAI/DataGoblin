"""Exact weighted coverage batch selection with monotone screening bounds."""
from __future__ import annotations

from heapq import heapify, heappop, heappush

Word = tuple[int, ...]
Cell = tuple[int, int]


def select_batch(scores, *, queries, symbols, max_length, limit=16, method='lazy'):
    """Return the reference greedy batch and work counters, never mutating scores.

    Each word maps cells to strictly positive integer gains. Once a cell is
    touched, all its gains vanish for the rest of the batch. Budget feasibility
    is monotone, so unaffordable words may be dropped immediately. Shortlex
    ties match the LDT acquisition rule. This is greedy parity, not optimal
    batch coverage or proof verification.
    """
    if method not in ('scan', 'lazy', 'indexed'):
        raise ValueError('unknown batch selector')
    if min(queries, symbols, max_length, limit) < 0:
        raise ValueError('negative budget')
    selected = []
    touched = set()
    work = {'effect_reads': 0, 'heap_pops': 0, 'rechecks': 0, 'index_updates': 0}
    candidates = {w: effects for w, effects in scores.items() if len(w) <= min(symbols, max_length) and effects}
    # The public service constructs strictly positive gains; reject malformed inputs.
    if any(type(gain) is not int or gain <= 0 for effects in candidates.values() for gain in effects.values()):
        raise ValueError('nonpositive or noninteger gain')
    cap = min(queries, limit)
    if method == 'scan':
        while len(selected) < cap:
            best = None
            for w, effects in candidates.items():
                if len(w) > symbols:
                    continue
                work['effect_reads'] += len(effects)
                gain = sum(g for c, g in effects.items() if c not in touched)
                if gain > 0:
                    key = (-gain, len(w), w)
                    if best is None or key < best:
                        best = key
            if best is None:
                break
            w = best[2]
            touched.update(candidates.pop(w))
            selected.append(w)
            symbols -= len(w)
        return selected, work

    live = {}
    incidence = {}
    for w, effects in candidates.items():
        work['effect_reads'] += len(effects)
        live[w] = sum(effects.values())
        if method == 'indexed':
            for cell, gain in effects.items():
                incidence.setdefault(cell, []).append((w, gain))
    heap = [(-gain, len(w), w) for w, gain in live.items()]
    heapify(heap)
    while heap and len(selected) < cap:
        neg, length, w = heappop(heap)
        work['heap_pops'] += 1
        if w not in live or -neg != live[w]:
            continue
        if length > symbols:
            del live[w]
            continue
        if method == 'lazy' and touched:
            work['effect_reads'] += len(candidates[w])
            work['rechecks'] += 1
            gain = sum(g for c, g in candidates[w].items() if c not in touched)
            live[w] = gain
            if gain != -neg:
                if gain:
                    heappush(heap, (-gain, length, w))
                else:
                    del live[w]
                continue
        if live[w] <= 0:
            break
        selected.append(w)
        symbols -= length
        del live[w]
        if method == 'indexed':
            for cell in candidates[w].keys() - touched:
                for other, gain in incidence[cell]:
                    if other in live:
                        live[other] -= gain
                        work['index_updates'] += 1
                        if live[other]:
                            heappush(heap, (-live[other], len(other), other))
                        else:
                            del live[other]
        touched.update(candidates[w])
    return selected, work
