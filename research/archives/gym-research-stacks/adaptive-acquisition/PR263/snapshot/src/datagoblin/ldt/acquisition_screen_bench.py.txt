"""Paired public cover-acquisition fixtures for exact batch screening."""
from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from collections import deque
from pathlib import Path

from datagoblin.ldt.acquisition_screen import select_batch

ARMS = ('scan', 'lazy', 'indexed')


def machine_fixture(n, alphabet, rng):
    """Reachable, pairwise distinguishable Moore machine; public diagnostic."""
    while True:
        trans = [tuple(rng.randrange(n) for _ in range(alphabet)) for _ in range(n)]
        out = [rng.randrange(2) for _ in range(n)]
        reps = {0: ()}
        queue = deque([0])
        while queue:
            s = queue.popleft()
            for a, target in enumerate(trans[s]):
                if target not in reps:
                    reps[target] = (*reps[s], a)
                    queue.append(target)
        if len(reps) != n:
            continue
        suffixes = {()}
        for a, b in itertools.combinations(range(n), 2):
            queue = deque([(a, b, ())])
            seen = {(a, b)}
            while queue:
                i, j, w = queue.popleft()
                if out[i] != out[j]:
                    suffixes.add(w)
                    break
                for k in range(alphabet):
                    pair = (trans[i][k], trans[j][k])
                    if pair not in seen:
                        seen.add(pair)
                        queue.append((*pair, (*w, k)))
            else:
                break
        else:
            return trans, out, tuple(reps[i] for i in range(n)), tuple(sorted(suffixes, key=lambda w: (len(w), w)))


def reply(trans, out, word):
    s = 0
    for a in word:
        s = trans[s][a]
    return out[s]


def cover_case(trans, out, reps, suffixes, rng, fraction):
    """Same public signatures, successor sets and min-split gains as next_batch."""
    alphabet = len(trans[0])
    mandatory = {a+b for a in reps for b in suffixes}
    words = {(*a, j, *b) for a in reps for j in range(alphabet) for b in suffixes}
    observed = sorted(words-mandatory)
    kept = mandatory | set(rng.sample(observed, int(fraction*len(observed))))
    ledger = {w: reply(trans, out, w) for w in kept}
    sig = [tuple(ledger[a+b] for b in suffixes) for a in reps]
    scores = {}
    for i, a in enumerate(reps):
        for j in range(alphabet):
            choices = [s for s, signature in enumerate(sig) if all(
                ledger.get((*a, j, *b), signature[k]) == signature[k] for k, b in enumerate(suffixes))]
            assert choices
            if len(choices) == 1:
                continue
            for k, b in enumerate(suffixes):
                w = (*a, j, *b)
                if w not in ledger:
                    yes = sum(sig[s][k] for s in choices)
                    gain = min(yes, len(choices)-yes)
                    if gain:
                        scores.setdefault(w, {})[i, j] = gain
    proof = {'type': 'cover', 'representatives': [list(w) for w in reps],
             'suffixes': [list(w) for w in suffixes]}
    return proof, ledger, scores


def legacy(scores, *, queries, symbols, max_length, limit=16):
    """Reproduce the existing rank-then-afford loop; no mutation of caller data."""
    scores = dict(scores)
    touched, selected = set(), []
    reads = 0
    while len(selected) < limit:
        options = [w for w, effects in scores.items() if w not in selected and effects.keys()-touched]
        if not options:
            break
        reads += sum(len(scores[w]) for w in options)
        w = min(options, key=lambda w: (-sum(g for c, g in scores[w].items() if c not in touched), len(w), w))
        if len(selected) >= queries or len(w) > min(symbols, max_length):
            scores.pop(w)
            continue
        selected.append(w)
        symbols -= len(w)
        touched.update(scores[w])
    return selected, {'effect_reads': reads, 'heap_pops': 0, 'rechecks': 0, 'index_updates': 0}


def run(roots):
    rows = []
    for n in (2, 4, 8):
        for alphabet in (2, 4, 8):
            for root in range(roots):
                rng = random.Random(f'cover15:{n}:{alphabet}:{root}')
                fixture = machine_fixture(n, alphabet, rng)
                for frac in (0., .25, .5):
                    _, _, scores = cover_case(*fixture, rng, frac)
                    budget = {'queries': rng.randint(4, 16), 'symbols': rng.randint(8, 64), 'max_length': 16}
                    expected = None
                    for arm in ('legacy', *ARMS):
                        start = time.process_time_ns()
                        batch, work = (legacy(scores, **budget) if arm == 'legacy' else
                                       select_batch(scores, method=arm, **budget))
                        cpu = time.process_time_ns()-start
                        if expected is None:
                            expected = batch
                        assert batch == expected
                        rows.append({'states': n, 'alphabet': alphabet, 'root': root, 'fraction': frac,
                                     'arm': arm, 'words': len(scores), 'incidences': sum(map(len, scores.values())),
                                     'batch': batch, 'cpu_ns': cpu, **budget, **work})
    return rows


def run_stress(roots):
    """Explicit multi-cell incidence and resource stress, separate from cover fixtures."""
    rows = []
    for size in (32, 128, 512):
        for density in (2, 8, 32):
            for root in range(roots):
                rng = random.Random(f'overlap15:{size}:{density}:{root}')
                scores = {}
                for i in range(size):
                    word = (i % 8, i // 8 % 8, i // 64) + (0,) * rng.randrange(6)
                    scores[word] = {(c // 8, c % 8): rng.randrange(1, 5)
                                    for c in rng.sample(range(64), density)}
                budget = {'queries': rng.randint(4, 16), 'symbols': rng.randint(8, 80), 'max_length': 8}
                expected = None
                for arm in ('legacy', *ARMS):
                    start = time.process_time_ns()
                    batch, work = (legacy(scores, **budget) if arm == 'legacy' else
                                   select_batch(scores, method=arm, **budget))
                    cpu = time.process_time_ns()-start
                    if expected is None:
                        expected = batch
                    assert batch == expected
                    rows.append({'size': size, 'density': density, 'root': root, 'arm': arm,
                                 'batch': batch, 'cpu_ns': cpu, **budget, **work})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = run(args.roots)
    summary = {'trials': len(rows), 'paired_fixtures': len(rows)//4, 'arms': {}}
    for n in ('all', 2, 4, 8):
        summary['arms'][str(n)] = {}
        for arm in ('legacy', *ARMS):
            subset = [r for r in rows if r['arm'] == arm and (n == 'all' or n == r['states'])]
            summary['arms'][str(n)][arm] = {k: sum(r[k] for r in subset) for k in
                                            ('cpu_ns', 'effect_reads', 'heap_pops', 'rechecks', 'index_updates')}
    summary['max_words'] = max(r['words'] for r in rows)
    summary['max_incidences'] = max(r['incidences'] for r in rows)
    summary['nonempty_fixtures'] = sum(bool(r['batch']) for r in rows if r['arm'] == 'legacy')
    stress = run_stress(args.roots)
    summary['stress'] = {'trials': len(stress), 'paired_fixtures': len(stress)//4, 'arms': {}}
    for arm in ('legacy', *ARMS):
        subset = [r for r in stress if r['arm'] == arm]
        summary['stress']['arms'][arm] = {k: sum(r[k] for r in subset) for k in
                                          ('cpu_ns', 'effect_reads', 'heap_pops', 'rechecks', 'index_updates')}
    (args.out/'stress_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in stress), encoding='utf-8')
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    (args.out/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
