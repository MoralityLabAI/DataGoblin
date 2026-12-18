"""Equal-work qualification for incremental replay and shifted mini-bucket bounds."""

import argparse
import copy
import heapq
import json
import resource
import tempfile
import time
from pathlib import Path

from research.spectral_algebra_03.gauge import REPS
from research.spectral_algebra_03.learn import table
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, incumbent, problem, score
from research.spectral_algebra_07.bounded import atomic_write
from research.spectral_algebra_07.compiled import StructuralCache
from research.spectral_algebra_08.dual import rebalance, unary_bound
from research.spectral_algebra_08.ledger import Ledger, audit


def solve(p, mode='incremental', dual=False, max_nodes=4, publish=None, shift_policy=None):
    if mode not in ('full', 'incremental') or max_nodes < 0:
        raise ValueError('invalid mode or cap')
    start = time.process_time()
    factors = Relaxation(p).factors
    upper, path = incumbent(factors, p.n)
    if not p.verify(upper, tuple(REPS[x] for x in path)):
        raise ValueError('invalid initial incumbent')
    cache = StructuralCache()
    proof, heap = {}, []
    expanded = entries = checks = shifted = improved = 0
    audit_cpu = publication_cpu = 0.0
    ledger = None

    def acquire(key, inherited):
        nonlocal upper, path, entries, shifted, improved
        residual = conditioned(factors, dict(key))
        variables = tuple(v for v in range(p.n) if v not in dict(key))
        _, _, order = cache.order(residual, variables)
        best = cache.get(residual, order, 7)
        entries += best[3]
        evidence = [dict(cap=7, order=order, lower=best[0], moves=[])]
        if dual and best[2] and best[0] < upper:
            transformed, moves = (rebalance(residual, order, 1) if shift_policy is None
                                  else shift_policy(residual, order))
            other = cache.get(transformed, order, 7)
            entries += other[3]
            shifted += 1
            improved += int(other[0] > best[0])
            evidence.append(dict(cap=7, order=order, lower=other[0], moves=moves))
            if other[0] > best[0] or other[1] is not None:
                best = other
        lower = max(inherited, *(e['lower'] for e in evidence))
        row = dict(fixed=key, evidence=evidence, lower=lower, branch=None)
        proof[key] = row
        if best[1] is not None:
            full = {**dict(key), **best[1]}
            candidate = tuple(full[v] for v in range(p.n))
            if score(factors, candidate) != lower:
                raise ValueError('invalid exact result')
            if (lower, candidate) < (upper, path):
                if not p.verify(lower, tuple(REPS[x] for x in candidate)):
                    raise ValueError('invalid improved incumbent')
                upper, path = lower, candidate
        elif lower < upper:
            heapq.heappush(heap, (lower, key, best[2][0]))
        return row

    def checkpoint(parent=None, v=None, children=None):
        nonlocal ledger, checks, audit_cpu, publication_cpu
        t = time.process_time()
        native = tuple(REPS[x] for x in path)
        expected_lower = min(upper, heap[0][0]) if heap else upper
        if mode == 'incremental':
            if ledger is None:
                ledger = Ledger(p, proof[()], upper, native)
            else:
                ledger.commit(parent, v, children, upper, native)
            result = ledger.snapshot()
            checks = ledger.checks
            if (result['lower'], result['upper']) != (expected_lower, upper):
                raise ValueError('coverage mismatch')
        else:
            result = dict(lower=expected_lower, upper=upper, gap=upper-expected_lower, path=native,
                          proof=copy.deepcopy(list(proof.values())))
            if not audit(p, result):
                raise ValueError('full audit failed')
            checks += len(proof)
        audit_cpu += time.process_time() - t
        if publish is not None:
            t = time.process_time()
            publish(result)
            publication_cpu += time.process_time() - t
        return result

    acquire((), 0)
    result = checkpoint()
    while heap and heap[0][0] < upper and expanded < max_nodes:
        lower, parent, v = heapq.heappop(heap)
        proof[parent]['branch'] = v
        children = [acquire(tuple(sorted((*parent, (v, x)))), lower) for x in range(3)]
        expanded += 1
        result = checkpoint(parent, v, children)
    return dict(**result, expanded=expanded, entries=entries, node_checks=checks, shifted=shifted,
                improved=improved, cpu=time.process_time()-start, audit_cpu=audit_cpu,
                publication_cpu=publication_cpu)


def run():
    for weight in (1, 4, 16):
        table(weight)
    roots = [('grid', 7), ('grid', 8), ('grid', 9), ('grid', 10), ('dense', 10), ('dense', 13), ('sparse', 15)]
    pairs, bounds, searches = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        destination = Path(tmp) / 'checkpoint.json'
        for i, (family, size) in enumerate(roots * 2):
            root = 99000+i
            p = problem(family, size, root)
            pair = {}
            for mode in ('full', 'incremental') if i % 2 == 0 else ('incremental', 'full'):
                r = solve(p, mode, max_nodes=5, publish=lambda obj: atomic_write(destination, obj))
                assert audit(p, json.loads(destination.read_text())) and audit(p, r)
                pairs.append(dict(root=root, family=family, size=size, mode=mode, **r))
                pair[mode] = r
            for k in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
                assert pair['full'][k] == pair['incremental'][k]
            # Compare unshifted and shifted local relaxations at the root.
            factors = Relaxation(p).factors
            cache = StructuralCache()
            _, _, order = cache.order(factors, tuple(range(p.n)))
            base = cache.get(factors, order, 7)[0]
            t = time.process_time()
            shifted, moves = rebalance(factors, order, 2)
            moved = cache.get(shifted, order, 7)[0]
            assert unary_bound(shifted) >= unary_bound(factors)
            bounds.append(dict(root=root, family=family, size=size, base=base, shifted=moved,
                               unary_before=unary_bound(factors), unary_after=unary_bound(shifted),
                               moves=len(moves), extra_cpu=time.process_time()-t))
            for dual in (False, True) if i % 2 == 0 else (True, False):
                r = solve(p, dual=dual, max_nodes=5)
                assert audit(p, r)
                searches.append(dict(root=root, family=family, size=size, dual=dual, **r))
    return dict(pairs=pairs, bounds=bounds, searches=searches,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    atomic_write(args.out, run())
