"""Equal-work numeric and structural compilation ablations."""
import argparse
import json
import time

from research.spectral_algebra_03.learn import table
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, mini_bucket, order_for, problem
from research.spectral_algebra_07.bounded import solve
from research.spectral_algebra_07.compiled import StructuralCache


def run():
    for weight in (1, 4, 16):
        table(weight)
    rows, micro = [], []
    for i, size in enumerate((7, 8, 9, 10, 7, 8, 9, 10)):
        p = problem('grid', size, 98100 + i)
        pair = {}
        for policy in ('direct', 'direct_uncached') if i % 2 == 0 else ('direct_uncached', 'direct'):
            r = solve(p, policy, max_nodes=4)
            pair[policy] = r
            rows.append(dict(root=i, size=size, policy=policy, **r))
        for k in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
            assert pair['direct'][k] == pair['direct_uncached'][k], (i, k)
        factors = Relaxation(p).factors
        remaining = tuple(range(2, p.n))
        residuals = [conditioned(factors, {0: a, 1: b}) for a in range(3) for b in range(3)]
        _, _, order = order_for(residuals[0], remaining)
        expected = None
        for mode in ('reference', 'compiled') if i % 2 == 0 else ('compiled', 'reference'):
            cache = StructuralCache()
            start = time.process_time()
            results = [mini_bucket(f, order, 7) if mode == 'reference' else cache.get(f, order, 7)
                       for f in residuals]
            elapsed = time.process_time() - start
            if expected is None:
                expected = results
            else:
                assert expected == results
            micro.append(dict(root=i, mode=mode, cases=len(results), cpu=elapsed, hits=cache.program_hits,
                              entries=sum(r[3] for r in results)))
    return dict(full=rows, numeric=micro)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
