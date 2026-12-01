"""Public equal-branch-work comparison and single-shift counterfactuals."""
import argparse
import json
import resource
import time

from research.spectral_algebra_03.learn import table
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import problem
from research.spectral_algebra_07.compiled import StructuralCache
from research.spectral_algebra_08.dual import rebalance
from research.spectral_algebra_08.ledger import audit
from research.spectral_algebra_08.run import solve
from research.spectral_algebra_09.selective import counterfactual, selective


def run():
    for weight in (1, 4, 16):
        table(weight)
    cases = [('grid', 7), ('grid', 8), ('grid', 9), ('grid', 10), ('dense', 10), ('dense', 13), ('sparse', 15)]
    rows, actions = [], []
    policies = {'direct': None, 'full': rebalance,
                'prefix8': lambda f, o: selective(f, o, 8, 'prefix'),
                'gain8': lambda f, o: selective(f, o, 8, 'gain')}
    for i, (family, size) in enumerate(cases * 2):
        root = 100000 + i
        p = problem(family, size, root)
        for policy in (list(policies) if i % 2 == 0 else list(policies)[::-1]):
            r = solve(p, dual=policy != 'direct', max_nodes=4, shift_policy=policies[policy])
            start = time.process_time()
            assert audit(p, r)
            rows.append(dict(root=root, family=family, size=size, policy=policy,
                             cold_audit_cpu=time.process_time()-start, **r))
        factors = Relaxation(p).factors
        cache = StructuralCache()
        _, _, order = cache.order(factors, tuple(range(p.n)))
        for r in counterfactual(factors, order, 7, cache):
            actions.append(dict(root=root, family=family, size=size, **r))
    return dict(rows=rows, actions=actions, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
