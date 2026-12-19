"""Paired, equal-branch-budget symbolic order cache ablation."""
import json

from research.spectral_algebra_05.structural import problem
from research.spectral_algebra_06.acquire import audit, solve


def run():
    rows = []
    for i, size in enumerate((7, 8, 9, 10, 7, 8, 9, 10)):
        p = problem('grid', size, 97500 + i)
        pair = {}
        for cache in (False, True) if i % 2 == 0 else (True, False):
            r = solve(p, 'strong', cpu_budget=10, max_nodes=4, cache_orders=cache)
            assert audit(p, r)
            pair[cache] = r
            rows.append(dict(root=i, family='grid', size=size, cached=cache, **r))
        for key in ('lower', 'upper', 'path', 'proof', 'expanded', 'entries'):
            assert pair[False][key] == pair[True][key], (i, key)
    return rows


if __name__ == '__main__':
    with open('cache-receipt.json', 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
