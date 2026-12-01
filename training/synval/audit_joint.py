"""Audit SYNVAL-04 public joint-family reports and paired budgets."""
import argparse
import json
from itertools import product

from joint import ARMS, NAMES


def audit(rows, warmup, repair, per_family):
    seen = set()
    n = 16 * per_family * repair
    p = 16 * per_family * warmup
    for d in rows:
        key = d['kind'], d['seed']
        assert key not in seen
        seen.add(key)
        assert d['pilot_cost'] == {'examples': p, 'input_tokens': 6 * p, 'labels': p}
        assert set(d['selected']) == {'gap', 'low_l8', 'random'}
        assert all(len(v) == 8 and len(set(v)) == 8 and all(0 <= i < 16 for i in v)
                   for v in d['selected'].values())
        for v in (d['p4'], d['p8'], *d['base']):
            assert len(v) == len(NAMES) and all(0 <= a <= 1 for a in v)
        assert d['selected']['gap'] == sorted(range(16), key=lambda i: (d['p8'][i] - d['p4'][i], i))[:8]
        assert d['selected']['low_l8'] == sorted(range(16), key=lambda i: (d['p8'][i], i))[:8]
        assert len(d['rows']) == len(ARMS) and {r['arm'] for r in d['rows']} == set(ARMS)
        for r in d['rows']:
            assert r['examples'] == n and r['input_tokens'] == 6 * n
            assert r['labels'] == {'endpoint': n, 'full': 4 * n}.get(r['arm'], 5 * n // 2)
            assert all(len(r[k]) == len(NAMES) and all(0 <= v <= 1 for v in r[k]) for k in ('l4', 'l8'))
    assert seen == set(product({d['kind'] for d in rows}, {d['seed'] for d in rows}))
    return sum(len(d['rows']) for d in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', nargs='+')
    p.add_argument('--warmup', type=int, default=480)
    p.add_argument('--repair', type=int, default=320)
    p.add_argument('--per-family', type=int, default=8)
    a = p.parse_args()
    rows = []
    for path in a.reports:
        with open(path, encoding='utf-8') as f:
            rows.append(json.load(f))
    print(f'PASS: {audit(rows, a.warmup, a.repair, a.per_family)} continuation rows')


if __name__ == '__main__':
    main()
