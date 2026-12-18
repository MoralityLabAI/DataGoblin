"""Compare two pairs of checkpoints on disjoint root panels with lane-stratified resampling."""
import argparse
import json
from pathlib import Path

import numpy as np


def contrast(left, right):
    def index(run):
        rows = {(r['lane'], r['root_sha256']): r for r in run['rows']}
        if not rows or len(rows) != len(run['rows']):
            raise ValueError('non-unique NLL roots')
        return rows

    a, b = index(left), index(right)
    if a.keys() != b.keys() or left['weights_sha256'] == right['weights_sha256']:
        raise ValueError('incompatible panel or checkpoint pair')
    rng = np.random.default_rng(82137)
    sums = np.zeros(10000)
    denoms = np.zeros(10000)
    by_lane = {}
    for lane in sorted({k[0] for k in a}):
        keys = sorted(k for k in a if k[0] == lane)
        if any((a[k]['labels'], a[k]['positions']) != (b[k]['labels'], b[k]['positions']) for k in keys):
            raise ValueError('incompatible NLL denominator')
        labels = np.array([a[k]['labels'] for k in keys])
        delta = np.array([b[k]['nll_sum']-a[k]['nll_sum'] for k in keys])
        ix = rng.integers(len(keys), size=(len(sums), len(keys)))
        sums += delta[ix].sum(1)
        denoms += labels[ix].sum(1)
        by_lane[lane] = float(delta.sum()/labels.sum())
    return set(a), dict(earlier=left['nll'], later=right['nll'], roots=len(a),
                        labels=sum(r['labels'] for r in a.values()),
                        delta=right['nll']-left['nll'], interval=np.quantile(sums/denoms, [.025,.975]).tolist(),
                        lane_deltas=by_lane)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial', nargs=2, type=Path, required=True)
    p.add_argument('--fresh', nargs=2, type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    panels = [[json.loads(path.read_text()) for path in paths] for paths in (args.initial, args.fresh)]
    if [r['weights_sha256'] for r in panels[0]] != [r['weights_sha256'] for r in panels[1]]:
        raise ValueError('changed checkpoints')
    (keys, initial), (fresh_keys, fresh) = (contrast(*pair) for pair in panels)
    if keys & fresh_keys:
        raise ValueError('follow-up root overlap')
    with args.out.open('x') as output:
        json.dump(dict(initial=initial, followup=fresh), output, indent=2, allow_nan=False)
