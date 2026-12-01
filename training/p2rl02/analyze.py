"""Analyze frozen P2RL-02 receipts; bootstrap paired seeds and operand groups."""
import argparse
import json
from pathlib import Path

import numpy as np

from gym import pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    rows = receipt['rows']
    x = pools()['confirm'][0][:, :5].tolist()
    keys = [min(tuple(r), tuple(1-b for b in r)) for r in x]
    groups = sorted(set(keys))
    masks = [np.array([k == g for k in keys]) for g in groups]
    seeds = sorted({r['seed'] for r in rows})
    rng = np.random.default_rng(260716097)
    i = rng.integers(0, len(seeds), (10000, len(seeds)))
    j = rng.integers(0, len(groups), (10000, len(groups)))

    def get(pre, arm, step, split='confirm', depth=2):
        return sorted([r for r in rows if (r['pre'], r['arm'], r['step'], r['split'], r['depth'])
                       == (pre, arm, step, split, depth)], key=lambda r: r['seed'])

    def compare(a, b):
        delta = 100*(np.array([r['ok'] for r in a])-np.array([r['ok'] for r in b]))
        s = delta.mean(1)
        g = np.stack([delta[:, m].mean(1) for m in masks], 1)
        crossed = g[i[:, :, None], j[:, None, :]].mean((1, 2))
        return dict(pp=float(s.mean()), seed_ci95=np.quantile(s[i].mean(1), [.025, .975]).tolist(),
                    crossed_ci95=np.quantile(crossed, [.025, .975]).tolist(), wins=int((s > 0).sum()))

    summary = {}
    for pre in (0, 8, 32):
        rl = get(pre, 'rl', 32)
        drift = get(pre, 'drift', 32)
        results = dict(drift_vs_rl=compare(drift, rl),
                       drift_vs_shuffle=compare(drift, get(pre, 'shuffle', 32)),
                       rl_vs_start=compare(rl, get(pre, 'rl', 0)))
        for arm in ('rl', 'drift', 'shuffle', 'entropy', 'adaptive', 'sft'):
            a = get(pre, arm, 32)
            dev = [np.mean([r['pass1'] for r in get(pre, arm, step, 'dev')]) for step in (8, 16, 32)]
            d0 = np.mean([r['pass1'] for r in get(pre, arm, 0, depth=3)])-np.mean([
                r['pass1'] for r in get(pre, arm, 0, depth=1)])
            d1 = np.mean([r['pass1'] for r in get(pre, arm, 32, depth=3)])-np.mean([
                r['pass1'] for r in get(pre, arm, 32, depth=1)])
            results[arm] = dict(pass1_pct=100*np.mean([r['pass1'] for r in a]),
                                pass16_pct=100*np.mean([r['pass16'] for r in a]),
                                recovered=sum(r['recovered'] for r in a), regressed=sum(r['regressed'] for r in a),
                                dev_slope_pp_per_doubling=100*np.polyfit([3, 4, 5], dev, 1)[0],
                                depth_premium_change_pp=100*(d1-d0))
        summary[str(pre*64)] = results
    args.out.write_text(json.dumps(dict(seeds=seeds, confirmation_operand_groups=len(groups),
                                        bootstrap_replicates=10000, summary=summary), indent=2)+'\n')


if __name__ == '__main__':
    main()
