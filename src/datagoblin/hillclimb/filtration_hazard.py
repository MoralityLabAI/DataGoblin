"""FILT-LDT-12: unknown switching rates via a bank of projected filters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_dynamic as d

HAZARDS = (0., .015, .06, .18, .40)
ARMS = ('static', 'fixed04', 'fixed18', 'bank', 'discounted_bank', 'known_rate')


class Bank:
    """Approximate marginal likelihood averaging; discounting is an optional heuristic."""

    def __init__(self, groups, discount=1.):
        self.models = [d.Projected(groups, (h, h)) for h in HAZARDS]
        self.mass = np.full(len(self.models), 1/len(self.models))
        self.discount = discount

    def update(self, group, kind, outcome):
        prior = self.mass**self.discount
        prior /= prior.sum()
        norms = np.array([m.update(group, kind, outcome) for m in self.models])
        self.mass = prior*norms
        total = float(self.mass.sum())
        self.mass /= total
        return total

    def predict(self):
        predictions = [m.predict() for m in self.models]
        return self.mass @ np.stack([p for p, _ in predictions]), float(self.mass @ [r for _, r in predictions])


def model(arm, groups, hazard, seed):
    if arm == 'bank':
        return Bank(groups)
    if arm == 'discounted_bank':
        return Bank(groups, discount=.985)
    if arm == 'fixed04':
        return d.Projected(groups, (.04, .04))
    if arm == 'fixed18':
        return d.Projected(groups, (.18, .18))
    if arm == 'known_rate':
        return d.Projected(groups, hazard)
    return d.model(arm, groups, hazard, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [d.trial(g, r, i+42000, a, model_factory=model) for g in (8, 32, 64)
            for r in d.REGIMES for i in range(args.roots) for a in ARMS]
    summary = {'trials': len(rows), 'hazards': HAZARDS, 'arms': {}, 'regimes': {}}
    for a in ARMS:
        sub = [x for x in rows if x['arm'] == a]
        summary['arms'][a] = {k: sum(x[k] for x in sub) for k in ('admitted', 'certificates', 'cpu_seconds')}
        summary['arms'][a].update({k: float(np.mean([x[k] for x in sub]))
                                  for k in ('z_brier', 'reliability_brier', 'probe_logloss')})
    for r in d.REGIMES:
        summary['regimes'][r] = {a: sum(x['admitted'] for x in rows if x['arm'] == a and x['regime'] == r)
                                 for a in ARMS}
    (args.out/'hazard_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'hazard_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
