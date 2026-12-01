"""FILT-LDT-06: policy-relative belief compression and finite-state audit."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from datagoblin.hillclimb import filtration_branch as b
from datagoblin.hillclimb import filtration_followup as f

ARMS = ('robust2', 'q2', 'q4', 'q8', 'q16', 'q32')


def compress(state, bins):
    if bins < 1:
        raise ValueError('positive bin count required')
    return replace(state, belief=tuple(round(p*bins)/bins for p in state.belief))


def policy(state, regime, arm, weights=None, records=None):
    compact = state if arm == 'robust2' else compress(state, int(arm[1:]))
    action = f.decide(compact, regime, 'robust2')
    if records is not None:
        records.append(action == f.decide(state, regime, 'robust2'))
    return action


def exact_audit():
    # Same action/observation model on both priors. Bound is for exact values only.
    errors = []
    for regime in b.REGIMES[:-1]:
        for p in (.13, .33, .52, .81):
            state = b.State((p, .43, .5), ((1, 0, 1), (1, 0, 1), (0, 0, 0)), ((),)*3, 6)
            value = f.exact(state, regime)
            for bins in (2, 4, 8, 16, 32):
                nxt = compress(state, bins)
                bound = (state.budget//b.COST)*sum(abs(x-y) for x, y in zip(state.belief, nxt.belief, strict=True))
                error = abs(value-f.exact(nxt, regime))
                assert error <= bound+1e-10
                errors.append({'regime': regime, 'bins': bins, 'error': error, 'bound': bound})
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=64, choices=range(1, 257))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, agree = [], {a: [] for a in ARMS}
    for regime in b.REGIMES:
        for root in range(10000, 10000+args.roots):
            for arm in ARMS:
                rows.append(b.episode(regime, root, 'test', arm, budget=24+root%3,
                                      records=agree[arm], policy=policy))
    summary = {'trials': len(rows), 'exact_audit': exact_audit(), 'arms': {}}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        summary['arms'][arm] = {'admitted': sum(r['admitted'] for r in sub),
                                'probes': sum(r['probes'] for r in sub),
                                'local_agreement': sum(agree[arm])/len(agree[arm]),
                                'vs_full': f.paired(rows, arm, 'robust2')}
    (args.out/'compact_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    (args.out/'compact_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    print(json.dumps(summary['arms'], indent=2))


if __name__ == '__main__':
    main()
