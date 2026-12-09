"""Summarize private DG-META-02 receipts without exporting root-level records."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from datagoblin.training_gym import meta_neural as m


def interval(values: list[float], seed: int = 2718) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [draws[124], draws[4874]]


def summarize(path: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(path.glob('root-*.json'))]
    complete = [r for r in rows if set(r['arms']) == set(m.ARMS)]
    train = [r for r in complete if r['split'] == 'train']
    dev = [r for r in complete if r['split'] == 'dev']
    fits = [a for row in rows for a in row['arms'].values()]
    counts = Counter(f"{r['split']}/{r['family']}" for r in complete)
    report = {
        'promotion_authorized': False,
        'complete_roots': dict(sorted(counts.items())),
        'incomplete_roots': len(rows) - len(complete),
        'completed_fits': len(fits),
        'fits_with_nonfinite_metrics': sum(
            any(not math.isfinite(v) for v in [*a['diag'].values(), a['score'], a['short'], a['long']])
            for a in fits
        ),
        'fit_seconds_total': sum(a['seconds'] for a in fits),
        'peak_cuda_reserved_bytes': max((a['peak_cuda_reserved'] or 0 for a in fits), default=0),
        'train_tokens': sum(a['train_tokens'] for a in fits),
        'block_token_visits': sum(a['block_token_visits'] for a in fits),
        'parameters_by_arm': {arm: sorted({r['arms'][arm]['parameters'] for r in rows if arm in r['arms']})
                              for arm in m.ARMS},
        'panels': {},
    }
    if not train:
        return report
    for panel in ('in_family', 'heldout_family'):
        group = [r for r in dev if (r['family'] in m.HOLDOUT) == (panel == 'heldout_family')]
        if not group:
            continue
        records = {}
        ceiling = [max(a['score'] for a in r['arms'].values()) for r in group]
        for mode in ('random', 'fixed', 'heuristic', 'static', 'diag_static', 'adaptive'):
            values = []
            for r in group:
                selected, actions = m.policy(r, train, mode, random.Random(r['root']))
                chosen = r['arms'][selected]
                values.append({'selected': selected, 'score': chosen['score'], 'short': chosen['short'],
                               'long': chosen['long'],
                               'seconds': sum(r['arms'][a]['seconds'] for a in ['residual', *actions])})
            records[mode] = values
        policies = {}
        for mode, values in records.items():
            scores = [v['score'] for v in values]
            policies[mode] = {
                'mean_score': mean(scores), 'mean_short': mean(v['short'] for v in values),
                'mean_long': mean(v['long'] for v in values),
                'mean_regret': mean(c - s for c, s in zip(ceiling, scores, strict=True)),
                'mean_replayed_fit_seconds': mean(v['seconds'] for v in values),
                'selected_counts': dict(sorted(Counter(v['selected'] for v in values).items())),
            }
        differences = [a['score'] - b['score'] for a, b in
                       zip(records['adaptive'], records['diag_static'], strict=True)]
        strong = max(policies[k]['mean_score'] for k in ('fixed', 'heuristic', 'static', 'diag_static'))
        headroom = mean(ceiling) - strong
        report['panels'][panel] = {
            'n': len(group), 'mean_ceiling': mean(ceiling), 'policies': policies,
            'adaptive_minus_diag_static': mean(differences),
            'adaptive_minus_diag_static_bootstrap_95': interval(differences),
            'adaptive_minus_diag_static_positive_roots': sum(d > 0 for d in differences),
            'adaptive_minus_diag_static_tied_roots': sum(d == 0 for d in differences),
            'strongest_nonadaptive_score': strong, 'headroom_above_strongest_nonadaptive': headroom,
            'adaptive_gain_fraction_of_headroom': (policies['adaptive']['mean_score'] - strong) / headroom
            if headroom > 0 else None,
            'architecture_means': {arm: {field: mean(r['arms'][arm][field] for r in group)
                                        for field in ('short', 'long', 'score')} for arm in m.ARMS},
            'architecture_paired_contrasts': {},
            'exploratory_family_contrasts': {},
        }
        for family in sorted({r['family'] for r in group}):
            indexes = [i for i, r in enumerate(group) if r['family'] == family]
            # Avoid publishing aggregates derived from only a handful of private roots.
            if len(indexes) < 16:
                continue
            family_differences = [differences[i] for i in indexes]
            report['panels'][panel]['exploratory_family_contrasts'][family] = {
                'n': len(indexes),
                'adaptive_minus_diag_static': mean(family_differences),
                'same_selected_arm': sum(records['adaptive'][i]['selected'] ==
                                         records['diag_static'][i]['selected'] for i in indexes),
                'positive_roots': sum(d > 0 for d in family_differences),
                'tied_roots': sum(d == 0 for d in family_differences),
                'negative_roots': sum(d < 0 for d in family_differences),
            }
        for left, right in (('prefix_kv', 'shuffled_kv'), ('auxiliary', 'residual')):
            deltas = [r['arms'][left]['score'] - r['arms'][right]['score'] for r in group]
            report['panels'][panel]['architecture_paired_contrasts'][f'{left}_minus_{right}'] = {
                'mean': mean(deltas), 'bootstrap_95': interval(deltas),
                'positive_roots': sum(d > 0 for d in deltas), 'tied_roots': sum(d == 0 for d in deltas),
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.run), indent=2) + '\n')


if __name__ == '__main__':
    main()
