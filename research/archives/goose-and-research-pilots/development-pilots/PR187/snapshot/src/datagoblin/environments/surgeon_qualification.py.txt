"""Offline first-action qualification packets for an operator-capped checkpoint runner."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from datagoblin.environments import surgeon_allocation as a
from datagoblin.environments import surgeon_teacher as t


def cases():
    for family, seed, budget in product(a.FAMILIES, (81, 82), (128, 256)):
        yield f'{family}-{seed}-{budget}', t.fixture(6, seed, family), budget


def packets():
    rows = []
    for identifier, p, budget in cases():
        s, h = p.support, 3
        base = p.base(s, h)
        edges = tuple(p.edges(s).values())
        receipts = [t.Level(0, *base[:2]) for _ in edges]
        rows.append({'id': identifier, 'horizon': h, 'budget': budget - 2,
                     'options': [{'query': i, 'depth': d,
                                  'features': a.features(p, h, edge, d, (i, 0), receipts, budget - 2)}
                                 for i, edge in enumerate(edges) for d in range(1, h + 1)]})
    return {'schema': 'surgeon-first-action-v1',
            'task': 'Select one query and depth from options. Return only id, query and depth.',
            'feature_names': ['bias', 'width/8', 'horizon/4', 'depth/4', 'depth/horizon',
                              'support_fraction', 'smaller_branch_mass_fraction', 'base_child_lower_sum',
                              'base_child_upper_sum', 'mean_child_legal_fraction', 'depth_squared/16',
                              'depth_times_width/32', 'current_depth/horizon', 'current_lower',
                              'current_upper', 'root_lower', 'root_upper', 'remaining_budget/512_clipped'],
            'packets': rows}


def score_action(p, budget, query, depth):
    s, h = p.support, 3
    base = p.base(s, h)
    ledger = a.Ledger(budget - 2)
    receipts = [t.Level(0, *base[:2]) for _ in p.edges(s)]
    try:
        bounds, _ = a.execute(p, h, query, depth, 8, ledger)
        receipts[query] = t.Level(0, *bounds)
        status = 'admitted'
    except a.Exhausted:
        status = 'budget_exhausted'
    low, high = a.root(receipts)
    opt = t.Engine(p, 4096).solve(s, h, h)[0]
    assert low <= opt <= high
    scale = 20 * p.mass(s)
    return {'status': status, 'gap': (high - low) / scale, 'regret': (opt - low) / scale,
            'charged_transaction_work': ledger.used}


def audit(responses):
    """Validate untrusted proposals, never accept model-reported costs or proof values."""
    if not isinstance(responses, list):
        raise ValueError('expected response list')
    indexed = {}
    expected = {identifier for identifier, _, _ in cases()}
    for row in responses:
        if (not isinstance(row, dict) or set(row) != {'id', 'query', 'depth'}
                or not isinstance(row['id'], str) or row['id'] not in expected or row['id'] in indexed):
            raise ValueError('unknown, duplicate or malformed response')
        indexed[row['id']] = row
    rows = []
    for identifier, p, budget in cases():
        row = indexed.get(identifier)
        if row is None:
            rows.append({'id': identifier, 'status': 'missing'})
            continue
        q, d = row['query'], row['depth']
        if type(q) is not int or type(d) is not int or not 0 <= q < len(p.edges(p.support)) or not 1 <= d <= 3:
            rows.append({'id': identifier, 'status': 'invalid'})
            continue
        rows.append({'id': identifier, **score_action(p, budget, q, d),
                     'optimistic_baseline': score_action(p, budget, 0, 1)})
    return {'schema': 'surgeon-first-action-audit-v1', 'rows': rows,
            'inference_cost_charged': False, 'checkpoint_identity_verified': False,
            'real_checkpoint_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('packets', 'audit'))
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'audit':
        if args.responses is None:
            parser.error('audit requires --responses')
        result = audit(json.loads(args.responses.read_text(encoding='utf-8')))
    else:
        result = packets()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
