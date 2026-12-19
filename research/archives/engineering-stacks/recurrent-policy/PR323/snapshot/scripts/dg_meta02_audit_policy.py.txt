"""Audit DG-META-02 symbolic policy replay with restricted diagnostic-only views."""
from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator, Mapping
from pathlib import Path

from datagoblin.training_gym import meta_neural as m

MODES = ('random', 'fixed', 'heuristic', 'static', 'diag_static', 'adaptive')


class TrackedArms(Mapping):
    """Expose baseline diagnostics and selected-arm accuracy, recording every arm read."""

    def __init__(self, arms: dict) -> None:
        self._arms = arms
        self.reads: set[str] = set()

    def __getitem__(self, arm: str) -> dict:
        self.reads.add(arm)
        diag = self._arms[arm]['diag']
        allowed = ('acc', 'first', 'loss', 'norm', 'swap_drop') if arm == 'residual' else ('acc',)
        return {'diag': {key: diag[key] for key in allowed}}

    def __iter__(self) -> Iterator:
        return iter(self._arms)

    def __len__(self) -> int:
        return len(self._arms)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def audit(run: Path) -> dict:
    rows = [json.loads(path.read_text()) for path in sorted(run.glob('root-*.json'))]
    require(all(set(row['arms']) == set(m.ARMS) for row in rows), 'incomplete roots')
    train = [row for row in rows if row['split'] == 'train']
    dev = [row for row in rows if row['split'] == 'dev']
    train_ids = {row['root'] for row in train}
    dev_ids = {row['root'] for row in dev}
    require(bool(train) and bool(dev) and len(train_ids) == len(train) and len(dev_ids) == len(dev),
            'missing or duplicate roots')
    require(not (train_ids & dev_ids) and len(train) + len(dev) == len(rows), 'split custody violation')
    safe_train = [{'length': row['length'], 'arms': {arm: {'diag': dict(row['arms'][arm]['diag'])}
                                                       for arm in m.ARMS}} for row in train]
    report = json.loads((run / 'report.json').read_text())
    require(report['promotion_authorized'] is False, 'promotion flag must remain disabled')
    checked = 0
    for panel in ('in_family', 'heldout_family'):
        group = [row for row in dev if (row['family'] in m.HOLDOUT) == (panel == 'heldout_family')]
        expected_ids = {row['root'] for row in group}
        for mode in MODES:
            saved = report['panels'][panel][mode]['rows']
            saved_by_root = {row['root']: row for row in saved}
            require(len(saved_by_root) == len(saved) and set(saved_by_root) == expected_ids,
                    'saved replay root coverage differs')
            for row in group:
                raw = m.policy(row, train, mode, random.Random(row['root']))
                tracked = TrackedArms(row['arms'])
                guarded = m.policy({'length': row['length'], 'arms': tracked}, safe_train,
                                   mode, random.Random(row['root']))
                selected, actions = guarded
                require(len(actions) == 2 and len(set(actions)) == 2 and selected in ('residual', *actions),
                        'invalid two-experiment policy result')
                require(tracked.reads == {'residual', *actions}, 'unselected development diagnostic accessed')
                require(raw == guarded, 'restricted view changed policy selection')
                saved_row = saved_by_root[row['root']]
                require(saved_row['selected'] == selected and saved_row['actions'] == actions,
                        'saved replay differs from restricted selection')
                checked += 1
    return {'status': 'passed', 'train_roots': len(train), 'dev_roots': len(dev), 'policy_modes': len(MODES),
            'root_policy_checks': checked, 'training_view': 'diagnostics only',
            'development_view': 'baseline diagnostics and selected-arm accuracy only',
            'saved_replay_matches_restricted_views': True, 'promotion_authorized': False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
