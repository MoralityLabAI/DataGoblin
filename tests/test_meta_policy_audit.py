import json

import pytest

pytest.importorskip('torch')

from datagoblin.training_gym import meta_neural as m
from scripts.dg_meta02_audit_policy import audit


def make_replay(tmp_path):
    for split, root, family in (('train', 1001, m.TRAIN[0]), ('dev', 2002, m.HOLDOUT[0])):
        row = {'root': root, 'split': split, 'family': family, 'length': 8, 'arms': {}}
        for i, arm in enumerate(m.ARMS):
            row['arms'][arm] = {'diag': {'acc': i / 10, 'first': 0.1, 'loss': 2.0,
                                        'norm': 1.0, 'swap_drop': 0.0},
                                'score': i / 10, 'seconds': 1.0}
        (tmp_path / f'root-{split}-sample.json').write_text(json.dumps(row))
    m.replay(tmp_path)


def test_audit_reproduces_recorded_policy_choices(tmp_path):
    make_replay(tmp_path)
    result = audit(tmp_path)
    assert (result['train_roots'], result['dev_roots'], result['root_policy_checks']) == (1, 1, 6)
    assert result['saved_replay_matches_restricted_views'] is True


def test_audit_rejects_unselected_diagnostic_read(tmp_path, monkeypatch):
    make_replay(tmp_path)

    def leaking_policy(row, train, mode, rng):
        for arm in ('residual', 'auxiliary', 'damped', 'input_skip'):
            row['arms'][arm]['diag']['acc']
        return 'residual', ['damped', 'input_skip']

    monkeypatch.setattr(m, 'policy', leaking_policy)
    with pytest.raises(ValueError, match='unselected development diagnostic'):
        audit(tmp_path)


def test_audit_rejects_private_development_score_read(tmp_path, monkeypatch):
    make_replay(tmp_path)

    def leaking_policy(row, train, mode, rng):
        row['arms']['residual']['score']
        return 'residual', ['damped', 'input_skip']

    monkeypatch.setattr(m, 'policy', leaking_policy)
    with pytest.raises(KeyError, match='score'):
        audit(tmp_path)
