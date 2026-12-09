import json

import pytest

pytest.importorskip('torch')
from datagoblin.training_gym import meta_neural as m
from scripts.dg_meta02_aggregate import summarize


def test_aggregate_counts_and_does_not_export_roots(tmp_path):
    for split, family, root in [('train', 'add', 12345), ('dev', 'permutation', 67890)]:
        arms = {}
        for i, arm in enumerate(m.ARMS):
            arms[arm] = {
                'diag': {'acc': i / 10, 'first': 0.0, 'loss': 1.0, 'norm': 1.0, 'swap_drop': 0.0},
                'score': i / 10, 'short': i / 10, 'long': i / 10, 'seconds': 2.0,
                'parameters': 10, 'peak_cuda_reserved': 1024, 'train_tokens': 20, 'block_token_visits': 40,
            }
        m.save(tmp_path / f'root-{split}.json', {'split': split, 'family': family, 'root': root,
                                                  'length': 7, 'arms': arms})
    report = summarize(tmp_path)
    panel = report['panels']['heldout_family']
    assert report['complete_roots'] == {'dev/permutation': 1, 'train/add': 1}
    assert report['completed_fits'] == 12
    assert report['fits_with_nonfinite_metrics'] == 0
    assert report['train_tokens'] == 240
    assert panel['mean_ceiling'] == 0.5
    assert panel['policies']['fixed']['mean_replayed_fit_seconds'] == 6.0
    assert panel['adaptive_minus_diag_static_bootstrap_95'] is None
    assert '67890' not in json.dumps(report)
    assert report['promotion_authorized'] is False
