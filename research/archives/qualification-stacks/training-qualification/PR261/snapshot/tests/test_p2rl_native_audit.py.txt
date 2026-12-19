"""Fail-closed receipt comparison tests, no real model weights needed."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'native_audit', Path(__file__).parents[1]/'training/p2rl_tail/native_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_historical():
    lanes = {'a': dict(labels=2, positions=3, packs=1, nll_nats=2.)}
    base = dict(step=39, overall_nll_nats=2., total_labels=2, total_positions=3, per_lane=lanes)
    later = copy.deepcopy(base)
    later.update(step=383, overall_nll_nats=1.)
    later['per_lane']['a']['nll_nats'] = 1.
    data = dict(schema='aleph.direct-a.stage100m-dev-eval.v1', dev_panel_index_sha256='fixture',
                baseline_10m=base, continued_100m=later)
    assert audit.historical(data)['nll_delta'] == -1.
    later['overall_nll_nats'] = .9
    with pytest.raises(ValueError):
        audit.historical(data)


def write_run(path, exposure, legal=.01, omit=False, panel='same'):
    path.mkdir()
    p = dict.fromkeys(audit.PROTOCOL, 'fixture')
    p.update(positions=exposure, weights_sha256=str(exposure), panel_sha256=panel, roots=1,
             depths=[2], permutations=1, device='cpu', teacher_data_included=False)
    (path/'protocol.json').write_text(json.dumps(p))
    row = dict(id='root', family='test', K=2, mode='original', perm_index=0, kind='semantic',
               status='scored', executed_blocks_per_token=24, correct=True, raw_legal_token_mass=legal,
               conditional_optimal_mass=.8, prompt_tokens=10, semantic_token_positions=10, permutation=[0, 1])
    rows = [row] if omit else [row, dict(row, mode='compact')]
    (path/'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    return path


def test_paired_mass(tmp_path):
    a, b = write_run(tmp_path/'a', 10), write_run(tmp_path/'b', 100, .2)
    rows = audit.paired([a, b])['rows']
    assert len(rows) == 4
    assert rows[0]['conditional_greedy_accuracy'] == 1.
    assert rows[0]['full_vocab_optimal_mass'] == pytest.approx(.008)
    assert rows[2]['full_vocab_optimal_mass'] == pytest.approx(.16)
    assert rows[0]['block_token_visits'] == 240


def test_missing_and_changed_panel(tmp_path):
    a = write_run(tmp_path/'a', 10)
    b = write_run(tmp_path/'b', 100, omit=True)
    c = write_run(tmp_path/'c', 200, panel='different')
    for path in (b, c):
        with pytest.raises(ValueError):
            audit.paired([a, path])
