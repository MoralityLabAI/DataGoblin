import json

import pytest

from scripts.dg_meta02_audit_sft import ARMS, SYSTEM, audit


def fixture(tmp_path):
    for split, root in (('train', 1001), ('dev', 2002)):
        row = {'root': root, 'split': split, 'length': 8, 'arms': {}}
        for i, arm in enumerate(ARMS):
            row['arms'][arm] = {'diag': {'acc': i / 10, 'first': 0.1, 'loss': 2.0,
                                        'norm': 1.0, 'swap_drop': 0.0}}
        (tmp_path / f'root-{split}-sample.json').write_text(json.dumps(row))
    rows = []
    histories = [()] + [(arm,) for arm in ARMS if arm != 'residual']
    for history in histories:
        observed = {'residual': 0.0}
        for arm in history:
            observed[arm] = ARMS.index(arm) / 10
        remaining = [arm for arm in ARMS if arm not in observed]
        obs = {'diagnostics': [0.5, 0.0, 0.1, 0.5, 0.125, 0.0], 'observed': observed,
               'remaining': remaining, 'requests_left': 3 - len(observed)}
        rows.append({'root': 1001, 'split': 'train', 'label_kind': 'hindsight_diag_oracle',
                     'messages': [{'role': 'system', 'content': SYSTEM},
                                  {'role': 'user', 'content': json.dumps(obs)},
                                  {'role': 'assistant', 'content': json.dumps({'try': remaining[-1]})}]})
    (tmp_path / 'train_sft.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return rows


def test_audit_accepts_complete_train_histories(tmp_path):
    fixture(tmp_path)
    result = audit(tmp_path)
    assert result['status'] == 'passed'
    assert (result['train_roots'], result['dev_roots'], result['rows']) == (1, 1, 6)
    assert result['train_dev_disjoint'] is True


def test_audit_rejects_dev_root_and_wrong_oracle(tmp_path):
    rows = fixture(tmp_path)
    rows[0]['root'] = 2002
    export = tmp_path / 'train_sft.jsonl'
    export.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='TRAIN-only'):
        audit(tmp_path)
    rows[0]['root'] = 1001
    rows[0]['messages'][2]['content'] = json.dumps({'try': 'damped'})
    export.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='oracle'):
        audit(tmp_path)


def test_audit_rejects_extra_chat_fields(tmp_path):
    rows = fixture(tmp_path)
    rows[0]['messages'][0]['extra'] = 'unexpected'
    (tmp_path / 'train_sft.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='chat fields'):
        audit(tmp_path)
