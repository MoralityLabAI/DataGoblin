import copy
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "rsi02_prepare_requests", Path(__file__).resolve().with_name("prepare_requests.py")
)
assert _SPEC and _SPEC.loader
_PREP = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PREP)
select_requests = _PREP.select_requests


def test_request_custody_and_student_context():
    row = {'id': 'b', 'root': 'root', 'family': 'finite_state_plan', 'task_digest': 'task',
           'episode_digest': 'episode', 'source_rollouts_sha256': 'source', 'split': 'train',
           'verification': {'passed': True}, 'loss': {'eligible': True},
           'input': {'task': {'prompt': 'public'},
                     'history': [{'candidate': 'wrong', 'feedback': {'status': 'failed'}}]},
           'target': {'candidate': 'correct'}}
    other = copy.deepcopy(row)
    other['id'] = 'a'
    result = select_requests([row, other])
    assert len(result) == 1
    assert result[0]['student_context'] == {'task': {'prompt': 'public'}}
    assert result[0]['fixed_reference'] == 'correct'
    assert result[0]['source_row_id'] == 'a'
    for key, value in [('split', 'ordinary_test'), ('verification', {'passed': False}),
                       ('loss', {'eligible': False})]:
        bad = copy.deepcopy(row)
        bad[key] = value
        with pytest.raises(ValueError):
            select_requests([bad])
