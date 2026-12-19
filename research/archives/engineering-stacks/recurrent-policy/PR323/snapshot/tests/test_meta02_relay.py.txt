import json
import sys
import time
from unittest import mock

import pytest

from scripts import dg_meta02_relay


def test_relay_releases_only_messages(tmp_path):
    request_path = tmp_path / 'requests.jsonl'
    prediction_path = tmp_path / 'predictions.jsonl'
    audit_path = tmp_path / 'audit.jsonl'
    request_path.write_text(json.dumps({'task_id': 'private-binding', 'messages': [
        {'role': 'user', 'content': 'released diagnostic'}]}) + '\n')
    response = mock.MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(
        {'choices': [{'message': {'content': '{"try":"prefix_kv"}'}}]}).encode()
    opener = mock.Mock()
    opener.open.return_value = response
    argv = ['relay', '--requests', str(request_path), '--predictions', str(prediction_path),
            '--audit', str(audit_path), '--base-url', 'http://127.0.0.1:12345/v1',
            '--model', 'driver', '--deadline', str(time.time() + 60)]
    with mock.patch.object(sys, 'argv', argv), mock.patch.object(
        dg_meta02_relay.urllib.request, 'build_opener', return_value=opener
    ):
        dg_meta02_relay.main()
    sent = json.loads(opener.open.call_args.args[0].data)
    assert sent['messages'] == [{'role': 'user', 'content': 'released diagnostic'}]
    assert 'private-binding' not in json.dumps(sent)
    assert json.loads(prediction_path.read_text()) == {'task_id': 'private-binding', 'try': 'prefix_kv'}
    assert json.loads(audit_path.read_text())['valid_format'] is True


def test_rejects_non_loopback_before_opening_outputs(tmp_path):
    request_path = tmp_path / 'requests.jsonl'
    request_path.write_text('')
    prediction_path = tmp_path / 'predictions.jsonl'
    audit_path = tmp_path / 'audit.jsonl'
    argv = ['relay', '--requests', str(request_path), '--predictions', str(prediction_path),
            '--audit', str(audit_path), '--base-url', 'http://example.com/v1',
            '--model', 'driver', '--deadline', str(time.time() + 60)]
    with mock.patch.object(sys, 'argv', argv), pytest.raises(SystemExit):
        dg_meta02_relay.main()
    assert not prediction_path.exists()
    assert not audit_path.exists()
