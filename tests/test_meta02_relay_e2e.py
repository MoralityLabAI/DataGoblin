"""Synthetic wiring test only: no real model or development receipts."""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip('torch')


def test_two_turn_http_relay_and_steward(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    run = tmp_path / 'synthetic-run'
    run.mkdir()
    arms = ('residual', 'damped', 'input_skip', 'prefix_kv', 'shuffled_kv', 'auxiliary')
    row = {'root': 90123, 'split': 'dev', 'family': 'permutation', 'length': 7, 'arms': {}}
    for index, arm in enumerate(arms):
        row['arms'][arm] = {'diag': {'acc': index / 10, 'first': 0.1, 'loss': 2.0,
                                     'norm': 1.0, 'swap_drop': 0.0}, 'score': index / 10}
    (run / 'root-dev-permutation-000.json').write_text(json.dumps(row))
    observed = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            observed.append((self.path, body))
            action = 'prefix_kv' if len(observed) == 1 else 'auxiliary'
            result = json.dumps({'choices': [{'message': {'content': json.dumps({'try': action})}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(result)))
            self.end_headers()
            self.wfile.write(result)

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    env = dict(os.environ)
    env['PYTHONPATH'] = str(repo / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    base = f'http://127.0.0.1:{server.server_port}/v1'
    first_req = tmp_path / 'first.jsonl'
    first_pred = tmp_path / 'first-pred.jsonl'
    second_req = tmp_path / 'second.jsonl'
    second_pred = tmp_path / 'second-pred.jsonl'
    score = tmp_path / 'score.json'

    def steward(*args):
        subprocess.run([sys.executable, '-m', 'datagoblin.training_gym.meta_driver_eval', *map(str, args)],
                       cwd=repo, env=env, check=True, timeout=30, capture_output=True)

    def relay(requests, predictions, name):
        subprocess.run([sys.executable, str(repo / 'scripts' / 'dg_meta02_relay.py'), '--requests', str(requests),
                        '--predictions', str(predictions), '--audit', str(tmp_path / name),
                        '--base-url', base, '--model', 'synthetic-fixture', '--deadline', str(time.time() + 60)],
                       cwd=repo, env=env, check=True, timeout=30, capture_output=True)

    try:
        steward('stage', '--run', run, '--out', first_req)
        relay(first_req, first_pred, 'first-audit.jsonl')
        steward('advance', '--run', run, '--first', first_pred, '--out', second_req)
        relay(second_req, second_pred, 'second-audit.jsonl')
        steward('score', '--run', run, '--first', first_pred, '--second', second_pred, '--out', score)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    result = json.loads(score.read_text())
    assert result['panels']['heldout_family'] == {'n': 1, 'valid': 1, 'mean_score': 0.5}
    assert result['promotion_authorized'] is False
    assert len(observed) == 2
    first_observation = json.loads(observed[0][1]['messages'][1]['content'])
    second_observation = json.loads(observed[1][1]['messages'][1]['content'])
    assert first_observation['observed'] == {'residual': 0.0}
    assert second_observation['observed'] == {'residual': 0.0, 'prefix_kv': 0.3}
    assert [first_observation['requests_left'], second_observation['requests_left']] == [2, 1]
    assert all(path == '/v1/chat/completions' and set(body) == {'model', 'messages', 'temperature', 'max_tokens'}
               and '90123' not in json.dumps(body) and 'score' not in json.dumps(body) for path, body in observed)
