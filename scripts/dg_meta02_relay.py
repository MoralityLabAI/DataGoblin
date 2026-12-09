"""Relay already-staged DG-META-02 requests to a separately isolated loopback model.

This relay never reads the private root receipts. The operator must independently verify
that the inference process cannot access those receipts before using this program.
"""
import argparse
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--deadline', required=True, type=float, help='absolute Unix time')
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args()
    parsed = urllib.parse.urlsplit(args.base_url)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1') or parsed.username:
        parser.error('base URL must be an unauthenticated HTTP loopback URL')
    if parsed.query or parsed.fragment or not 1 <= args.timeout <= 300 or not math.isfinite(args.deadline):
        parser.error('invalid base URL or timeout')
    rows = [json.loads(line) for line in args.requests.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len({r['task_id'] for r in rows}) != len(rows):
        parser.error('duplicate staged task IDs')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    url = args.base_url.rstrip('/') + '/chat/completions'
    with args.predictions.open('x', encoding='utf-8') as predictions, args.audit.open('x', encoding='utf-8') as audit:
        for row in rows:
            result = {'task_id': row['task_id'], 'try': '__invalid__'}
            trace = {'task_id': row['task_id'], 'valid_format': False}
            remaining = args.deadline - time.time()
            if remaining <= 0:
                trace['error'] = 'deadline reached'
            else:
                try:
                    payload = json.dumps({'model': args.model, 'messages': row['messages'],
                                          'temperature': 0, 'max_tokens': 128}).encode('utf-8')
                    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
                    with opener.open(req, timeout=min(args.timeout, remaining)) as resp:
                        raw = resp.read(1_000_001)
                    if len(raw) > 1_000_000:
                        raise ValueError('response exceeded size limit')
                    response = json.loads(raw)
                    content = response['choices'][0]['message']['content']
                    trace['response'] = content
                    action = json.loads(content)
                    if isinstance(action, dict) and set(action) == {'try'} and isinstance(action['try'], str):
                        result['try'] = action['try']
                        trace['valid_format'] = True
                except (urllib.error.URLError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                    trace['error'] = f'{type(exc).__name__}: {exc}'
            predictions.write(json.dumps(result) + '\n')
            predictions.flush()
            audit.write(json.dumps(trace) + '\n')
            audit.flush()


if __name__ == '__main__':
    main()
