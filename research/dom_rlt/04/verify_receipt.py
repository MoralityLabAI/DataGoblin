"""Check frozen source/manifest and the archived DOM-RLT-04 result grid."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / 'results.json').read_text())
for filename, key in [('run.py', 'source_sha256'), ('PROTOCOL.md', 'protocol_sha256')]:
    assert hashlib.sha256((HERE / filename).read_bytes()).hexdigest() == r[key]
expected = {(s, 'factor', o) for s in (307, 311, 313) for o in ('terminal', 'joint', 'local')}
expected |= {(s, 'gru', o) for s in (307, 311, 313) for o in ('terminal', 'node', 'joint', 'distill')}
assert len(r['fits']) == len(expected) == 21
assert {(x['seed'], x['architecture'], x['objective']) for x in r['fits']} == expected
assert r['paid_calls'] == 0
for x in r['fits']:
    for d in ('6', '10'):
        for row in (x['initial'][d], x['final'][d]):
            assert row['branches'] == 128
            assert 0 <= row['pair_correct'] <= 64
            assert 2 * row['pair_correct'] <= row['node_correct'] <= 128
        if x['architecture'] == 'factor':
            assert x['tables']['correct'] == 8
            assert x['tables']['relation'] == x['tables']['toggle'] == [[0, 1], [1, 0]]
            assert x['final'][d]['pair_correct'] == 64
            assert x['final'][d]['prefix_joint_correct'] == x['final'][d]['swap_donor_correct'] == 128
            assert x['final'][d]['swap_original_correct'] == 0
assert [sum(x['final'][d]['pair_correct'] for x in r['fits'] if x['architecture'] == 'gru' and x['objective'] == 'distill') for d in ('6', '10')] == [11, 5]
print('21 fit receipts and frozen source/protocol checked')
