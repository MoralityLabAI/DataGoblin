"""Audit historical NLL and pair native BF02 semantic probes across checkpoints."""
import argparse
import json
import math
from pathlib import Path

PROTOCOL = (
    'schema', 'tokenizer_sha256', 'native_worker_sha256', 'panel_sha256', 'split', 'roots',
    'depths', 'permutations', 'context', 'dtype', 'device', 'teacher_data_included', 'scope',
)


def historical(receipt):
    if receipt['schema'] != 'aleph.direct-a.stage100m-dev-eval.v1':
        raise ValueError('unexpected historical schema')
    a, b = (receipt[k] for k in ('baseline_10m', 'continued_100m'))
    result = []
    if set(a['per_lane']) != set(b['per_lane']):
        raise ValueError('lane mismatch')
    for item in (a, b):
        lanes = list(item['per_lane'].values())
        labels = sum(r['labels'] for r in lanes)
        positions = sum(r['positions'] for r in lanes)
        if labels != item['total_labels'] or positions != item['total_positions'] or not 0 < labels <= positions:
            raise ValueError('denominator mismatch')
        nll = sum(r['labels'] * r['nll_nats'] for r in lanes) / labels
        if not math.isfinite(nll) or abs(nll-item['overall_nll_nats']) > 1e-6:
            raise ValueError('aggregate NLL mismatch')
        result.append({'step': item['step'], 'nll': nll, 'ppl': math.exp(nll), 'labels': labels})
    for name, lane in a['per_lane'].items():
        if any(lane[k] != b['per_lane'][name][k] for k in ('labels', 'positions', 'packs')):
            raise ValueError('lane denominator changed')
    return {'panel': receipt['dev_panel_index_sha256'], 'checkpoints': result,
            'nll_delta': result[1]['nll']-result[0]['nll'], 'scope': 'historical aggregate arithmetic only'}


def read_run(path):
    protocol = json.loads((path/'protocol.json').read_text())
    if protocol['device'] != 'cpu' or protocol['teacher_data_included'] is not False:
        raise ValueError('unexpected run scope')
    rows = {}
    for line in (path/'rows.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['kind'] != 'semantic':
            continue
        key = (row['id'], row['family'], row['K'], row['mode'], row['perm_index'])
        if key in rows or row['status'] not in ('scored', 'context_overflow'):
            raise ValueError('duplicate or unexpected row')
        if row['K'] not in protocol['depths'] or row['mode'] not in ('original', 'compact'):
            raise ValueError('unregistered arm')
        if not 0 <= row['perm_index'] < protocol['permutations']:
            raise ValueError('unregistered permutation')
        if row['executed_blocks_per_token'] != 4 + 10*row['K']:
            raise ValueError('recurrence schedule mismatch')
        if row['status'] == 'scored':
            for name in ('raw_legal_token_mass', 'conditional_optimal_mass'):
                if not math.isfinite(row[name]) or not 0 <= row[name] <= 1.000000000001:
                    raise ValueError('invalid probability')
            if type(row['correct']) is not bool or row['semantic_token_positions'] != row['prompt_tokens']:
                raise ValueError('invalid outcome or work')
        rows[key] = row
    roots = {(k[0], k[1]) for k in rows}
    expected = {(i, f, k, m, j) for i, f in roots for k in protocol['depths']
                for m in ('original', 'compact') for j in range(protocol['permutations'])}
    if len(roots) != protocol['roots'] or len({i for i, _ in roots}) != len(roots) or set(rows) != expected:
        raise ValueError('incomplete panel')
    if not roots:
        raise ValueError('empty panel')
    return protocol, rows


def paired(paths):
    if len(paths) < 2:
        raise ValueError('at least two checkpoint runs required')
    runs = [read_run(p) for p in paths]
    p0, r0 = runs[0]
    if any(p[k] != p0[k] for p, _ in runs for k in PROTOCOL):
        raise ValueError('incompatible evaluation protocols')
    if len({p['positions'] for p, _ in runs}) != len(runs):
        raise ValueError('duplicate exposure')
    if len({p['weights_sha256'] for p, _ in runs}) != len(runs):
        raise ValueError('duplicate checkpoint identity')
    out = []
    for p, rows in sorted(runs, key=lambda pair: pair[0]['positions']):
        if rows.keys() != r0.keys():
            raise ValueError('unpaired roots')
        for key, row in rows.items():
            ref = r0[key]
            if row['status'] != ref['status'] or row['prompt_tokens'] != ref['prompt_tokens']:
                raise ValueError('unpaired status or token budget')
            if row['status'] == 'scored' and row['permutation'] != ref['permutation']:
                raise ValueError('unpaired option order')
        for depth in p['depths']:
            for mode in ('original', 'compact'):
                group = [r for r in rows.values() if r['K'] == depth and r['mode'] == mode]
                scored = [r for r in group if r['status'] == 'scored']
                n = len(group)
                out.append(dict(positions=p['positions'], depth=depth, mode=mode, total=n, scored=len(scored),
                                conditional_greedy_accuracy=sum(r['correct'] for r in scored)/n,
                                full_vocab_optimal_mass=sum(r['raw_legal_token_mass'] *
                                    r['conditional_optimal_mass'] for r in scored)/n,
                                legal_mass=sum(r['raw_legal_token_mass'] for r in scored)/n,
                                block_token_visits=sum(r['semantic_token_positions'] *
                                    r['executed_blocks_per_token'] for r in scored)))
    return {'panel_sha256': p0['panel_sha256'], 'rows': out,
            'scope': 'paired semantic probes; overflow counts as zero; upstream grader trusted; no RL evidence'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', type=Path)
    parser.add_argument('--runs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.historical and not args.runs:
        parser.error('provide historical receipt or native runs')
    output = {}
    if args.historical:
        output['historical'] = historical(json.loads(args.historical.read_text()))
    if args.runs:
        output['native'] = paired(args.runs)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
