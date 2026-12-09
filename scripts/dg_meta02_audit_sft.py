"""Audit a private DG-META-02 SFT export against its train receipts, emitting counts only."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ('residual', 'damped', 'input_skip', 'prefix_kv', 'shuffled_kv', 'auxiliary')
SYSTEM = ('Choose one untried loop design to maximize diagnostic accuracy within the budget. '
          'Features: length/16, baseline accuracy, first-loop accuracy, loss/4, norm/8, '
          'state-swap accuracy drop. Output JSON with key try. No promotion authority.')


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def audit(run: Path) -> dict:
    train = [json.loads(path.read_text()) for path in run.glob('root-train-*.json')]
    dev = [json.loads(path.read_text()) for path in run.glob('root-dev-*.json')]
    by_root = {row['root']: row for row in train}
    dev_roots = {row['root'] for row in dev}
    require(bool(train) and bool(dev), 'both train and dev root sets are required')
    require(len(by_root) == len(train) and len(dev_roots) == len(dev), 'duplicate root IDs')
    require(not (set(by_root) & dev_roots), 'train/dev root overlap')
    require(all(row['split'] == 'train' and set(row['arms']) == set(ARMS) for row in train),
            'incomplete or mislabeled training root')
    require(all(row['split'] == 'dev' and set(row['arms']) == set(ARMS) for row in dev),
            'incomplete or mislabeled development root')
    raw = (run / 'train_sft.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require(len(rows) == len(train) * 6, 'unexpected SFT row count')
    histories = defaultdict(set)
    labels = Counter()
    for row in rows:
        require(set(row) == {'split', 'root', 'label_kind', 'messages'}, 'unexpected SFT row fields')
        require(row['split'] == 'train' and row['label_kind'] == 'hindsight_diag_oracle',
                'invalid split or label kind')
        require(row['root'] in by_root and row['root'] not in dev_roots, 'SFT root is not TRAIN-only')
        source = by_root[row['root']]
        messages = row['messages']
        require([m['role'] for m in messages] == ['system', 'user', 'assistant'], 'invalid chat roles')
        require(all(set(m) == {'role', 'content'} for m in messages) and messages[0]['content'] == SYSTEM,
                'unexpected chat fields or system instruction')
        obs = json.loads(messages[1]['content'])
        answer = json.loads(messages[2]['content'])
        require(set(obs) == {'diagnostics', 'observed', 'remaining', 'requests_left'} and set(answer) == {'try'},
                'unexpected observation or answer fields')
        base = source['arms']['residual']['diag']
        expected = [source['length'] / 16, base['acc'], base['first'], base['loss'] / 4,
                    base['norm'] / 8, base['swap_drop']]
        require(obs['diagnostics'] == expected, 'diagnostic features do not match TRAIN receipt')
        observed = obs['observed']
        require('residual' in observed and 1 <= len(observed) <= 2, 'invalid observation history')
        require(all(arm in ARMS and value == source['arms'][arm]['diag']['acc']
                    for arm, value in observed.items()), 'observed value does not match TRAIN receipt')
        remaining = [arm for arm in ARMS if arm not in observed]
        require(obs['remaining'] == remaining and obs['requests_left'] == 3 - len(observed),
                'invalid remaining actions or budget')
        choice = answer['try']
        require(choice in remaining, 'answer is not an available action')
        require(source['arms'][choice]['diag']['acc'] == max(source['arms'][arm]['diag']['acc']
                                                             for arm in remaining),
                'answer does not match TRAIN diagnostic oracle')
        history = tuple(arm for arm in observed if arm != 'residual')
        require(history not in histories[row['root']], 'duplicate observation history')
        histories[row['root']].add(history)
        labels[choice] += 1
    expected_histories = {()} | {(arm,) for arm in ARMS if arm != 'residual'}
    require(set(histories) == set(by_root) and all(h == expected_histories for h in histories.values()),
            'missing TRAIN observation history')
    return {'status': 'passed', 'train_roots': len(train), 'dev_roots': len(dev), 'rows': len(rows),
            'train_dev_disjoint': True, 'histories_per_train_root': 6,
            'labels_match_train_diagnostics': True, 'export_sha256': hashlib.sha256(raw).hexdigest(),
            'label_counts': dict(sorted(labels.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
