"""Build a train-only RSI request bank from DataGoblin's checked RLT corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def select_requests(rows):
    """Select one replay-checked repair per lineage; never expose its target to the student.

    This function expects rows exclusively from the bound corpus builder. It does not itself
    certify a raw third-party rollout or arbitrary JSONL file.
    """
    by_root = {}
    for row in rows:
        if (row['split'] != 'train' or row['verification']['passed'] is not True
                or row['loss']['eligible'] is not True):
            raise ValueError('non-training or unchecked repair row')
        history = row['input']['history']
        if not any(s['feedback']['status'] == 'failed' for s in history):
            raise ValueError('repair must follow a checked failure')
        request = {'root': row['root'], 'family': row['family'], 'task_digest': row['task_digest'],
                   'episode_digest': row['episode_digest'], 'source_rollouts_sha256': row['source_rollouts_sha256'],
                   'source_row_id': row['id'], 'split': 'train', 'student_context': {'task': row['input']['task']},
                   'fixed_reference': row['target']['candidate'], 'prior_failed_history': history,
                   'moving_reference_source': 'generate_from_current_student_on_train_only'}
        key = row['root']
        if key not in by_root or row['id'] < by_root[key]['source_row_id']:
            by_root[key] = request
    return [by_root[k] for k in sorted(by_root)]


def main():
    from datagoblin.hashing import sha256_file
    from datagoblin.serialization import canonical_json, dump_structured, load_structured
    from datagoblin.training_gym.rlt_gym.corpus import build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='Existing RLT corpus source spec with suite and replay receipts')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must not exist')
    args.out.mkdir(parents=True)
    corpus = args.out / 'checked_corpus'
    manifest = build(load_structured(args.spec), corpus)
    path = corpus / 'repairs.jsonl'
    if manifest['split'] != 'train' or sha256_file(path) != manifest['streams']['repairs']['sha256']:
        raise ValueError('checked corpus receipt mismatch')
    with path.open(encoding='utf-8') as stream:
        requests = select_requests(json.loads(line) for line in stream if line.strip())
    if not requests:
        raise ValueError('no replay-checked train repair roots')
    bank = args.out / 'requests.jsonl'
    with bank.open('x', encoding='utf-8') as stream:
        for request in requests:
            stream.write(canonical_json(request) + '\n')
    dump_structured(args.out / 'manifest.json', {
        'schema': 'dg-rsi-02.train_request_bank.v1', 'roots': len(requests), 'split': 'train',
        'corpus_spec_sha256': sha256_file(args.spec), 'corpus_manifest_sha256': sha256_file(corpus / 'manifest.json'),
        'repair_stream_sha256': sha256_file(path), 'requests_sha256': sha256_file(bank),
        'checkpoint_fit_performed': False, 'selection': 'lexicographically smallest checked repair ID per lineage',
    })


if __name__ == '__main__':
    main()
