"""Bounded offline census of normalized, pinned candidate documents."""

import argparse
import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path

AXES = (
    (r'\b(?:initial|before|input|precondition)\b', r'\b(?:after|output|result|postcondition)\b'),
    (r'\b(?:depends on|requires|imports|lemma)\b', r'\b(?:definition|function|section|theorem)\b'),
    (r'\b(?:test|assert|proof|verify|invariant)\b', r'\b(?:expected|equals|checked|holds|passes)\b'),
    (r'\b(?:error|failed|bug|failure)\b', r'\b(?:fix|repair|corrected|diagnosis)\b'),
    (r'\b(?:first|step 1)\b', r'\b(?:then|step 2|subsequently)\b'),
)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest_json(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def signals(text):
    return tuple(sum(bool(re.search(pattern, text, re.I)) for pattern in axis) for axis in AXES)


def sample(rows, *, seed, limit=2000, max_chars=262144):
    """Select bottom-k distinct rows from a finite, predeclared inventory."""
    if not 1 <= limit <= 2000 or not 1 <= max_chars <= 262144:
        raise ValueError('invalid resource bound')
    heap = []
    counts = Counter()
    seen = set()
    for row in rows:
        counts['scanned'] += 1
        if not isinstance(row, dict):
            counts['invalid'] += 1
            continue
        required = ('source', 'revision', 'id', 'root', 'text', 'rights_status', 'custody')
        if any(not isinstance(row.get(key), str) or not row[key] for key in required):
            counts['invalid'] += 1
            continue
        if not re.fullmatch('[0-9a-f]{40}', row['revision']):
            counts['unpinned'] += 1
            continue
        if row['custody'] != 'train' or row['rights_status'] != 'cleared':
            counts['quarantined'] += 1
            continue
        if len(row['text']) > max_chars:
            counts['oversize'] += 1
            continue
        key = digest_json([row['source'], row['revision'], row['id']])
        if key in seen:
            counts['duplicate_id'] += 1
            continue
        seen.add(key)
        rank = int(digest_json([seed, key]), 16)
        item = (-rank, key, row)
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [row for _, _, row in sorted(heap, reverse=True)], dict(counts)


def census(rows, *, seed, limit=2000, encode=None):
    selected, counts = sample(rows, seed=seed, limit=limit)
    histogram = Counter()
    roots = set()
    bytes_seen = set()
    tokens = 0
    chars = 0
    for row in selected:
        text = row['text']
        digest = sha(text.encode())
        if digest in bytes_seen:
            continue
        bytes_seen.add(digest)
        roots.add(row['root'])
        chars += len(text)
        histogram[str(sum(signals(text)))] += 1
        if encode is not None:
            tokens += len(encode(text))
    return {
        'status': 'candidate_census_only', 'admitted_positions': 0,
        'counts': counts, 'sampled': len(selected), 'exact_unique': len(bytes_seen),
        'distinct_roots': len(roots), 'characters': chars,
        'lexical_score_histogram': dict(sorted(histogram.items())),
        'unique_sample_tokens': tokens if encode is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', required=True)
    parser.add_argument('--limit', type=int, default=2000)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--tokenizer-sha256')
    args = parser.parse_args()
    encode = None
    if args.tokenizer is not None:
        if sha(args.tokenizer.read_bytes()) != args.tokenizer_sha256:
            raise ValueError('tokenizer digest mismatch')
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids  # noqa: E731
    elif args.tokenizer_sha256:
        raise ValueError('missing tokenizer')
    with args.input.open(encoding='utf-8') as handle:
        report = census((json.loads(line) for line in handle if line.strip()),
                        seed=args.seed, limit=args.limit, encode=encode)
    report['seed'] = args.seed
    report['tokenizer_sha256'] = args.tokenizer_sha256
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, sort_keys=True, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
