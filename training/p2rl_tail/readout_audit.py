"""Aggregate matched native receipts, and export verified training-only prompts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.p2rl_tail.checkpoint_gate import sha256
from training.p2rl_tail.native_readout import ARMS, SEEDS, examples, verify


def root_contrast(values):
    """Each row is a seed and each adjacent pair presents one root in both orders."""
    roots = np.asarray(values, dtype=float).reshape(len(SEEDS), -1, 2).mean(axis=(0, 2))
    rand = np.random.default_rng(20421)
    resamples = roots[rand.integers(len(roots), size=(10000, len(roots)))].mean(1)
    return dict(mean=float(roots.mean()), interval=np.quantile(resamples, [.025, .975]).tolist(),
                root_deltas=roots.tolist())


def audit(path):
    r = json.loads(path.read_text())
    rows = examples()
    if r['rows'] != rows or not all(verify(row['prompt'], 'AB'[row['label']]) for row in rows):
        raise ValueError('panel changed')
    indexed = {(m['arm'], m['seed'], m['step'], m['split']): m for m in r['records']}
    expected = {(a, s, t, k) for a in ARMS for s in SEEDS for t in (0, 8, 32) for k in ('dev', 'confirmation')}
    if set(indexed) != expected or len(indexed) != len(r['records']):
        raise ValueError('incomplete or duplicate arms')
    summary, contrasts = [], {}
    for split in ('dev', 'confirmation'):
        ix = [i for i, row in enumerate(rows) if row['split'] == split]
        for arm in ARMS:
            for step in (0, 8, 32):
                out = [indexed[arm, s, step, split] for s in SEEDS]
                keys = ('correct', 'full_correct', 'conditional_p', 'full_p')
                values = {k: np.array([m[k] for m in out]) for k in keys}
                for v in values.values():
                    if v.shape != (len(SEEDS), len(ix)) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
                        raise ValueError('invalid measurements')
                # Both presentations of a root ask about the same two numbers. The second
                # option is correct in the first order and incorrect in the second.
                pp = values['conditional_p']
                gap = pp[:, ::2] - (1-pp[:, 1::2])
                summary.append(dict(split=split, arm=arm, step=step,
                                    mean_order_pair_gap=float(gap.mean()),
                                    **{k: float(v.mean()) for k, v in values.items()}))
        for control in ('frozen', 'shuffled'):
            delta = [np.subtract(indexed['reinforce', s, 32, split]['correct'],
                                 indexed[control, s, 32, split]['correct']) for s in SEEDS]
            contrasts[f'{split}_{control}'] = root_contrast(delta)
    passed = all(v['mean'] > 0 for v in contrasts.values()) and all(
        contrasts['confirmation_'+c]['interval'][0] > 0 for c in ('frozen', 'shuffled'))
    return dict(receipt_sha256=sha256(path), positions=r['positions'], step=r['step'],
                weights_sha256=r['weights_sha256'],
                source_sha256=r['source_sha256'], tokenizer_sha256=r['tokenizer_sha256'], split_counts=dict(
                    Counter(row['split'] for row in rows)), metrics=summary, contrasts=contrasts, passes=bool(passed),
                block_token_visits=r['block_token_visits'], total_s=r['total_s'],
                raw_full_greedy=sum(r['raw']['full_correct']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    args = parser.parse_args()
    checkpoints = [audit(path) for path in args.runs]
    for field in ('positions', 'weights_sha256'):
        if len({r[field] for r in checkpoints}) != len(checkpoints):
            raise ValueError('duplicate checkpoint')
    for field in ('tokenizer_sha256', 'source_sha256'):
        if len({r[field] for r in checkpoints}) != 1:
            raise ValueError('mismatched source or tokenizer')
    with args.out.open('x') as f:
        json.dump(checkpoints, f, indent=2, allow_nan=False)
    with args.candidates.open('x', encoding='utf-8') as f:
        for row in examples():
            if row['split'] != 'train':
                continue
            action = 'AB'[row['label']]
            if not verify(row['prompt'], action):
                raise ValueError('candidate failed')
            f.write(json.dumps(dict(root=row['root'], prompt=row['prompt'], response=action, split='train',
                                    origin='finite generator', verifier='fixed-width decimal order',
                                    source_sha256=checkpoints[0]['source_sha256'], status='verified_action'))+'\n')


if __name__ == '__main__':
    main()
