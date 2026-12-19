"""A bounded binary-action readout experiment on frozen native Aleph representations."""
import argparse
import hashlib
import itertools
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.checkpoint_gate import sha256

BF02 = 'cfb4bf100c1104b4097a30cc2d5766f4505247b3'
SPLITS = ('train', 'dev', 'confirmation')
SEEDS = (61, 62, 63, 64)
ARMS = ('frozen', 'supervised', 'reinforce', 'shuffled')
PATTERN = re.compile(r'Which number is larger\? A: (\d{2}), B: (\d{2})\.\nAnswer:\n')


def examples():
    pairs = list(itertools.combinations(range(10, 50), 2))
    random.Random(262401).shuffle(pairs)
    rows = []
    for i, (low, high) in enumerate(pairs[:64]):
        split = 'train' if i < 32 else 'dev' if i < 48 else 'confirmation'
        for a, b in ((low, high), (high, low)):
            prompt = f'Which number is larger? A: {a}, B: {b}.\nAnswer:\n'
            rows.append(dict(root=f'{low}-{high}', split=split, prompt=prompt, label=int(b > a)))
    return rows


def verify(prompt, action):
    """Grade the emitted letter from the wire text by decimal lexicographic order."""
    match = PATTERN.fullmatch(prompt)
    if not match or action not in ('A', 'B') or match[1] == match[2]:
        return False
    return match[1 + ('AB'.index(action))] == max(match.groups())


def extract(weights, tokenizer, rows):
    from datagoblin.goblinbench_bf02.native import NativeScorer, load_checkpoint
    from datagoblin.goblinbench_bf02.probe import ids, suffix
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    model = load_checkpoint(weights)
    features, logits, rivals, others = [], [], [], []
    captured = []
    positions = 0
    with torch.inference_mode():
        for i, row in enumerate(rows):
            prefix = ids(tok, row['prompt'])
            options = [suffix(tok, row['prompt'], a) for a in ('A', 'B')]
            if any(x is None or len(x) != 1 for x in options) or options[0] == options[1]:
                raise ValueError('unstable answer codebook')
            tokens = [x[0] for x in options]
            hook = model.norm.register_forward_hook(lambda _m, _a, out: captured.append(out[0, -1].float().clone()))
            try:
                raw, _ = model.forward_step(torch.tensor([prefix]))
            finally:
                hook.remove()
            raw = raw[0].float()
            if i == 0:
                _, ref = NativeScorer(model, 2).prefill(prefix)
                torch.testing.assert_close(raw, torch.tensor(ref), rtol=0, atol=0)
                positions += len(prefix)
            features.append(captured.pop())
            logits.append(raw[tokens].clone())
            raw[tokens] = -torch.inf
            rivals.append(raw.max())
            others.append(raw.logsumexp(0))
            positions += len(prefix)
    return tuple(torch.stack(items) for items in (features, logits, rivals, others)), positions


def evaluate(x, logits, rival, other_logz, labels, theta):
    # This is a separate untied output adapter. Only the B logit changes.
    scores = logits.clone()
    scores[:, 1] += x @ theta
    pick = scores.argmax(1)
    selected = scores.gather(1, labels[:, None]).flatten()
    denom = torch.logaddexp(scores.logsumexp(1), other_logz)
    return dict(correct=(pick == labels).int().tolist(),
                full_correct=((pick == labels) & (selected > rival)).int().tolist(),
                conditional_p=scores.softmax(1).gather(1, labels[:, None]).flatten().tolist(),
                full_p=(selected-denom).exp().tolist())


def advance(theta, x, base, labels, uniforms, arm):
    logits = base + x @ theta
    sampled = (uniforms < logits.sigmoid().detach()).long()
    reward = (sampled == labels).float()
    if arm == 'shuffled':
        reward = reward.roll(1)
    if arm == 'supervised':
        loss = F.binary_cross_entropy_with_logits(logits, labels.float())
    else:
        logp = -F.binary_cross_entropy_with_logits(logits, sampled.float(), reduction='none')
        loss = -(logp * (reward - 0.5)).mean()
    grad, = torch.autograd.grad(loss, theta)
    return (theta.detach() - 1.0 * grad).requires_grad_(), int((sampled == labels).sum())


def experiment(tensors, rows):
    h, logits, rival, other = tensors
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    labels = torch.tensor([r['label'] for r in rows])
    center = h[train].mean(0)
    scale = (h[train]-center).square().sum(1).mean().sqrt().clamp_min(1e-6)
    x = (h-center)/scale
    base = logits[:, 1] - logits[:, 0]
    zero = torch.zeros(h.shape[1], requires_grad=True)
    # All post-training arms share this one full-training-batch SFT warm start.
    warm, _ = advance(zero, x[train], base[train], labels[train], torch.zeros(len(train)), 'supervised')
    records = []
    for seed in SEEDS:
        for arm in ARMS:
            rng = torch.Generator().manual_seed(seed)
            theta = warm.detach().clone().requires_grad_()
            successes = 0
            started = time.perf_counter()
            for step in range(33):
                if step in (0, 8, 32):
                    # Both held panels are read only at fixed marks. Never used in updates.
                    for split in ('dev', 'confirmation'):
                        ix = [i for i, row in enumerate(rows) if row['split'] == split]
                        with torch.no_grad():
                            metrics = evaluate(x[ix], logits[ix], rival[ix], other[ix], labels[ix], theta)
                        records.append(dict(seed=seed, arm=arm, step=step, split=split,
                                            verified_samples=successes, **metrics))
                if step == 32 or arm == 'frozen':
                    continue
                ix = torch.randint(len(train), (16,), generator=rng)
                uniforms = torch.rand(len(ix), generator=rng)
                theta, good = advance(theta, x[ix], base[ix], labels[ix], uniforms, arm)
                successes += good
            records[-1]['arm_wall_s'] = time.perf_counter() - started
    raw = evaluate(x, logits, rival, other, labels, zero.detach())
    return raw, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from datagoblin.goblinbench_bf02 import TOKENIZER_SHA256

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    manifest = json.loads((args.export/'MANIFEST.json').read_text())
    weights = args.export/'native/model.safetensors'
    weight_sha = sha256(weights)
    if (weight_sha != manifest['files']['native/model.safetensors']['sha256']
            or sha256(args.tokenizer) != TOKENIZER_SHA256):
        raise ValueError('checkpoint or tokenizer custody mismatch')
    rows = examples()
    if not all(verify(r['prompt'], 'AB'[r['label']]) and not verify(r['prompt'], 'BA'[r['label']]) for r in rows):
        raise ValueError('independent answer verification failed')
    tensors, positions = extract(weights, args.tokenizer, rows)
    extracted = time.perf_counter()
    raw, records = experiment(tensors, rows)
    result = dict(positions=manifest['positions'], step=manifest['step'], weights_sha256=weight_sha,
                  tokenizer_sha256=TOKENIZER_SHA256, bf02=BF02, torch=str(torch.__version__),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  block_token_visits=24*positions, prefills=len(rows)+1, verifier_calls=2*len(rows),
                  extraction_and_hash_s=extracted-started, total_s=time.perf_counter()-started,
                  rows=rows, raw=raw, records=records)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
