"""DG-RSI-02 constructive finite-kernel CPU proxy (oracle-informed teacher)."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

N = 9
ARMS = ('SFT', 'K1', 'K2', 'K4', 'K8', 'fixed_reference', 'moving_reference')


def dataset():
    rng = torch.Generator().manual_seed(20261130)
    seen = set()
    ordinary, ood = [], []
    while len(ordinary) < 1280 or len(ood) < 384:
        b = tuple(torch.randperm(N, generator=rng).tolist())
        if b in seen:
            continue
        seen.add(b)
        q = int(torch.randint(N, (), generator=rng))
        dest, cap = (ood, 384) if b[0] > b[1] > b[2] else (ordinary, 1280)
        if len(dest) < cap:
            dest.append((b, q))

    def pack(rows):
        b = torch.tensor([r[0] for r in rows])
        q = torch.tensor([r[1] for r in rows])
        return b, q, (b == q[:, None]).long().argmax(-1)

    return {'train': pack(ordinary[:640]), 'calibration': pack(ordinary[640:896]),
            'test': pack(ordinary[896:]), 'ood': pack(ood)}


def teacher(goals):
    states = torch.arange(N).expand(len(goals), -1)
    direction = (goals[:, None] - states).sign()
    toward = (states + direction).clamp(0, N - 1)
    away = (states - direction).clamp(0, N - 1)
    k = 0.90 * F.one_hot(toward, N).float() + 0.06 * F.one_hot(states, N).float()
    k += 0.02 * F.one_hot(away, N).float() + 0.02 / N
    p = torch.cat((k, torch.full((len(goals), 1, N), 1 / N)), 1)
    powers = {1: p}
    for m in range(2, 9):
        powers[m] = powers[m - 1] @ k
    return powers


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(N, 8)
        self.net = nn.Sequential(nn.Linear(21, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, b, q, prior):
        pos = torch.arange(N, device=b.device).float()[None, :].expand_as(b)
        prev = prior.float()[:, None].expand_as(pos)
        null = (prior == N).float()[:, None].expand_as(pos)
        offset = (pos - prev) / N
        feats = torch.stack((pos / N, prev / N, null, offset, offset.abs()), -1)
        emb = torch.cat((self.embed(b), self.embed(q)[:, None].expand(-1, N, -1)), -1)
        return self.net(torch.cat((emb, feats), -1)).squeeze(-1)


def all_states(b, q):
    return b.repeat_interleave(N + 1, 0), q.repeat_interleave(N + 1), torch.arange(N + 1).repeat(len(b))


def sample(p, rng):
    u = torch.rand((len(p), 1), generator=rng)
    return (u > p.cumsum(-1)).sum(-1).clamp(max=N - 1)


def train(model, data, arm, seed, epochs):
    b, q, g = data
    powers = teacher(g)
    xx, yy, pp = all_states(b, q)
    targets = {f'K{m}': powers[m].reshape(-1, N) for m in (1, 2, 4, 8)}
    targets['SFT'] = F.one_hot(g.repeat_interleave(N + 1), N).float()
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    steps = rows = refs = good_refs = 0
    for _ in range(epochs):
        for ids in torch.randperm(len(xx), generator=rng).split(256):
            root, prior = ids // (N + 1), pp[ids]
            logits = model(xx[ids], yy[ids], prior)
            if arm in ('fixed_reference', 'moving_reference'):
                # Both arms execute the same number of additional forward rows.
                with torch.no_grad():
                    current = model(xx[ids], yy[ids], torch.full_like(prior, N)).softmax(-1)
                    ref = sample(current if arm == 'moving_reference' else torch.full_like(current, 1 / N), rng)
                    null = prior == N
                    target = powers[4][root, prior].clone()
                    target[null] = powers[3][root[null], ref[null]]
                    refs += len(ids)
                    good_refs += int((ref[null] == g[root[null]]).sum())
            else:
                target = targets[arm][ids]
            loss = -(target * logits.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            rows += len(ids)
    return {'optimizer_steps': steps, 'training_rows': rows, 'reference_forward_rows': refs,
            'correct_null_references': good_refs}


def score(p, goals):
    k = p[:, :N]
    a = p[:, N:N + 1]
    g = goals[:, None, None]
    correct = a.gather(2, g).flatten()
    curve, repairs, breaks = [float(correct.mean())], [], []
    for _ in range(7):
        stay = k[torch.arange(len(goals)), goals, goals]
        next_a = a @ k
        nxt = next_a.gather(2, g).flatten()
        broken = correct * (1 - stay)
        repaired = nxt - correct + broken
        repairs.append(float(repaired.sum() / (1 - correct).sum().clamp_min(1e-12)))
        breaks.append(float(broken.sum() / correct.sum().clamp_min(1e-12)))
        a, correct = next_a, nxt
        curve.append(float(correct.mean()))
    return {'greedy_first': float((p[:, N].argmax(-1) == goals).float().mean()),
            'expected_accuracy': curve, 'repair_rates': repairs, 'break_rates': breaks}


@torch.no_grad()
def evaluate(model, data):
    b, q, g = data
    powers = teacher(g)
    p = model(*all_states(b, q)).softmax(-1).reshape(-1, N + 1, N)
    result = score(p, g)
    result['target_tv'] = {str(m): float((p - powers[m]).abs().sum(-1).mean() / 2) for m in (1, 2, 4, 8)}
    result['null_target_tv'] = {str(m): float((p[:, N] - powers[m][:, N]).abs().sum(-1).mean() / 2)
                                for m in (1, 2, 4, 8)}
    return result


def run(seeds, epochs):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = dataset()
    teachers = {s: score(teacher(d[2])[1], d[2]) for s, d in splits.items()}
    cal = teachers['calibration']['expected_accuracy']
    if cal[3] - cal[0] < 0.10:
        raise RuntimeError('teacher failed four-attempt repair-headroom qualification')
    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        base = Policy()
        result = {'seed': seed, 'arms': {}}
        for arm in ARMS:
            model = Policy()
            model.load_state_dict(base.state_dict())
            start = time.process_time()
            receipt = train(model, splits['train'], arm, seed + 100, epochs)
            receipt['fit_cpu_seconds'] = time.process_time() - start
            receipt['scores'] = {s: evaluate(model, splits[s]) for s in ('calibration', 'test', 'ood')}
            result['arms'][arm] = receipt
        runs.append(result)
    return {'schema': 'dg-rsi-02.constructive.v1', 'evidence_class': 'synthetic_oracle_informed_positive_control',
            'parameters': sum(p.numel() for p in Policy().parameters()), 'epochs': epochs, 'runs': runs,
            'teacher_scores': teachers, 'splits': {k: {'boards': len(v[0]), 'sha256': hashlib.sha256(
                v[0].numpy().tobytes() + v[1].numpy().tobytes()).hexdigest()} for k, v in splits.items()},
            'torch_version': torch.__version__,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 23, 37, 53])
    args = parser.parse_args()
    if not 1 <= args.epochs <= 40 or not 1 <= len(args.seeds) <= 16 or len(set(args.seeds)) != len(args.seeds):
        parser.error('bounded epochs and distinct seeds required')
    result = run(args.seeds, args.epochs)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
