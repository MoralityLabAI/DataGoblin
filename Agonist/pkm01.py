"""DG-PKM-01: CPU-only synthetic composition pilot, not an LM scaling fit."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

ARMS = ('dense', 'stem', 'moe', 'fine_moe', 'pkm', 'pkm_phase')


def world(seed, entities=64, relations=8):
    g = torch.Generator().manual_seed(seed)
    maps = torch.stack([torch.arange(entities)] + [torch.randperm(entities, generator=g)
                                                for _ in range(relations - 1)])
    train, test = [], []
    for a in range(1, relations):
        for b in range(relations):
            dest = test if b and (a + 2 * b) % 4 == 0 else train
            dest.extend((x, a, b, int(maps[b, maps[a, x]]), int(maps[a, x]))
                        for x in range(entities))
    return torch.tensor(train), torch.tensor(test)


class Memory(nn.Module):
    def __init__(self, arm, width, keys, top):
        super().__init__()
        self.arm, self.top, self.keys = arm, top, keys
        if arm == 'dense':
            self.dense = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        elif arm == 'stem':
            self.values = nn.Embedding(64 * 8, width)
        elif arm in ('moe', 'fine_moe'):
            count = keys * (4 if arm == 'fine_moe' else 1)
            inner = max(1, width // 2) if arm == 'fine_moe' else 2 * width
            self.router = nn.Linear(width, count)
            self.up = nn.Parameter(torch.randn(count, width, inner) / width**0.5)
            self.down = nn.Parameter(torch.randn(count, inner, width) / inner**0.5)
        else:
            self.query = nn.Linear(width, width)
            self.left = nn.Parameter(torch.randn(keys, width // 2) / (width // 2)**0.5)
            self.right = nn.Parameter(torch.randn_like(self.left))
            self.values = nn.Embedding(keys * keys, width)

    def forward(self, h, token, relation, previous=None, ablation='none'):
        if self.arm == 'dense':
            return self.dense(h), None, None
        if self.arm == 'stem':
            ids = (token * 8 + relation).unsqueeze(-1)
            return self.values(ids[:, 0]), ids, None
        if self.arm in ('moe', 'fine_moe'):
            score = self.router(h)
            ids = score.argmax(-1)
            z = torch.bmm(h[:, None], self.up[ids])
            z = torch.bmm(torch.nn.functional.gelu(z), self.down[ids]).squeeze(1)
            return z * score.softmax(-1).gather(1, ids[:, None]), ids[:, None], None
        q, r = self.query(h).chunk(2, dim=-1)
        sa, ia = (q @ self.left.T).topk(self.top)
        sb, ib = (r @ self.right.T).topk(self.top)
        joint = (sa[:, :, None] + sb[:, None, :]).flatten(1)
        scores, ix = joint.topk(self.top)
        ids = (ia[:, :, None] * self.keys + ib[:, None, :]).flatten(1).gather(1, ix)
        w = scores.softmax(-1)
        novel = None
        if previous is not None:
            novel = ~(ids[:, :, None] == previous[:, None, :]).any(-1)
            if ablation == 'novel':
                w = w.masked_fill(novel, 0)
            elif ablation == 'random':
                # Fixed seed per evaluation call; equal removed row count per example.
                g = torch.Generator().manual_seed(7351)
                order = torch.rand(w.shape, generator=g).argsort(-1)
                w = w.masked_fill(order < novel.sum(-1, keepdim=True), 0)
        return (self.values(ids) * w[:, :, None]).sum(1), ids, novel


class Model(nn.Module):
    def __init__(self, arm, width, keys, top, passes, protocol):
        super().__init__()
        self.passes = passes
        self.protocol = protocol
        self.arm = arm
        self.entity = nn.Embedding(64, width)
        self.relation = nn.Embedding(8, width)
        self.relation2 = nn.Embedding(8, width)
        self.phase = nn.Embedding(passes, width) if arm == 'pkm_phase' else None
        self.memory = Memory(arm, width, keys, top)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 64)

    def forward(self, x, ablation='none'):
        token = x[:, 0]
        h = self.entity(token)
        if self.protocol == 'joint':
            h = h + self.relation(x[:, 1]) + self.relation2(x[:, 2])
        prev, mid = None, None
        trace = []
        for p in range(self.passes):
            phase = int(p >= max(1, self.passes // 2))
            rel = x[:, 1 + phase]
            q = h + self.relation(rel) if self.protocol == 'ordered' else h
            if self.phase is not None:
                q = q + self.phase.weight[p]
            update, ids, novel = self.memory(q, token, rel, prev, ablation)
            h = self.norm(h + update)
            trace.append((ids, novel))
            prev = ids
            if p + 1 == max(1, self.passes // 2):
                mid = self.output(h)
                if self.protocol == 'ordered':
                    token = mid.argmax(-1)
        return self.output(h), trace, mid


def run(arm, seed, width, keys, top, passes, steps, batch, protocol, aux):
    torch.manual_seed(seed)
    train, test = world(seed)
    sampler = torch.Generator().manual_seed(seed + 100000)
    model = Model(arm, width, keys, top, passes, protocol)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    coverage = set()
    t0, c0 = time.perf_counter(), time.process_time()
    for _ in range(steps):
        data = train[torch.randint(len(train), (batch,), generator=sampler)]
        opt.zero_grad(set_to_none=True)
        pred, trace, mid = model(data[:, :3])
        loss = nn.functional.cross_entropy(pred, data[:, 3])
        if aux:
            loss = loss + aux * nn.functional.cross_entropy(mid, data[:, 4])
        loss.backward()
        opt.step()
        for ids, _ in trace:
            if ids is not None:
                coverage.update(ids.detach().flatten().tolist())
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    model.eval()
    with torch.no_grad():
        pred, trace, mid = model(test[:, :3])
        single = train[train[:, 2] == 0]
        seen = train[train[:, 2] != 0]
        single_logits, _, _ = model(single[:, :3])
        seen_logits, _, _ = model(seen[:, :3])
        result = {'arm': arm, 'seed': seed, 'width': width, 'keys': keys, 'top': top,
                  'passes': passes, 'steps': steps, 'batch': batch, 'examples': steps * batch,
                  'protocol': protocol, 'aux': aux,
                  'single_accuracy': float((single_logits.argmax(-1) == single[:, 3]).float().mean()),
                  'seen_pair_accuracy': float((seen_logits.argmax(-1) == seen[:, 3]).float().mean()),
                  'test_mid_accuracy': float((mid.argmax(-1) == test[:, 4]).float().mean()),
                  'parameters': sum(p.numel() for p in model.parameters()), 'cpu_seconds': cpu,
                  'wall_seconds': wall, 'train_rows_touched': len(coverage), 'test_examples': len(test),
                  'train_loss_last_batch': float(loss),
                  'test_loss': float(nn.functional.cross_entropy(pred, test[:, 3])),
                  'test_accuracy': float((pred.argmax(-1) == test[:, 3]).float().mean())}
        if arm.startswith('pkm'):
            novel = [n.float().mean() for _, n in trace if n is not None]
            result['novel_fraction'] = float(torch.stack(novel).mean()) if novel else None
            if novel:
                for ab in ('novel', 'random'):
                    logits, _, _ = model(test[:, :3], ablation=ab)
                    result[ab + '_ablation_accuracy'] = float((logits.argmax(-1) == test[:, 3]).float().mean())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--keys', type=int, default=16)
    p.add_argument('--top', type=int, default=4)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--protocol', choices=['joint', 'ordered'], default='ordered')
    p.add_argument('--aux', type=float, default=1.0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.width < 2 or a.width % 2 or not 1 <= a.top <= a.keys or min(a.passes, a.steps, a.batch) < 1:
        p.error('invalid dimensions or training budget')
    if a.aux < 0 or (a.protocol == 'joint' and a.aux) or (a.protocol == 'ordered' and a.passes < 2):
        p.error('ordered requires at least two passes; auxiliary labels require ordered protocol')
    torch.set_num_threads(1)
    if a.out.exists():
        p.error('output already exists')
    rows = [run(arm, seed, a.width, a.keys, a.top, a.passes, a.steps, a.batch, a.protocol, a.aux)
            for seed in a.seeds for arm in a.arms]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump({'scope': 'synthetic development only', 'torch': torch.__version__, 'rows': rows}, f, indent=2)


if __name__ == '__main__':
    main()
