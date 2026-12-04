"""DG-PKM-02: isolate product-address learning from value learning."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from Agonist.pkm01 import world

ARMS = ('direct', 'cold', 'factorized', 'route_aux', 'shuffled_aux')
TOPOLOGY = ('separable_aux', 'factor_aux', 'mlp_shuffled_aux')


class Hop(nn.Module):
    def __init__(self, arm, width=32, top=4, seed=0):
        super().__init__()
        self.arm, self.top = arm, top
        self.entities = nn.Embedding(64, width)
        self.relations = nn.Embedding(8, width)
        self.query = nn.Linear(2 * width, 2 * width)
        if arm == 'mlp_shuffled_aux':
            self.query = nn.Sequential(nn.Linear(2 * width, 4 * width), nn.GELU(), nn.Linear(4 * width, 2 * width))
        self.left = nn.Parameter(torch.randn(64, width) / width**0.5)
        self.right = nn.Parameter(torch.randn(8, width) / width**0.5)
        self.values = nn.Embedding(512, 64)
        permutation = torch.randperm(512, generator=torch.Generator().manual_seed(seed + 831))
        if arm == 'separable_aux':
            gen = torch.Generator().manual_seed(seed + 831)
            permutation = (torch.randperm(64, generator=gen)[:, None] * 8
                           + torch.randperm(8, generator=gen)[None, :]).flatten()
        self.register_buffer('permutation', permutation)

    def forward(self, x, r):
        target = x * 8 + r
        if self.arm in ('shuffled_aux', 'separable_aux', 'mlp_shuffled_aux'):
            target = self.permutation[target]
        if self.arm == 'direct':
            return self.values(target), None, target[:, None], target
        e, rel = self.entities(x), self.relations(r)
        if self.arm in ('factorized', 'factor_aux'):
            # Explicit product structure, trainable embeddings and key tables.
            q, s = e, rel
        else:
            q, s = self.query(torch.cat([e, rel], dim=-1)).chunk(2, dim=-1)
        left, right = q @ self.left.T, s @ self.right.T
        la, ia = left.topk(self.top)
        lb, ib = right.topk(self.top)
        score, ix = (la[:, :, None] + lb[:, None, :]).flatten(1).topk(self.top)
        ids = (ia[:, :, None] * 8 + ib[:, None, :]).flatten(1).gather(1, ix)
        logits = (self.values(ids) * score.softmax(-1)[:, :, None]).sum(1)
        routing = nn.functional.cross_entropy(left, target // 8) + nn.functional.cross_entropy(right, target % 8)
        return logits, routing, ids, target


def run(arm, seed, steps, batch, value_init):
    torch.manual_seed(seed)
    train, test = world(seed)
    # Every one-hop fact is available; no composed pair enters training.
    facts = train[train[:, 2] == 0][:, [0, 1, 4]]
    identity = torch.arange(64)
    facts = torch.cat([facts, torch.stack([identity, torch.zeros_like(identity), identity], dim=1)])
    sampler = torch.Generator().manual_seed(seed + 100000)
    model = Hop(arm, seed=seed)
    if value_init == 'zero':
        nn.init.zeros_(model.values.weight)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    touched = set()
    for _ in range(steps):
        x, r, y = facts[torch.randint(len(facts), (batch,), generator=sampler)].T
        opt.zero_grad(set_to_none=True)
        logits, routing, ids, _ = model(x, r)
        loss = nn.functional.cross_entropy(logits, y)
        if arm.endswith('_aux'):
            loss = loss + routing
        loss.backward()
        opt.step()
        touched.update(ids.detach().flatten().tolist())
    model.eval()
    with torch.no_grad():
        x, a, b, y, mid = test.T
        logits, _, ids, target = model(x, a)
        first = logits.argmax(-1)
        second, _, _, _ = model(first, b)
        oracle, _, _, _ = model(mid, b)
        fact, _, _, _ = model(facts[:, 0], facts[:, 1])
        def accuracy(pred, gold):
            return float((pred == gold).float().mean())

        return {'arm': arm, 'seed': seed, 'steps': steps, 'examples': steps * batch, 'value_init': value_init,
                'parameters': sum(p.numel() for p in model.parameters()), 'rows_touched': len(touched),
                'fact_accuracy': accuracy(fact.argmax(-1), facts[:, 2]),
                'first_accuracy': accuracy(first, mid), 'composition': accuracy(second.argmax(-1), y),
                'oracle_mid_accuracy': accuracy(oracle.argmax(-1), y),
                'canonical_address_hit': float((ids == target[:, None]).any(-1).float().mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', choices=ARMS + TOPOLOGY, default=list(ARMS))
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--value-init', choices=['normal', 'zero'], default='normal')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if min(a.steps, a.batch) < 1 or a.out.exists():
        p.error('invalid budget or existing output')
    torch.set_num_threads(1)
    rows = [run(arm, seed, a.steps, a.batch, a.value_init) for seed in a.seeds for arm in a.arms]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump({'scope': 'one-hop fact training; development composition', 'rows': rows}, f, indent=2)


if __name__ == '__main__':
    main()
