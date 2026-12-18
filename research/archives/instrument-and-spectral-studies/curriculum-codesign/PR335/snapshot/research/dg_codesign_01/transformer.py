"""DG-CODESIGN-01B: offline schedule-only causal transformer diagnostic."""
import argparse
import hashlib
import json
import random
import time

import torch
from torch import nn
from torch.nn import functional as F


def problem(rng, length=3):
    return (rng.randrange(3), rng.randrange(8), tuple(rng.randrange(8) for _ in range(length)))


def is_dev(p):
    return int(hashlib.sha256(repr(p).encode()).hexdigest(), 16) % 5 == 0


def sample(rng, n, split):
    rows = []
    while len(rows) < n:
        p = problem(rng, 4 if split == "transfer" else 3)
        if (split == "transfer" or is_dev(p) == (split == "dev")) and p not in rows:
            rows.append(p)
    return rows


def encode(p, instruction):
    family, state, ops = p
    prefix = [1, 3 + family, 16 + state]
    states = []
    for op in ops:
        state = ((state + op) % 8 if family == 0 else max(state, op) if family == 1
                 else min(7, max(0, state + op - 3)))
        states.append(16 + state)
    if instruction:
        return prefix + [8 + op for op in ops] + [6], states + [2]
    return [1, 7] + prefix[1:] + [x for pair in zip([8 + op for op in ops], states) for x in pair] + [2], []


def schedule(steps, arm):
    assert steps >= 12 and steps % 12 == 0
    plain, tail = steps * 2 // 3, steps // 12
    if arm == "A":
        return list(range(steps))
    early = steps * 5 // 12 if arm == "B" else 0
    order = list(range(early))
    for i in range(plain - early):
        order.append(early + i)
        lo = i * (steps - plain - tail) // (plain - early)
        hi = (i + 1) * (steps - plain - tail) // (plain - early)
        order.extend(range(plain + lo, plain + hi))
    return order + list(range(steps - tail, steps))


class Model(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.token = nn.Embedding(24, width)
        self.pos = nn.Embedding(16, width)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0,
                                           batch_first=True, norm_first=True)
        self.core = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 24))

    def forward(self, x):
        n = x.size(1)
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        z = self.token(x) + self.pos(torch.arange(n, device=x.device))
        return self.head(self.core(z, mask=mask, is_causal=True))


def batch(rows, instruction, device):
    parts = [encode(p, instruction) for p in rows]
    seq = torch.tensor([a + b for a, b in parts], device=device)
    mask = torch.ones_like(seq[:, 1:], dtype=torch.bool)
    if instruction:
        mask[:, :len(parts[0][0]) - 1] = False
    return seq[:, :-1], seq[:, 1:], mask


def loss(model, tensors, normalization):
    x, y, mask = tensors
    ce = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
    return (ce * mask).sum() / (mask.sum() if normalization == "supervised" else mask.numel())


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    prefix, answer = zip(*(encode(p, True) for p in rows))
    x = torch.tensor(prefix, device=device)
    y = torch.tensor(answer, device=device)
    for _ in range(y.shape[1]):
        x = torch.cat((x, model(x)[:, -1].argmax(-1, keepdim=True)), dim=1)
    pred = x[:, -y.shape[1]:]
    strict = (pred == y).all(1)
    by_family = [strict[torch.tensor([p[0] == f for p in rows], device=device)].float().mean().item()
                 for f in range(3)]
    return {"strict": strict.float().mean().item(), "macro_strict": sum(by_family) / 3,
            "family_strict": by_family, "terminal": (pred[:, -2] == y[:, -2]).float().mean().item(),
            "plain_ce": loss(model, batch(rows, False, device), "processed").item(),
            "response_ce": loss(model, batch(rows, True, device), "supervised").item()}


def run(args, root, arm, dev, transfer):
    torch.manual_seed(root)
    model = Model(args.width, args.layers).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=False, foreach=False)
    rng = random.Random(root)
    batches = [sample(rng, args.batch, "train") for _ in range(args.steps)]
    plain = args.steps * 2 // 3
    before = None
    started = time.perf_counter()
    for j, k in enumerate(schedule(args.steps, arm)):
        if j == args.steps - args.steps // 12:
            before = evaluate(model, dev, args.device)
        model.train()
        opt.zero_grad(set_to_none=True)
        value = loss(model, batch(batches[k], k >= plain, args.device), args.normalization)
        if not torch.isfinite(value):
            raise RuntimeError("nonfinite loss")
        value.backward()
        opt.step()
    return {"root": root, "arm": arm, "parameters": sum(p.numel() for p in model.parameters()),
            "processed": args.steps * args.batch * 10,
            "supervised": (plain * 10 + (args.steps - plain) * 4) * args.batch,
            "before_dev": before, "after_dev": evaluate(model, dev, args.device),
            "transfer": evaluate(model, transfer, args.device) if transfer else None,
            "seconds": time.perf_counter() - started}


def self_test():
    for steps in (12, 24, 96):
        for arm in "ABC":
            order = schedule(steps, arm)
            assert sorted(order) == list(range(steps))
            assert order[-steps // 12:] == list(range(steps - steps // 12, steps))
    rng = random.Random(7)
    tr, dev = sample(rng, 24, "train"), sample(rng, 24, "dev")
    assert not set(tr) & set(dev)
    assert all(not is_dev(p) for p in tr) and all(is_dev(p) for p in dev)
    x, y, mask = batch(tr, True, "cpu")
    assert x.shape == y.shape == mask.shape == (24, 10) and mask.sum() == 96
    assert batch(tr, False, "cpu")[2].sum() == 240
    assert encode((0, 7, (1, 2, 3)), True)[1] == [16, 18, 21, 2]
    assert encode((1, 2, (1, 7, 3)), True)[1] == [18, 23, 23, 2]
    assert encode((2, 0, (0, 7, 7)), True)[1] == [16, 20, 23, 2]
    model = Model(32, 1).eval()
    alt = x.clone()
    alt[:, 7:] = 0
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :7], model(alt)[:, :7], atol=1e-6)
    assert torch.isfinite(loss(model, (x, y, mask), "processed"))
    assert torch.allclose(loss(model, (x, y, mask), "processed") * 2.5,
                          loss(model, (x, y, mask), "supervised"))
    print("self_test PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--roots", type=int, nargs="+", default=[11, 23])
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--normalization", choices=("processed", "supervised"), default="processed")
    parser.add_argument("--transfer-seed", type=int)
    args = parser.parse_args()
    if (not 12 <= args.steps <= 12000 or args.steps % 12 or not 1 <= args.batch <= 32
            or not 4 <= args.width <= 512 or args.width % 4 or not 1 <= args.layers <= 12
            or not 1 <= len(args.roots) <= 12 or len(set(args.roots)) != len(args.roots)
            or not 0 < args.lr <= 0.01):
        parser.error("configuration outside bounded experiment")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.self_test:
        self_test()
        return
    dev = sample(random.Random(20261215), 96, "dev")
    transfer = (sample(random.Random(args.transfer_seed), 96, "transfer")
                if args.transfer_seed is not None else None)
    for root in args.roots:
        for arm in "ABC":
            print(json.dumps(run(args, root, arm, dev, transfer), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
