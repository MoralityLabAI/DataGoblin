"""SYNVAL-00: public CPU state-supervision proxy (not Aleph training)."""

import argparse
import hashlib
import json
import random
import time
from itertools import product

import torch
from torch import nn

MOD = 7
ARMS = {"endpoint": (3,), "compact": (1, 3), "full": (0, 1, 2, 3),
        "sham": (0, 1, 2, 3)}


def states(x, ops):
    out = []
    for op in ops:
        if op < 2:
            x = (x + op + 1) % MOD
        else:
            x = (x * op) % MOD
        out.append(x)
    return out


def verify(x, ops, trace):
    # Independent affine composition oracle, including every prefix.
    a, b = 1, 0
    expected = []
    for op in ops:
        m, c = ((1, op + 1) if op < 2 else (op, 0))
        a, b = (m * a) % MOD, (m * b + c) % MOD
        expected.append((a * x + b) % MOD)
    return trace == expected


def split():
    groups = list(product(range(4), repeat=4))
    groups.sort(key=lambda g: hashlib.sha256(bytes(g)).digest())
    train, test = groups[:192], groups[192:]
    assert not set(train) & set(test)
    return train, test


def tensors(groups):
    rows = [(x, g, states(x, g)) for g in groups for x in range(MOD)]
    assert all(verify(*row) for row in rows)
    x, ops, y = zip(*rows, strict=True)
    return torch.tensor(x), torch.tensor(ops), torch.tensor(y)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Embedding(MOD, 32)
        self.op = nn.Embedding(4, 16)
        self.cell = nn.GRUCell(16, 32)
        self.head = nn.Linear(32, MOD)

    def forward(self, x, ops):
        h = self.initial(x)
        outputs = []
        for op in ops.unbind(1):
            h = self.cell(self.op(op), h)
            outputs.append(self.head(h))
        return torch.stack(outputs, dim=1)


def run(arm, seed, batches, regime, train, test, shift):
    torch.manual_seed(seed)
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = random.Random(seed)
    visits = ARMS[arm]
    steps = batches if regime == "matched_context" else batches * 4 // len(visits)
    x, ops, y = train
    count = 0
    start = time.perf_counter()
    for _ in range(steps):
        ids = rng.choices(range(len(x)), k=64)
        target = y[ids][:, visits].clone()
        if arm == "sham":
            # Intermediate labels rotate across batch; endpoint remains correct.
            target[:, :-1] = target[:, :-1].roll(1, dims=0)
        pred = model(x[ids], ops[ids])[:, visits]
        loss = nn.functional.cross_entropy(pred.reshape(-1, MOD), target.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        count += len(ids)
    elapsed = time.perf_counter() - start
    scores = {}
    with torch.no_grad():
        for name, (xx, oo, yy) in [("heldout_skeleton", test), ("length6", shift)]:
            pred = model(xx, oo).argmax(-1)
            scores[name] = float((pred[:, -1] == yy[:, -1]).float().mean())
            scores[name + "_all_states"] = float((pred == yy).float().mean())
    return {"arm": arm, "seed": seed, "regime": regime, "examples": count,
            "input_symbols": 5 * count, "supervised_labels": len(visits) * count,
            "recurrent_visits": 4 * count, "seconds": elapsed, **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=120)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.batches < 1 or args.seeds < 1:
        parser.error("positive batches and seeds required")
    torch.set_num_threads(1)
    tr, te = split()
    train, test = tensors(tr), tensors(te)
    shift = tensors([(*g, a, b) for g in te for a, b in product(range(4), repeat=2)])
    rows = [run(arm, seed, args.batches, regime, train, test, shift)
            for regime in ("matched_context", "matched_labels")
            for seed in range(args.seeds) for arm in ARMS]
    print(json.dumps({"status": "public_dev_proxy_only", "train_roots": len(tr),
                      "test_roots": len(te), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
