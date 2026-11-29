"""DG-RSI-01: finite-kernel neural distillation proxy; CPU only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

N = 7
WIDTH = 48
ARMS = {"A_sft": 1, "B_vote": 1, "C_adjacent": 1, "D_power3": 1,
        "E_checked": 1, "F_checked_loop": 2, "G_adjacent_loop": 2}


def dataset():
    rows = torch.tensor(list(itertools.product(range(3), *[range(N)] * 4)))
    family, x, y, z, w = rows.T
    answer = torch.where(family == 0, torch.where(x >= 3, y, z),
                         torch.where(family == 1, torch.where(x % 3 == 0, y,
                                     torch.where(x % 3 == 1, z, w)),
                                     torch.where(y > z, w, x)))
    features = torch.cat((F.one_hot(family, 3), F.one_hot(rows[:, 1:], N).flatten(1)), 1).float()
    ood = (x == 6) & (y >= 4)
    rng = torch.Generator().manual_seed(20261130)

    def shuffle(ids):
        return ids[torch.randperm(len(ids), generator=rng)]

    ordinary = shuffle(torch.where(~ood)[0])
    splits = {"warm": ordinary[:768], "train": ordinary[768:1536],
              "test": ordinary[1536:1920], "ood": shuffle(torch.where(ood)[0])[:384]}
    assert len(torch.unique(torch.cat(list(splits.values())))) == sum(map(len, splits.values()))
    return features, answer, splits


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(3 + 4 * N + N + 1, WIDTH)
        self.loop = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, N)

    def forward(self, x, prior, depth=1):
        h = self.enc(torch.cat((x, F.one_hot(prior, N + 1).float()), 1)).tanh()
        for _ in range(depth):
            h = (h + self.loop(h).tanh()) * 0.5
        return self.out(h)


def fit(model, x, prior, target, depth, epochs, seed):
    rng = torch.Generator().manual_seed(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=rng).split(128):
            logp = model(x[ids], prior[ids], depth).log_softmax(-1)
            loss = -(target[ids] * logp).sum(-1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    return epochs * ((len(x) + 127) // 128)


@torch.no_grad()
def targets(model, x, y, seed):
    rng = torch.Generator().manual_seed(seed)
    prior = torch.arange(N + 1).repeat(len(x))
    xx = x.repeat_interleave(N + 1, 0)
    p = model(xx, prior).softmax(-1).reshape(-1, N + 1, N)
    k = p[:, :N]
    adjacent = p @ k
    power3 = adjacent @ k
    shape = adjacent.shape
    direct = p[:, N].repeat_interleave(N + 1, 0)
    votes = torch.multinomial(direct, 5, replacement=True, generator=rng)
    counts = F.one_hot(votes, N).sum(1)
    tie_noise = torch.rand(counts.shape, generator=rng) * 0.5
    vote = F.one_hot((counts + tie_noise).argmax(-1), N).float().reshape(shape)
    yy = y.repeat_interleave(N + 1)
    oracle = F.one_hot(yy, N).float().reshape(shape)
    proposals = torch.multinomial(adjacent.reshape(-1, N), 5, replacement=True, generator=rng)
    accepted = (proposals == yy[:, None]).any(1).reshape(-1, N + 1, 1)
    checked = torch.where(accepted, oracle, adjacent)
    out = dict(zip(ARMS, (oracle, vote, adjacent, power3, checked, checked, adjacent), strict=True))
    return xx, prior, {a: t.reshape(-1, N) for a, t in out.items()}, int(accepted.sum())


@torch.no_grad()
def evaluate(model, x, y, depth, seed):
    rng = torch.Generator().manual_seed(seed)
    prior = torch.full_like(y, N)
    greedy = float((model(x, prior, depth).argmax(-1) == y).float().mean())
    correct = []
    for _ in range(5):
        p = model(x, prior, depth).softmax(-1)
        u = torch.rand((len(y), 1), generator=rng)
        prior = (u > p.cumsum(-1)).sum(-1).clamp(max=N - 1)
        correct.append(prior == y)
    c = torch.stack(correct)
    repairs = int((~c[:-1] & c[1:]).sum())
    breaks = int((c[:-1] & ~c[1:]).sum())
    wrong = int((~c[:-1]).sum())
    right = int(c[:-1].sum())
    return {"greedy_first": greedy, "curve": c.float().mean(1).tolist(),
            "ever_correct_oracle": float(c.any(0).float().mean()), "repair": [repairs, wrong],
            "break": [breaks, right], "logical_passes_per_root": 5 * depth}


def run(seeds, epochs):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, splits = dataset()
    warm, train = splits["warm"], splits["train"]
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        start = time.process_time()
        base = Policy()
        rng = torch.Generator().manual_seed(seed + 1)
        prior = torch.randint(N + 1, (len(warm),), generator=rng)
        prior[torch.rand(len(warm), generator=rng) < 0.35] = N
        fit(base, x[warm], prior, F.one_hot(y[warm], N).float(), 1, 25, seed)
        xx, pp, ts, accepted = targets(base, x[train], y[train], seed + 2)
        result = {"seed": seed, "base": {}, "arms": {}, "accepted_train_rows": accepted}
        for split in ("test", "ood"):
            ids = splits[split]
            result["base"][split] = evaluate(base, x[ids], y[ids], 1, seed + 3)
        for arm, depth in ARMS.items():
            student = copy.deepcopy(base)
            tick = time.process_time()
            steps = fit(student, xx, pp, ts[arm], depth, epochs, seed + 4)
            row = {"steps": steps, "train_rows": len(xx) * epochs,
                   "train_loop_row_passes": len(xx) * epochs * depth,
                   "fit_cpu_seconds": time.process_time() - tick}
            for split in ("test", "ood"):
                ids = splits[split]
                row[split] = evaluate(student, x[ids], y[ids], depth, seed + 3)
            result["arms"][arm] = row
        result["cpu_seconds"] = time.process_time() - start
        rows.append(result)
    return {"schema": "dg-rsi-01.proxy.v1", "seeds": list(seeds), "epochs": epochs,
            "parameters": sum(p.numel() for p in Policy().parameters()),
            "splits": {k: {"count": len(v), "sha256": hashlib.sha256(v.numpy().tobytes()).hexdigest()}
                       for k, v in splits.items()},
            "teacher_forward_rows_per_seed": len(train) * (N + 1),
            "checked_proposals_per_seed": len(train) * (N + 1) * 5,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch_version": torch.__version__, "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53])
    args = parser.parse_args()
    if not 1 <= args.epochs <= 30 or not 1 <= len(args.seeds) <= 16 or len(set(args.seeds)) != len(args.seeds):
        parser.error("bounded epochs and distinct seeds required")
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(run(args.seeds, args.epochs), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
