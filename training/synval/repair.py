"""SYNVAL-02b: exact-budget trace repair on public procedural development roots."""

import argparse
import hashlib
import json
import sys
import time
from itertools import product

import torch
from proxy import MOD, Model, split, tensors
from torch import nn

BATCH = 64
MIX = ("front", "back", "ramp_up", "ramp_down", "uniform", "spread", "sham")
ARMS = (*MIX, "endpoint_context", "full_context", "endpoint_labels", "full_labels")


def steps_for(arm, steps):
    if arm == "endpoint_labels":
        return steps * 5 // 2
    if arm == "full_labels":
        return steps * 5 // 8
    return steps


def mask_for(arm, step, steps, gen):
    mask = torch.zeros((BATCH, 4), dtype=torch.bool)
    mask[:, 3] = True
    if arm.startswith("endpoint"):
        return mask
    if arm.startswith("full"):
        return torch.ones_like(mask)
    perm = torch.randperm(BATCH, generator=gen)
    if arm == "spread":
        # 32 rows have one prefix label, 32 have two; randomized positions.
        cols = torch.rand((BATCH, 3), generator=gen).argsort(dim=1)
        mask[perm, cols[:, 0]] = True
        mask[perm[:32], cols[:32, 1]] = True
        return mask
    if arm == "front":
        k = BATCH if step < steps // 2 else 0
    elif arm == "back":
        k = 0 if step < steps // 2 else BATCH
    elif arm in ("ramp_up", "ramp_down"):
        j = step if arm == "ramp_up" else steps - 1 - step
        # Integer rounding symmetric about the midpoint; exact total quota.
        k = (BATCH * (2 * j + 1)) // (2 * steps)
        if j >= steps // 2:
            k = BATCH - (BATCH * (2 * (steps - 1 - j) + 1)) // (2 * steps)
    else:
        k = BATCH // 2
    mask[perm[:k], :3] = True
    return mask


def train(model, data, arm, steps, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed)
    mask_gen = torch.Generator().manual_seed(seed + 1_000_000)
    x, ops, y = data
    labels = 0
    for j in range(steps):
        ids = torch.randint(len(x), (BATCH,), generator=gen)
        mask = mask_for(arm, j, steps, mask_gen)
        target = y[ids].clone()
        if arm == "sham":
            target[:, :3] = target[:, :3].roll(1, dims=0)
        pred = model(x[ids], ops[ids])
        loss = nn.functional.cross_entropy(pred[mask], target[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        labels += int(mask.sum())
    examples = steps * BATCH
    return {"steps": steps, "examples": examples, "labels": labels,
            "input_symbols": 5 * examples, "visits": 4 * examples}


def datasets():
    tr, te = split()
    six = [(*g, a, b) for g in te for a, b in product(range(4), repeat=2)]
    # Compose two held-out skeletons, balanced count per first skeleton.
    eight = [(*g, *h) for g in te for h in sorted(
        te, key=lambda h: hashlib.sha256(bytes((*g, *h))).digest())[:16]]
    assert len(set(six)) == len(set(eight)) == 1024
    return tensors(tr), {"l4": tensors(te), "l6": tensors(six), "l8": tensors(eight)}


def score(model, sets):
    out = {}
    with torch.no_grad():
        for name, (x, ops, y) in sets.items():
            logits = model(x, ops)
            correct = logits.argmax(-1) == y
            p = logits.softmax(-1)
            target = nn.functional.one_hot(y[:, -1], MOD)
            out[name] = {"final": float(correct[:, -1].float().mean()),
                         "first": float(correct[:, 0].float().mean()),
                         "all": float(correct.float().mean()),
                         "brier": float(((p[:, -1] - target) ** 2).sum(-1).mean())}
    return out


def audit(rows, baselines, steps, cases):
    want = {(seed, warm, arm) for seed, warm in cases for arm in ARMS}
    got = {(r["seed"], r["warm"], r["arm"]) for r in rows}
    assert got == want and len(rows) == len(want)
    assert {(r["seed"], r["warm"]) for r in baselines} == set(cases)
    assert len(baselines) == len(cases)
    for r in rows:
        arm = r["arm"]
        n = steps_for(arm, steps) * BATCH
        labels = n if arm.startswith("endpoint") else 4 * n if arm.startswith("full") else 5 * n // 2
        assert r["steps"] == n // BATCH and r["examples"] == n
        assert r["labels"] == labels and r["input_symbols"] == 5 * n and r["visits"] == 4 * n
        if arm in MIX or arm.endswith("_labels"):
            assert r["labels"] == steps * BATCH * 5 // 2
    for r in (*rows, *baselines):
        for m in r["scores"].values():
            assert all(0 <= m[k] <= 1 for k in ("final", "first", "all"))
            assert 0 <= m["brier"] <= 2
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--replication-seeds", type=int, default=4)
    parser.add_argument("--warmups", type=int, nargs="+", default=[240, 480, 960])
    args = parser.parse_args()
    if args.steps < 8 or args.steps % 8 or args.seeds < 1 or args.replication_seeds < 0:
        parser.error("steps must be a positive multiple of 8; positive discovery seeds")
    if min(args.warmups) < 1 or len(set(args.warmups)) != len(args.warmups):
        parser.error("unique positive warmup lengths required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, sets = datasets()
    cases = [(s, w) for s in range(args.seeds) for w in args.warmups]
    cases += [(10_000 + s, 480) for s in range(args.replication_seeds)]
    rows, baselines = [], []
    start = time.perf_counter()
    for seed, warm in cases:
        torch.manual_seed(seed)
        model = Model()
        train(model, data, "endpoint_context", warm, seed)
        baselines.append({"seed": seed, "warm": warm, "scores": score(model, sets)})
        for arm in ARMS:
            branch = Model()
            branch.load_state_dict(model.state_dict())
            cost = train(branch, data, arm, steps_for(arm, args.steps), seed + 20_000)
            rows.append({"seed": seed, "warm": warm, "arm": arm, **cost, "scores": score(branch, sets)})
        print(f"case seed={seed} warm={warm} complete", file=sys.stderr, flush=True)
    n = audit(rows, baselines, args.steps, cases)
    print(json.dumps({"status": "public_dev_only", "torch": torch.__version__, "audited_rows": n,
                      "seconds": time.perf_counter() - start, "baselines": baselines, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
