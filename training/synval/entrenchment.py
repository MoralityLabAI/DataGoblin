"""SYNVAL-02c: repair scaling, partial resets and loss-normalization controls."""

import argparse
import copy
import hashlib
import json
import sys
import time
from itertools import product

import torch
from proxy import MOD, Model, split, tensors
from torch import nn

BATCH = 64
REPAIR = ("full_fresh", "full_carry", "head_reset", "cell_reset", "all_reset", "endpoint")
ORDER = ("down_mean", "up_mean", "down_fixed", "up_fixed")


def data_sets():
    tr, te = split()
    six = [(*g, a, b) for g in te for a, b in product(range(4), repeat=2)]
    eight = [(*g, *h) for g in te for h in sorted(
        te, key=lambda h: hashlib.sha256(bytes((*g, *h))).digest())[:16]]
    periodic = [g * 3 for g in product(range(4), repeat=4)]
    assert not set(tr) & set(te)
    assert len(set(six)) == len(set(eight)) == 1024
    return tensors(tr), {"l4": tensors(te), "l6": tensors(six), "l8": tensors(eight),
                         "period12": tensors(periodic)}


def score(model, sets):
    result = {}
    with torch.no_grad():
        for name, (x, ops, y) in sets.items():
            logits = model(x, ops)
            ok = logits.argmax(-1) == y
            p = logits[:, -1].softmax(-1)
            target = nn.functional.one_hot(y[:, -1], MOD)
            result[name] = {"final": float(ok[:, -1].float().mean()),
                            "all": float(ok.float().mean()), "first": float(ok[:, 0].float().mean()),
                            "brier": float(((p - target) ** 2).sum(-1).mean())}
    return result


def mask_for(arm, step, steps, gen):
    mask = torch.ones((BATCH, 4), dtype=torch.bool)
    if arm == "endpoint":
        mask[:, :3] = False
    elif arm in ORDER or arm == "uniform":
        mask[:, :3] = False
        if arm == "uniform":
            k = BATCH // 2
        else:
            j = steps - 1 - step if arm.startswith("down") else step
            if j < steps // 2:
                k = BATCH * (2 * j + 1) // (2 * steps)
            else:
                k = BATCH - BATCH * (2 * (steps - 1 - j) + 1) // (2 * steps)
        mask[torch.randperm(BATCH, generator=gen)[:k], :3] = True
    return mask


def train(model, opt, data, arm, steps, seed, marks=(), sets=None):
    gen = torch.Generator().manual_seed(seed)
    masks = torch.Generator().manual_seed(seed + 1_000_000)
    x, ops, y = data
    rows, labels = [], 0
    for j in range(steps):
        ids = torch.randint(len(x), (BATCH,), generator=gen)
        mask = mask_for(arm, j, steps, masks)
        pred = model(x[ids], ops[ids])
        loss = nn.functional.cross_entropy(pred[mask], y[ids][mask], reduction="sum")
        n = int(mask.sum())
        loss = loss / (BATCH * 2.5 if arm.endswith("fixed") else n)
        opt.zero_grad()
        loss.backward()
        opt.step()
        labels += n
        if j + 1 in marks:
            rows.append({"steps": j + 1, "labels": labels, "symbols": (j + 1) * BATCH * 5,
                         "visits": (j + 1) * BATCH * 4, "scores": score(model, sets)})
    return rows


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=0.003)


def audit(rows, seeds, marks, order_steps):
    expected = {(s, "repair", a, m) for s in seeds for a in REPAIR for m in marks}
    expected |= {(s, "order", a, order_steps) for s in seeds for a in ORDER}
    expected |= {(s, "warmup", a, 960) for s in seeds for a in ("endpoint", "full", "uniform")}
    actual = {(r["seed"], r["phase"], r["arm"], r["steps"]) for r in rows}
    assert expected == actual and len(rows) == len(expected)
    for r in rows:
        n = r["steps"] * BATCH
        expected_labels = n if r["arm"] == "endpoint" else 5 * n // 2 if (
            r["arm"] in ORDER or r["arm"] == "uniform") else 4 * n
        assert r["symbols"] == 5 * n and r["visits"] == 4 * n and r["labels"] == expected_labels
        for v in r["scores"].values():
            assert all(0 <= v[k] <= 1 for k in ("final", "all", "first")) and 0 <= v["brier"] <= 2
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--max-repair", type=int, default=1280)
    parser.add_argument("--order-steps", type=int, default=320)
    args = parser.parse_args()
    if args.seeds < 1 or args.max_repair < 8 or args.max_repair % 4 or args.order_steps % 2 or args.order_steps < 2:
        parser.error("positive seeds; max-repair divisible by four; positive even order-steps")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, sets = data_sets()
    marks = (args.max_repair // 4, args.max_repair // 2, args.max_repair)
    rows = []
    start = time.perf_counter()
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        initial = Model()
        endpoint = copy.deepcopy(initial)
        old_opt = optimizer(endpoint)
        train(endpoint, old_opt, data, "endpoint", 480, seed)
        for arm in ORDER:
            model = copy.deepcopy(endpoint)
            rr = train(model, optimizer(model), data, arm, args.order_steps, seed + 20_000,
                       (args.order_steps,), sets)
            rows.extend({"seed": seed, "phase": "order", "arm": arm, **r} for r in rr)
        endpoint = copy.deepcopy(initial)
        old_opt = optimizer(endpoint)
        rr = train(endpoint, old_opt, data, "endpoint", 960, seed, (960,), sets)
        rows.extend({"seed": seed, "phase": "warmup", "arm": "endpoint", **r} for r in rr)
        for arm in ("full", "uniform"):
            model = copy.deepcopy(initial)
            rr = train(model, optimizer(model), data, arm, 960, seed, (960,), sets)
            rows.extend({"seed": seed, "phase": "warmup", "arm": arm, **r} for r in rr)
        for arm in REPAIR:
            model = copy.deepcopy(initial if arm == "all_reset" else endpoint)
            if arm == "head_reset":
                model.head.load_state_dict(initial.head.state_dict())
            if arm == "cell_reset":
                model.cell.load_state_dict(initial.cell.state_dict())
            opt = optimizer(model)
            if arm == "full_carry":
                opt.load_state_dict(copy.deepcopy(old_opt.state_dict()))
            rr = train(model, opt, data, "endpoint" if arm == "endpoint" else "full",
                       args.max_repair, seed + 20_000, marks, sets)
            rows.extend({"seed": seed, "phase": "repair", "arm": arm, **r} for r in rr)
        print(f"seed {seed} complete", file=sys.stderr, flush=True)
    n = audit(rows, range(args.seeds), marks, args.order_steps)
    print(json.dumps({"status": "public_dev_only", "torch": torch.__version__, "rows": rows,
                      "audited_rows": n, "seconds": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
