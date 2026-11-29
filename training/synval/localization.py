"""SYNVAL-02d: count-matched reset interventions on two public development families."""

import argparse
import copy
import hashlib
import json
import sys
import time
from itertools import product

import torch
from entrenchment import optimizer, score, train
from proxy import MOD, Model, split, tensors

FAMILIES = ("affine", "permutation")
ARMS = ("keep", "reset_r", "reset_z", "reset_n", "random_cell_gate", "random_model_gate",
        "head", "random_cell_head", "cell", "restart", "endpoint")
# A deliberately nonlinear family: cyclic shift, swap 0/1, inversion (zero fixed), multiplication.
PERMS = ((1, 2, 3, 4, 5, 6, 0), (1, 0, 2, 3, 4, 5, 6),
         (0, 1, 4, 5, 2, 3, 6), (0, 3, 6, 2, 5, 1, 4))


def nonlinear(x, op):
    if op == 0:
        return (x + 1) % MOD
    if op == 1:
        return 1 - x if x < 2 else x
    if op == 2:
        return pow(x, -1, MOD) if x else 0
    return 3 * x % MOD


def perm_tensors(groups):
    rows = []
    for g in groups:
        for x in range(MOD):
            y, oracle = x, tuple(range(MOD))
            trace = []
            for op in g:
                y = nonlinear(y, op)
                oracle = tuple(PERMS[op][v] for v in oracle)
                assert y == oracle[x]
                trace.append(y)
            rows.append((x, g, trace))
    x, ops, y = zip(*rows, strict=True)
    return torch.tensor(x), torch.tensor(ops), torch.tensor(y)


def datasets(family):
    if family == "affine":
        tr, te = split()
        encode = tensors
    else:
        groups = list(product(range(4), repeat=4))
        groups.sort(key=lambda g: hashlib.sha256(b"synval-permutation-v1" + bytes(g)).digest())
        tr, te = groups[:192], groups[192:]
        encode = perm_tensors
    assert not set(tr) & set(te)
    six = [(*g, a, b) for g in te for a, b in product(range(4), repeat=2)]
    eight = [(*g, *h) for g in te for h in sorted(
        te, key=lambda h: hashlib.sha256(bytes((*g, *h))).digest())[:16]]
    period = [g * 3 for g in te]
    assert len(set(six)) == len(set(eight)) == 1024
    return encode(tr), {"l4": encode(te), "l6": encode(six), "l8": encode(eight), "period12": encode(period)}


def reset_masks(model, arm, seed):
    params = dict(model.named_parameters())
    masks = {n: torch.zeros_like(p, dtype=torch.bool) for n, p in params.items()}
    gate = {"reset_r": 0, "reset_z": 1, "reset_n": 2}
    if arm in gate:
        i = gate[arm] * 32
        for n, m in masks.items():
            if n.startswith("cell."):
                m[i:i + 32] = True
    elif arm in ("head", "cell", "restart"):
        for n, m in masks.items():
            if arm == "restart" or n.startswith(arm + "."):
                m.fill_(True)
    elif arm.startswith("random_"):
        count = 231 if arm.endswith("head") else 1600
        names = [n for n in params if arm.startswith("random_model") or n.startswith("cell.")]
        total = sum(params[n].numel() for n in names)
        chosen = torch.zeros(total, dtype=torch.bool)
        gen = torch.Generator().manual_seed(seed + 7_000_000)
        chosen[torch.randperm(total, generator=gen)[:count]] = True
        offset = 0
        for n in names:
            size = params[n].numel()
            masks[n] = chosen[offset:offset + size].reshape_as(params[n])
            offset += size
    return masks


def intervention(model, initial, arm, seed):
    masks = reset_masks(model, arm, seed)
    start = dict(initial.named_parameters())
    count, changed, sq = 0, 0, 0.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            m = masks[name]
            previous = p.detach().clone()
            p[m] = start[name][m]
            assert torch.equal(p[~m], previous[~m]) and torch.equal(p[m], start[name][m])
            count += int(m.sum())
            changed += int((p != previous).sum())
            sq += float((p - previous).square().sum())
    target = {"keep": 0, "endpoint": 0, "reset_r": 1600, "reset_z": 1600, "reset_n": 1600,
              "random_cell_gate": 1600, "random_model_gate": 1600, "head": 231,
              "random_cell_head": 231, "cell": 4800, "restart": 5319}[arm]
    assert count == target and changed <= count
    return {"reset_count": count, "changed_count": changed, "reset_l2": sq ** 0.5}


def audit(rows, seeds, families, warmup, repair):
    expected = {(s, f, a, k) for s in seeds for f in families for a in ARMS for k in (repair // 2, repair)}
    expected |= {(s, f, "warmup", warmup) for s in seeds for f in families}
    keys = {(r["seed"], r["family"], r["arm"], r["steps"]) for r in rows}
    assert len(rows) == len(expected) and keys == expected
    for r in rows:
        n = 64 * r["steps"]
        assert r["symbols"] == 5 * n and r["visits"] == 4 * n
        assert r["labels"] == n * (1 if r["arm"] in ("warmup", "endpoint") else 4)
        for v in r["scores"].values():
            assert all(0 <= v[k] <= 1 for k in ("final", "all", "first")) and 0 <= v["brier"] <= 2
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=960)
    parser.add_argument("--repair", type=int, default=640)
    parser.add_argument("--family", choices=("all", *FAMILIES), default="all")
    args = parser.parse_args()
    if args.seeds < 1 or args.warmup < 1 or args.repair < 2 or args.repair % 2:
        parser.error("positive seeds and warmup; even repair budget >= 2")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    families = FAMILIES if args.family == "all" else (args.family,)
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    rows = []
    start = time.perf_counter()
    for family in families:
        data, sets = datasets(family)
        for seed in seeds:
            torch.manual_seed(seed)
            initial = Model()
            assert sum(p.numel() for p in initial.parameters()) == 5319
            warm = copy.deepcopy(initial)
            rr = train(warm, optimizer(warm), data, "endpoint", args.warmup, seed, (args.warmup,), sets)
            rows.extend({"seed": seed, "family": family, "arm": "warmup", **r} for r in rr)
            for arm in ARMS:
                model = copy.deepcopy(warm)
                reset = intervention(model, initial, arm, seed)
                rr = train(model, optimizer(model), data, "endpoint" if arm == "endpoint" else "full",
                           args.repair, seed + 20_000, (args.repair // 2, args.repair), sets)
                rows.extend({"seed": seed, "family": family, "arm": arm, **reset, **r} for r in rr)
            print(f"{family} seed={seed} complete", file=sys.stderr, flush=True)
    n = audit(rows, seeds, families, args.warmup, args.repair)
    print(json.dumps({"status": "public_dev_only", "torch": torch.__version__, "rows": rows,
                      "audited_rows": n, "seconds": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
