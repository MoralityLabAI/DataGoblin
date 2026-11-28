"""SYNVAL-01/02: frozen-student intermediate-label selection, public CPU proxy."""

import argparse
import json
import random
import time
from itertools import product

import torch
from torch import nn

from proxy import MOD, Model, split, tensors

ARMS = ("endpoint", "early", "middle", "late", "random", "hardest", "easiest", "full", "sham_middle")
STAGES = (("cold", 0, "full"), ("warm120", 120, "full"), ("warm480", 480, "full"),
          ("endpoint480", 480, "endpoint"))


def score(model, sets):
    result = {}
    with torch.no_grad():
        for name, (x, ops, y) in sets.items():
            pred = model(x, ops).argmax(-1)
            result[name] = float((pred[:, -1] == y[:, -1]).float().mean())
            result[name + "_all"] = float((pred == y).float().mean())
    return result


def train(model, data, arm, steps, seed, frozen_loss):
    x, ops, y = data
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = random.Random(seed)
    mask_rng = random.Random(seed + 1_000_000)
    nlabels = 1 if arm == "endpoint" else 4 if arm == "full" else 2
    for _ in range(steps):
        ids = rng.choices(range(len(x)), k=64)
        pred = model(x[ids], ops[ids])
        target = y[ids]
        if arm == "endpoint":
            pred, target = pred[:, 3:], target[:, 3:]
        elif arm != "full":
            if arm == "random":
                idx = torch.tensor([mask_rng.randrange(3) for _ in ids])
            elif arm in ("hardest", "easiest"):
                losses = frozen_loss[ids, :3]
                idx = losses.argmax(1) if arm == "hardest" else losses.argmin(1)
            else:
                slot = {"early": 0, "middle": 1, "late": 2, "sham_middle": 1}[arm]
                idx = torch.full((len(ids),), slot)
            row = torch.arange(len(ids))
            extra = target[row, idx]
            if arm == "sham_middle":
                extra = extra.roll(1)
            pred = torch.stack((pred[row, idx], pred[:, 3]), dim=1)
            target = torch.stack((extra, target[:, 3]), dim=1)
        loss = nn.functional.cross_entropy(pred.reshape(-1, MOD), target.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"examples": steps * 64, "input_symbols": steps * 64 * 5,
            "recurrent_visits": steps * 64 * 4, "labels": steps * 64 * nlabels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    if min(args.batches, args.seeds) < 1:
        parser.error("positive batches and seeds required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_groups, test_groups = split()
    data = tensors(train_groups)
    sets = {"heldout": tensors(test_groups),
            "shift": tensors([(*g, a, b) for g in test_groups for a, b in product(range(4), repeat=2)])}
    rows = []
    baselines = []
    start = time.perf_counter()
    for seed in range(args.seeds):
        for stage, warm_steps, warm_arm in STAGES:
            torch.manual_seed(seed)
            warm = Model()
            train(warm, data, warm_arm, warm_steps, seed, None)
            baselines.append({"seed": seed, "stage": stage, **score(warm, sets)})
            x, ops, y = data
            with torch.no_grad():
                losses = nn.functional.cross_entropy(warm(x, ops).reshape(-1, MOD), y.reshape(-1),
                                                     reduction="none").reshape_as(y)
            for arm in ARMS:
                nlabels = 1 if arm == "endpoint" else 4 if arm == "full" else 2
                for regime in ("context", "labels"):
                    steps = args.batches if regime == "context" else args.batches * 4 // nlabels
                    model = Model()
                    model.load_state_dict(warm.state_dict())
                    cost = train(model, data, arm, steps, seed + 10_000, losses)
                    rows.append({"seed": seed, "stage": stage, "arm": arm, "regime": regime,
                                 **cost, **score(model, sets)})
    print(json.dumps({"status": "public_dev_only", "torch": torch.__version__,
                      "train_roots": len(train_groups), "test_roots": len(test_groups),
                      "seconds": time.perf_counter() - start, "baselines": baselines, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
