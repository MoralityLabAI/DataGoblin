"""SYNVAL-03: public development-family trace allocation."""

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from itertools import product

import numpy as np
import torch
from torch import nn

MOD = 7
BATCH = 64
# First two families in each block calibrate, last two assess.
SPECS = (
    ("additive", ((1, 1), (1, 2), (1, 3), (1, 4))),
    ("affine_original", ((1, 1), (1, 2), (2, 0), (3, 0))),
    ("multiplicative", ((2, 0), (3, 0), (4, 0), (5, 0))),
    ("affine_mixed", ((2, 1), (3, 2), (4, 3), (6, 4))),
    ("swap_cycle", ("shift", "swap", "inv", "mul3")),
    ("random_perm_a", (101, 102, 103, 104)),
    ("dihedral", ("shift", "reverse", "shift2", "reflect2")),
    ("random_perm_b", (201, 202, 203, 204)),
    ("clamp", ("inc", "dec", "halve", "doublecap")),
    ("reset_mix", ("shift", "mul3", "zero", "one")),
    ("fold", ("square", "halve", "reverse", "shift2")),
    ("random_maps", (301, 302, 303, 304)),
    ("conjugate_affine", ((1, 1), (1, 2), (2, 0), (3, 0))),
    ("conditional", ("evenstep", "oddstep", "swap", "square")),
    ("conjugate_add", ((1, 1), (1, 2), (1, 3), (1, 4))),
    ("mixed_maps", ("shift", "inv", "halve", "evenstep")),
)
ARMS = ("endpoint", "full", "uniform", "restart")


def maps_for(spec):
    name, rules = spec
    maps = []
    for rule in rules:
        if isinstance(rule, tuple):
            a, b = rule
            m = [(a * x + b) % MOD for x in range(MOD)]
        elif isinstance(rule, int):
            rng = random.Random(rule)
            m = list(range(MOD))
            if name.startswith("random_perm"):
                rng.shuffle(m)
            else:
                m = [rng.randrange(MOD) for _ in m]
        else:
            m = [{"shift": (x + 1) % MOD, "shift2": (x + 2) % MOD,
                  "swap": 1 - x if x < 2 else x, "inv": pow(x, -1, MOD) if x else 0,
                  "mul3": 3 * x % MOD, "reverse": (-x) % MOD, "reflect2": (2 - x) % MOD,
                  "inc": min(6, x + 1), "dec": max(0, x - 1), "halve": x // 2,
                  "doublecap": min(6, 2 * x), "zero": 0, "one": 1, "square": x * x % MOD,
                  "evenstep": (x + 1) % MOD if x % 2 == 0 else x,
                  "oddstep": (x + 2) % MOD if x % 2 else x}[rule] for x in range(MOD)]
        if name.startswith("conjugate"):
            p = [3, 0, 5, 1, 6, 2, 4]
            m = [p[m[p.index(x)]] for x in range(MOD)]
        maps.append(m)
    return np.asarray(maps, dtype=np.int64)


def encode(groups, maps):
    rows = []
    for g in groups:
        composition = np.arange(MOD)
        oracle = []
        for op in g:
            composition = maps[op, composition]
            oracle.append(composition.copy())
        for x in range(MOD):
            y, trace = x, []
            for op in g:
                y = int(maps[op, y])
                trace.append(y)
            assert trace == [int(v[x]) for v in oracle]
            rows.append((x, g, trace))
    x, op, y = zip(*rows, strict=True)
    return torch.tensor(x), torch.tensor(op), torch.tensor(y)


def datasets(spec):
    maps = maps_for(spec)
    groups = sorted(product(range(4), repeat=4), key=lambda g: hashlib.sha256(bytes(g)).digest())
    tr, screen, test = groups[:192], groups[192:224], groups[224:]
    assert not (set(tr) & set(screen) or set(tr) & set(test) or set(screen) & set(test))

    def make(roots):
        return {"l4": encode(roots, maps), "l8": encode([a + b for a in roots for b in roots], maps)}

    return encode(tr, maps), make(screen), make(test)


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


def score(model, sets):
    out = {}
    with torch.no_grad():
        for name, (x, ops, y) in sets.items():
            logits = model(x, ops)
            ok = logits.argmax(-1) == y
            probs = logits[:, -1].softmax(-1)
            target = nn.functional.one_hot(y[:, -1], MOD)
            out[name] = {"final": float(ok[:, -1].float().mean()), "first": float(ok[:, 0].float().mean()),
                         "brier": float(((probs - target) ** 2).sum(-1).mean())}
    return out


def train(model, data, arm, steps, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed)
    mg = torch.Generator().manual_seed(seed + 1_000_000)
    x, ops, y = data
    labels = 0
    for _ in range(steps):
        ids = torch.randint(len(x), (BATCH,), generator=gen)
        mask = torch.ones((BATCH, 4), dtype=torch.bool)
        if arm == "endpoint":
            mask[:, :3] = False
        elif arm == "uniform":
            mask[torch.randperm(BATCH, generator=mg)[:32], :3] = False
        logits = model(x[ids], ops[ids])
        loss = nn.functional.cross_entropy(logits[mask], y[ids][mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        labels += int(mask.sum())
    n = BATCH * steps
    assert labels == n * (1 if arm == "endpoint" else 2.5 if arm == "uniform" else 4)
    return {"labels": labels, "symbols": n * 5, "visits": n * 4}


def run(indices, seeds, warmup, repair):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for i in indices:
        spec = SPECS[i]
        data, screen, test = datasets(spec)
        for seed in seeds:
            torch.manual_seed(seed)
            initial = Model()
            model = copy.deepcopy(initial)
            train(model, data, "endpoint", warmup, seed)
            pilot = score(model, screen)
            baseline = score(model, test)
            for arm in ARMS:
                branch = copy.deepcopy(initial if arm == "restart" else model)
                cost = train(branch, data, "full" if arm == "restart" else arm, repair, seed + 20_000)
                rows.append({"i": i, "family": spec[0], "seed": seed, "arm": arm,
                             "pilot": pilot, "baseline": baseline, "test": score(branch, test), **cost})
        print(f"family {i} {spec[0]} completed", flush=True, file=sys.stderr)
    return rows


def summarize(rows, seeds, repair):
    expected = set(product(range(len(SPECS)), seeds, ARMS))
    assert len(rows) == len(expected) and {(r["i"], r["seed"], r["arm"]) for r in rows} == expected
    n = BATCH * repair
    for r in rows:
        assert r["symbols"] == n * 5 and r["visits"] == n * 4
        assert r["labels"] == n * (1 if r["arm"] == "endpoint" else 2.5 if r["arm"] == "uniform" else 4)
    means = []
    for i, spec in enumerate(SPECS):
        subset = [r for r in rows if r["i"] == i]

        def avg(subset, arm, where, length, metric):
            return float(np.mean([r[where][length][metric] for r in subset if r["arm"] == arm]))

        p4 = avg(subset, "endpoint", "pilot", "l4", "final")
        p8 = avg(subset, "endpoint", "pilot", "l8", "final")
        first = avg(subset, "endpoint", "pilot", "l4", "first")
        brier = avg(subset, "endpoint", "pilot", "l8", "brier")
        final = {a: avg(subset, a, "test", "l8", "final") for a in ARMS}
        means.append({"i": i, "name": spec[0], "split": "calibrate" if i % 4 < 2 else "assess",
                      "p4": p4, "p8": p8, "gap": p4 - p8, "first": first, "brier": brier,
                      "baseline": avg(subset, "endpoint", "baseline", "l8", "final"), **final,
                      "gain": final["full"] - final["endpoint"], "debt_proxy": final["restart"] - final["full"]})
    dev = [m for m in means if m["split"] == "calibrate"]
    test = [m for m in means if m["split"] == "assess"]
    keys = ("p4", "p8", "first", "brier")
    x = np.asarray([[m[k] for k in keys] for m in dev])
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    x = (x - center) / scale
    y = np.asarray([m["gain"] for m in dev])
    coef = np.linalg.solve(x.T @ x + 4 * np.eye(len(keys)), x.T @ (y - y.mean()))
    for m in means:
        m["ridge"] = float(y.mean() + ((np.asarray([m[k] for k in keys]) - center) / scale) @ coef)
    policies = {}
    for key, fn in (("gap", lambda m: m["gap"]), ("low_l8", lambda m: -m["p8"]),
                    ("ridge", lambda m: m["ridge"]), ("oracle", lambda m: m["gain"])):
        selected = sorted(test, key=lambda m: (-fn(m), m["i"]))[:4]
        chosen = {m["i"] for m in selected}
        policies[key] = {"selected": [m["name"] for m in selected],
                         "accuracy": float(np.mean([m["full"] if m["i"] in chosen else m["endpoint"] for m in test]))}
    policies["uniform"] = {"accuracy": float(np.mean([m["uniform"] for m in test]))}
    policies["random_expected"] = {"accuracy": float(np.mean([(m["full"] + m["endpoint"]) / 2 for m in test]))}
    policies["endpoint_all"] = {"accuracy": float(np.mean([m["endpoint"] for m in test]))}
    policies["full_all"] = {"accuracy": float(np.mean([m["full"] for m in test]))}
    correlations = {}
    for k in ("gap", "p8", "ridge"):
        correlations[k] = {v: float(np.corrcoef([m[k] for m in test], [m[v] for m in test])[0, 1])
                           for v in ("gain", "debt_proxy")}
    return {"families": means, "policies": policies, "correlations": correlations, "audited_rows": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="*", default=list(range(len(SPECS))))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=480)
    parser.add_argument("--repair", type=int, default=320)
    parser.add_argument("--combine", nargs="+")
    args = parser.parse_args()
    assert min(args.seeds, args.warmup, args.repair) > 0
    start = time.perf_counter()
    if args.combine:
        rows = []
        for path in args.combine:
            with open(path, encoding="utf-8") as handle:
                rows.extend(json.load(handle)["rows"])
    else:
        rows = run(args.indices, range(args.seeds), args.warmup, args.repair)
    report = {"rows": rows, "seconds": time.perf_counter() - start}
    if args.combine or set(args.indices) == set(range(len(SPECS))):
        report.update(summarize(rows, range(args.seeds), args.repair))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
