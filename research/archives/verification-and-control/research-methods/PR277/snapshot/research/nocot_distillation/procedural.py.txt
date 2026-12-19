"""Transfer pilot for typed state transport using only procedural supervision."""

import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MOD = 7
OUT = Path("capture")


def bank(seed, count, seen):
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        length = rng.choice((2, 3, 4, 6))
        start = rng.randrange(MOD)
        ops = [(rng.randrange(1, MOD), rng.randrange(MOD)) for _ in range(length)]
        key = hashlib.sha256(json.dumps([start, ops]).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        state, a, b = start, 1, 0
        trace = []
        for mul, add in ops:
            state = (mul * state + add) % MOD
            trace.append(state)
            a, b = (mul * a) % MOD, (mul * b + add) % MOD
            assert (a * start + b) % MOD == state
        rows.append(
            dict(
                root=key,
                start=start,
                ops=ops,
                terminal=state,
                states=trace,
                stop_at=length,
                verification="independent_affine_composition_mod7",
            )
        )
    return rows


def tensors(rows):
    lengths = torch.tensor([len(r["ops"]) for r in rows])
    ops = [[(a - 1) * MOD + b for a, b in r["ops"]] for r in rows]
    return (
        torch.tensor([r["start"] for r in rows]),
        torch.tensor([v + [0] * (6 - len(v)) for v in ops]),
        torch.tensor([r["states"] + [-100] * (6 - len(r["states"])) for r in rows]),
        lengths,
    )


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.transition = nn.Parameter(torch.randn(42, MOD, MOD) * 0.01)
        self.halt = nn.Linear(2, 1)

    def forward(self, start, ops, lengths, adaptive=False):
        state = F.one_hot(start, MOD).float()
        outputs, halts = [], []
        active = torch.arange(len(start))
        visits = torch.zeros_like(lengths)
        last = torch.zeros_like(state)
        for i in range(ops.size(1)):
            if len(active) == 0:
                break
            logits = torch.bmm(state[active, None, :], self.transition[ops[active, i]])[:, 0]
            state = state.index_copy(0, active, logits.softmax(-1))
            last = last.index_copy(0, active, logits)
            visits[active] += 1
            flags = torch.stack([i + 1 - lengths[active], torch.ones_like(active)], -1).float()
            halt = self.halt(flags).flatten()
            outputs.append(last)
            halts.append(halt)
            if adaptive:
                active = active[halt < 0]
        return torch.stack(outputs, 1), halts, visits


def main(seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    seen = set()
    train = bank(850201, 4096, seen)
    dev = bank(850202, 256, seen)
    paths = {}
    for name, rows in (("procedural-train.jsonl", train), ("development-roots.txt", dev)):
        content = "".join((json.dumps(r, sort_keys=True) if name.endswith("jsonl") else r["root"]) + "\n" for r in rows)
        (OUT / name).write_text(content)
        paths[name] = hashlib.sha256(content.encode()).hexdigest()
    tx = tensors(train)
    dx = tensors(dev)
    report = dict(seed=seed, teacher=None, bank_sha256=paths, rows=[])
    for recipe in ("terminal", "procedural_latent_halt"):
        torch.manual_seed(seed)
        model = Student()
        rng = torch.Generator().manual_seed(seed + 51)
        opt = torch.optim.Adam(model.parameters(), lr=0.035)
        for _ in range(1000):
            ids = torch.randint(len(train), (64,), generator=rng)
            start, ops, targets, lengths = (t[ids] for t in tx)
            out, stops, _ = model(start, ops, lengths)
            final = out[torch.arange(len(ids)), lengths - 1]
            loss = F.cross_entropy(final, targets[torch.arange(len(ids)), lengths - 1])
            if recipe == "procedural_latent_halt":
                loss = loss + F.cross_entropy(out.flatten(0, 1), targets.flatten())
                labels = torch.arange(6)[None, :] + 1 >= lengths[:, None]
                loss = loss + F.binary_cross_entropy_with_logits(torch.stack(stops, 1), labels.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(model.state_dict(), OUT / f"{recipe}.pt")
        with torch.no_grad():
            for mode in ("scheduled", "learned_halt") if recipe != "terminal" else ("scheduled",):
                start, ops, targets, lengths = dx
                out, _, visits = model(start, ops, lengths, adaptive=mode == "learned_halt")
                index = visits if mode == "learned_halt" else lengths
                pred = out[torch.arange(len(dev)), index - 1].argmax(-1)
                for i, r in enumerate(dev):
                    report["rows"].append(
                        dict(
                            recipe=recipe,
                            mode=mode,
                            root=r["root"],
                            target=r["terminal"],
                            prediction=int(pred[i]),
                            correct=int(pred[i]) == r["terminal"],
                            visits=int(visits[i]),
                            logical_length=int(lengths[i]),
                        )
                    )
    (OUT / "procedural.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(int(sys.argv[1]))
