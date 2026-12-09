"""DG-META-02: small recurrent attention experiments and research-policy replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("residual", "damped", "input_skip", "prefix_kv", "shuffled_kv", "auxiliary")
TRAIN = ("add", "xor", "affine")
HOLDOUT = ("permutation",)
MOD = 8


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big")


def task(family, root):
    g = torch.Generator().manual_seed(root)
    s = torch.arange(MOD)[None, :]
    a = torch.arange(MOD)[:, None]
    if family == "add":
        return (s + a) % MOD
    if family == "xor":
        return s ^ a
    if family == "affine":
        return (s * (1 + 2 * (a % 4)) + a) % MOD
    if family == "permutation":
        return torch.stack([torch.randperm(MOD, generator=g) for _ in range(MOD)])
    raise ValueError(family)


def batch(table, length, size, g, device):
    ops = torch.randint(MOD, (size, length - 1), generator=g)
    state = torch.randint(MOD, (size,), generator=g)
    x = torch.cat((state[:, None] + MOD, ops), dim=1)
    labels = [state]
    for op in ops.T:
        state = table[op, state]
        labels.append(state)
    return x.to(device), torch.stack(labels, dim=1).to(device)


class LoopNet(nn.Module):
    def __init__(self, width, loops, arm):
        super().__init__()
        self.arm, self.loops = arm, loops
        self.emb = nn.Embedding(2 * MOD, width)
        self.pos = nn.Embedding(32, width)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, MOD))

    def forward(self, x, swap=False):
        _, n = x.shape
        initial = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        h = initial
        causal = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        strict = causal | torch.eye(n, device=x.device, dtype=torch.bool)
        logits = []
        for step in range(self.loops):
            if swap and step == 1:
                h = torch.cat((h.roll(1, 0)[:, :-1], h[:, -1:]), dim=1)
            old = h
            if step and self.arm in ("prefix_kv", "shuffled_kv"):
                h = initial
                history = old.roll(1, 0) if self.arm == "shuffled_kv" else old
                keys = torch.cat((self.norm(h), self.norm(history)), dim=1)
                mask = torch.cat((causal, strict), dim=1)
            else:
                keys, mask = self.norm(h), causal
            update, _ = self.attn(self.norm(h), keys, keys, attn_mask=mask, need_weights=False)
            scale = 0.5 if self.arm == "damped" else 1.0
            h = h + scale * update
            h = h + scale * self.ff(h)
            if self.arm == "input_skip":
                h = 0.75 * h + 0.25 * initial
            logits.append(self.read(h))
        return logits, h.detach().square().mean().sqrt()


def measure(model, table, length, seed, size, device, diagnose=False):
    model.eval()
    with torch.no_grad():
        x, y = batch(table, length, size, torch.Generator().manual_seed(seed), device)
        logs, norm = model(x)
        accuracy = (logs[-1][:, -1].argmax(-1) == y[:, -1]).float().mean().item()
        result = {"acc": accuracy}
        if diagnose:
            swapped, _ = model(x, swap=True)
            result.update(first=(logs[0][:, -1].argmax(-1) == y[:, -1]).float().mean().item(),
                          loss=F.cross_entropy(logs[-1][:, -1], y[:, -1]).item(), norm=norm.item(),
                          swap_drop=accuracy - (swapped[-1][:, -1].argmax(-1) == y[:, -1]).float().mean().item())
        return result


def fit(family, root, length, arm, cfg, deadline):
    device = cfg["device"]
    torch.manual_seed(seed_for(root, "weights"))
    model = LoopNet(cfg["width"], cfg["loops"], arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    table = task(family, root)
    g = torch.Generator().manual_seed(seed_for(root, "train"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(cfg["steps"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("campaign time budget")
        x, y = batch(table, length, cfg["batch"], g, device)
        logs, _ = model(x)
        loss = F.cross_entropy(logs[-1][:, -1], y[:, -1])
        if arm == "auxiliary":
            loss = loss + 0.5 * F.cross_entropy(logs[-1].flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if cfg.get("step_sleep", 0):
            time.sleep(cfg["step_sleep"])
    diag = measure(model, table, length, seed_for(root, "diag"), cfg["eval_size"], device, True)
    score = measure(model, table, length, seed_for(root, "score"), cfg["eval_size"], device)["acc"]
    long = measure(model, table, length + 4, seed_for(root, "long"), cfg["eval_size"], device)["acc"]
    return {"arm": arm, "diag": diag, "score": (score + long) / 2, "short": score, "long": long,
            "parameters": sum(p.numel() for p in model.parameters()), "seconds": time.monotonic() - start,
            "peak_cuda_reserved": torch.cuda.max_memory_reserved() if device == "cuda" else None,
            "updates": cfg["steps"], "train_tokens": cfg["steps"] * cfg["batch"] * length,
            "block_token_visits": cfg["steps"] * cfg["batch"] * length * cfg["loops"]}


def features(row, diagnostic):
    d = row["arms"]["residual"]["diag"]
    return [row["length"] / 16] + ([d["acc"], d["first"], d["loss"] / 4, d["norm"] / 8, d["swap_drop"]]
                                   if diagnostic else [])


def policy(row, train, mode, rng):
    # Only the selected diagnostic receipts may influence actions or final selection.
    # The scoring receipts are consulted separately by replay().
    observed = {"residual": row["arms"]["residual"]["diag"]["acc"]}
    actions = []
    for _ in range(2):
        remaining = [a for a in ARMS[1:] if a not in observed]
        if mode == "random":
            arm = rng.choice(remaining)
        elif mode == "fixed":
            arm = max(remaining, key=lambda a: sum(r["arms"][a]["diag"]["acc"] for r in train))
        elif mode == "heuristic":
            priority = ("auxiliary", "input_skip", "damped", "prefix_kv", "shuffled_kv")
            if row["arms"]["residual"]["diag"]["swap_drop"] > 0.1:
                priority = ("prefix_kv", "damped", "auxiliary", "input_skip", "shuffled_kv")
            arm = next(a for a in priority if a in remaining)
        else:
            adaptive = mode == "adaptive"
            diagnostic = mode in ("diag_static", "adaptive")
            x = features(row, diagnostic)

            def distance(r, x=x, diagnostic=diagnostic, adaptive=adaptive):
                delta = sum((a - b) ** 2 for a, b in zip(x, features(r, diagnostic), strict=True))
                if adaptive:
                    delta += sum((v - r["arms"][a]["diag"]["acc"]) ** 2 for a, v in observed.items())
                return delta

            neighbors = sorted(train, key=distance)[:8]
            incumbent = max(observed.values()) if adaptive else 0.0
            arm = max(remaining, key=lambda a: sum(max(0., r["arms"][a]["diag"]["acc"] - incumbent)
                                                    for r in neighbors))
        observed[arm] = row["arms"][arm]["diag"]["acc"]
        actions.append(arm)
    return max(observed, key=observed.get), actions


def replay(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("root-*.json"))]
    complete = [r for r in rows if set(r["arms"]) == set(ARMS)]
    train = [r for r in complete if r["split"] == "train"]
    dev = [r for r in complete if r["split"] == "dev"]
    report = {"promotion_authorized": False, "complete_train": len(train), "complete_dev": len(dev),
              "incomplete": len(rows) - len(complete), "panels": {}}
    if train and dev:
        for panel in ("in_family", "heldout_family"):
            group = [r for r in dev if (r["family"] in HOLDOUT) == (panel == "heldout_family")]
            results = {}
            for mode in ("random", "fixed", "heuristic", "static", "diag_static", "adaptive"):
                records = []
                for r in group:
                    selected, actions = policy(r, train, mode, random.Random(r["root"]))
                    score = r["arms"][selected]["score"]
                    ceiling = max(a["score"] for a in r["arms"].values())
                    records.append({"root": r["root"], "selected": selected, "actions": actions,
                                    "score": score, "regret": ceiling - score,
                                    "seconds": sum(r["arms"][a]["seconds"] for a in ["residual", *actions])})
                results[mode] = {"n": len(records), "mean_score": sum(r["score"] for r in records) / len(records)
                                 if records else None,
                                 "mean_regret": sum(r["regret"] for r in records) / len(records) if records else None,
                                 "mean_seconds": sum(r["seconds"] for r in records) / len(records) if records else None,
                                 "rows": records}
            report["panels"][panel] = results
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with (out / "train_sft.jsonl").open("w") as f:
        for r in train:
            base = {"residual": r["arms"]["residual"]["diag"]["acc"]}
            histories = [base] + [{**base, a: r["arms"][a]["diag"]["acc"]} for a in ARMS[1:]]
            for seen in histories:
                remaining = [a for a in ARMS if a not in seen]
                best = max(remaining, key=lambda a: r["arms"][a]["diag"]["acc"])
                observation = {"diagnostics": features(r, True), "observed": seen, "remaining": remaining,
                               "requests_left": 3 - len(seen)}
                instruction = ("Choose one untried loop design to maximize diagnostic accuracy within the budget. "
                               "Features: length/16, baseline accuracy, first-loop accuracy, loss/4, norm/8, "
                               "state-swap accuracy drop. Output JSON with key try. No promotion authority.")
                messages = [{"role": "system", "content": instruction},
                            {"role": "user", "content": json.dumps(observation)},
                            {"role": "assistant", "content": json.dumps({"try": best})}]
                f.write(json.dumps({"split": "train", "root": r["root"], "label_kind": "hindsight_diag_oracle",
                                    "messages": messages}) + "\n")
    return report


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--roots", type=int, default=8)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval-size", type=int, default=128)
    p.add_argument("--seconds", type=int, default=1800)
    p.add_argument("--step-sleep", type=float, default=0.0,
                   help="optional equal per-update cooling pause in seconds")
    p.add_argument("--train-seed", type=int, default=71)
    p.add_argument("--dev-seed", type=int, default=92)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.replay:
        print(json.dumps(replay(a.out)["complete_dev"]))
        return
    if not (1 <= a.roots <= 64 and 1 <= a.steps <= 1024 and a.width in (16, 32, 64, 96)
            and 2 <= a.loops <= 8 and 2 <= a.batch <= 64 and 2 <= a.eval_size <= 512
            and 1 <= a.seconds <= 28800 and 0 <= a.step_sleep <= 0.25 and a.train_seed != a.dev_seed):
        p.error("unsafe or invalid bounded configuration")
    torch.set_num_threads(2)
    if a.device == "cuda":
        if os.environ.get("DG_META_GPU_APPROVED") != "1" or not torch.cuda.is_available():
            p.error("operator-approved GPU lease and CUDA required")
        free, _ = torch.cuda.mem_get_info()
        if free < 2 * 1024**3:
            p.error("at least 2 GiB free VRAM required")
        torch.cuda.set_per_process_memory_fraction(0.55)
    a.out.mkdir(parents=True, exist_ok=False)
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "replay")}
    save(a.out / "manifest.json", {"config": cfg, "torch": torch.__version__, "promotion_authorized": False})
    deadline = time.monotonic() + a.seconds
    try:
        # Alternate splits and families so time-censored runs can still yield a pilot.
        for i in range(a.roots):
            for split, families, seed in (("train", TRAIN, a.train_seed), ("dev", (*TRAIN, *HOLDOUT), a.dev_seed)):
                for family in families:
                    root = seed_for(split, family, seed, i)
                    length = random.Random(root).choice((7, 11, 15))
                    row = {"split": split, "family": family, "root": root, "length": length, "arms": {}}
                    path = a.out / f"root-{split}-{family}-{i:03}.json"
                    for arm in ARMS:
                        row["arms"][arm] = fit(family, root, length, arm, cfg, deadline)
                        save(path, row)
    except (TimeoutError, FloatingPointError, RuntimeError) as exc:
        save(a.out / "stop.json", {"error": str(exc), "partial": True})
        replay(a.out)
        raise
    print(json.dumps({k: v for k, v in replay(a.out).items() if k != "panels"}))


if __name__ == "__main__":
    main()
