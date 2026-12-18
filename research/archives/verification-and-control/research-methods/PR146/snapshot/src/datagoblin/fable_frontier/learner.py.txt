"""CPU-only LSA-style attention ranker and architecture x recipe factorial."""

from __future__ import annotations

import hashlib
import math
import random
import re
import time
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from datagoblin.fable_master.packets import canonical, digest, write

from .contract import MAX_ACTION_TOKENS, MAX_ACTIONS, MAX_TOKENS, VOCAB, architecture, baseline, recipe, uniform
from .design import fixture, roster
from .work import FAMILIES, solve

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def encoded(text, *, position_sensitive=False):
    return [
        1
        + int.from_bytes(
            hashlib.blake2s((f"{i}:{t}" if position_sensitive else t).encode(), digest_size=4).digest(), "big"
        )
        % (VOCAB - 1)
        for i, t in enumerate(TOKEN.findall(text))
    ]


def semantic_key(family, p):
    return digest([family, {**p, "actions": sorted(p["actions"], key=canonical)}])


def make_data(seed):
    rows, _ = roster(seed)
    out = {"discovery": [], "dev": [], "holdout": []}
    seen = set()
    # Reserve held-out semantic identities first. A duplicate never migrates
    # into the training split; report the actual number remaining.
    for split in ("holdout", "dev", "discovery"):
        for row in rows:
            if row["split"] != split:
                continue
            p = fixture(row)
            key = semantic_key(row["family"], p)
            if key in seen:
                continue
            seen.add(key)
            out[split].append({"config": row, "public": p, "gold": solve(row["family"], p)})
    if any(not group for group in out.values()):
        raise ValueError("empty split after semantic deduplication")
    return out


def collate(rows):
    source = []
    actions = []
    good = []
    quality = []
    valid = []
    for row in rows:
        p, g = row["public"], row["gold"]
        src = encoded(
            canonical({"family": row["config"]["family"], "input": {k: v for k, v in p.items() if k != "actions"}})
        )
        acts = [encoded(canonical(a), position_sensitive=True) for a in p["actions"]]
        if (
            not src
            or len(src) > MAX_TOKENS
            or len(acts) > MAX_ACTIONS
            or any(not a or len(a) > MAX_ACTION_TOKENS for a in acts)
        ):
            raise ValueError("bounded public tensorization; no clipping")
        source.append(src)
        actions.append(acts)
        q = list(map(Fr, g["q"]))
        lo, hi = min(q), max(q)
        quality.append([float((v - lo) / (hi - lo)) if hi > lo else 1.0 for v in q])
        good.append([v == hi for v in q])
        valid.append(len(q))
    n = len(rows)
    length = max(map(len, source))
    a = max(valid)
    al = max(len(v) for group in actions for v in group)
    x = torch.zeros((n, length), dtype=torch.long)
    y = torch.zeros((n, a, al), dtype=torch.long)
    mask = torch.zeros((n, a), dtype=torch.bool)
    optimal = torch.zeros_like(mask)
    q = torch.zeros((n, a))
    for i in range(n):
        x[i, : len(source[i])] = torch.tensor(source[i])
        for j, v in enumerate(actions[i]):
            y[i, j, : len(v)] = torch.tensor(v)
        mask[i, : valid[i]] = True
        optimal[i, : valid[i]] = torch.tensor(good[i])
        q[i, : valid[i]] = torch.tensor(quality[i])
    return {"x": x, "actions": y, "valid": mask, "optimal": optimal, "q": q}


def take(data, ix):
    return {k: v[ix] for k, v in data.items()}


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.gate = nn.Linear(2 * d, d)

    def forward(self, z, context, mask, rho):
        a = self.attention(
            self.norm1(z), self.norm1(context), self.norm1(context), key_padding_mask=mask, need_weights=False
        )[0]
        u = z + a
        u = u + self.ff(self.norm2(u))
        if rho == "direct":
            return u
        if rho == "damped":
            return (z + u) * 0.5
        return z + self.gate(torch.cat((z, u), -1)).sigmoid() * (u - z)


class Ranker(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.spec = a
        costs = architecture(a)
        d = a["width"]
        self.embedding = nn.Embedding(VOCAB, d, padding_idx=0)
        self.position = nn.Embedding(MAX_TOKENS, d)
        self.initial = nn.Parameter(torch.zeros(2, d))
        self.blocks = nn.ModuleDict({m: Block(d) for m in a["Phi"]})
        self.head = nn.Linear(d, d)
        if sum(p.numel() for p in self.parameters()) != costs["parameters"]:
            raise AssertionError("parameter accounting mismatch")

    def forward(self, data):
        x = data["x"]
        tokens = data["actions"]
        b, length = x.shape
        src = self.embedding(x) + self.position(torch.arange(length))[None, :, :]
        candidates = self.embedding(tokens).sum(2) / (tokens != 0).sum(2, keepdim=True).clamp_min(1)
        regs = {
            "x": src,
            "h": self.initial[0].reshape(1, 1, -1).expand(b, -1, -1),
            "z": self.initial[1].reshape(1, 1, -1).expand(b, -1, -1),
        }
        masks = {"x": x == 0, "h": torch.zeros(b, 1, dtype=torch.bool), "z": torch.zeros(b, 1, dtype=torch.bool)}
        outputs = {}
        first = len(self.spec["w"]) - self.spec["g"]["last_k"]
        for i, visit in enumerate(self.spec["w"]):
            dst = visit["writes"]
            m = visit["module"]
            reads = sorted(visit["reads"])
            if i == first and first:
                regs["h"] = regs["h"].detach()
                regs["z"] = regs["z"].detach()
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= first):
                context = torch.cat([regs[r] for r in reads], dim=1)
                mask = torch.cat([masks[r] for r in reads], dim=1)
                regs[dst] = self.blocks[m](regs[dst], context, mask, self.spec["rho"][m])
                if i in self.spec["sigma"]:
                    query = self.head(regs[dst][:, 0])
                    outputs[i] = (query[:, None, :] * candidates).sum(-1) / math.sqrt(self.spec["width"])
        return outputs


def objective(model, d, r):
    out = model(d)
    last = len(model.spec["w"]) - 1
    scores = out[last]
    lp = F.log_softmax(scores.masked_fill(~d["valid"], -1e9), -1)
    main = -torch.logsumexp(lp.masked_fill(~d["optimal"], -1e9), -1).mean()
    weight = float(Fr(r["aux_weight"]))
    if weight:
        aux = [F.mse_loss(v[d["valid"]].sigmoid(), d["q"][d["valid"]]) for i, v in out.items() if i != last]
        if aux:
            main = main + weight * sum(aux) / len(aux)
    return main


def sample_order(rows, r, steps, batch, seed):
    recipe(r)
    rng = random.Random(seed)
    remaining = [r["repeat_cap"]] * len(rows)
    selected = []
    for step in range(steps):
        group = []
        for _ in range(batch):
            eligible = [
                i for i, c in enumerate(remaining) if c and r["family_weights"][rows[i]["config"]["family"]] > 0
            ]
            if r["order"] == "low_factor_first" and step < steps // 2 and eligible:
                threshold = min(sum(rows[i]["config"]["levels"]) for i in eligible) + 2
                eligible = [i for i in eligible if sum(rows[i]["config"]["levels"]) <= threshold]
            if not eligible:
                break
            i = rng.choices(eligible, weights=[r["family_weights"][rows[j]["config"]["family"]] for j in eligible])[0]
            group.append(i)
            remaining[i] -= 1
        if len(group) != batch:
            break
        selected.append(group)
    return selected


@torch.no_grad()
def evaluate(model, data, rows, batch):
    model.eval()
    hits = []
    for i in range(0, len(rows), batch):
        d = take(data, slice(i, i + batch))
        scores = model(d)[len(model.spec["w"]) - 1]
        pred = scores.masked_fill(~d["valid"], -1e9).argmax(-1)
        hits.extend(d["optimal"].gather(1, pred[:, None]).flatten().tolist())
    by = {}
    for family in FAMILIES:
        group = [int(hit) for hit, row in zip(hits, rows, strict=True) if row["config"]["family"] == family]
        if group:
            by[family] = {"count": len(group), "accuracy": sum(group) / len(group)}
    return {
        "accuracy": sum(hits) / len(hits),
        "macro_accuracy": sum(x["accuracy"] for x in by.values()) / len(by),
        "by_family": by,
        "root_results": [{"id": r["config"]["id"], "correct": hit} for r, hit in zip(rows, hits, strict=True)],
    }


def tournament(out, a, r, *, seed=20261129, steps=16, batch=8, seeds=(137, 163)):
    architecture(a)
    recipe(r)
    if not (1 <= steps <= 128 and 1 <= batch <= 16 and 1 <= len(seeds) <= 3 and len(set(seeds)) == len(seeds)):
        raise ValueError("bounded CPU experiment")
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = make_data(seed)
    data = {k: collate(v) for k, v in rows.items()}
    b = baseline(a)
    u = uniform(r)
    cells = {"AA": (a, r), "AB": (a, u), "BA": (b, r), "BB": (b, u)}
    protocol = {
        "seed": seed,
        "steps_requested": steps,
        "batch": batch,
        "seeds": list(seeds),
        "cells": cells,
        "split_counts": {k: len(v) for k, v in rows.items()},
        "split_hashes": {k: digest([x["config"]["id"] for x in v]) for k, v in rows.items()},
        "teacher_data_included": False,
        "scope": "small synthetic decision ranker; same allocated parameters and visits, not exact FLOP matching",
    }
    write(out / "protocol.json", protocol)
    records = []
    for s in seeds:
        proposed = sample_order(rows["discovery"], r, steps, batch, s)
        standard = sample_order(rows["discovery"], u, steps, batch, s)
        n = min(len(proposed), len(standard))
        if n == 0:
            raise ValueError("recipe permits no complete matched batch")
        torch.manual_seed(s)
        anchor = Ranker(b).state_dict()
        for name, (arch, rec) in cells.items():
            torch.manual_seed(s)
            model = Ranker(arch)
            model.load_state_dict(anchor)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            order = (proposed if name[1] == "A" else standard)[:n]
            start = time.perf_counter()
            keys = 0
            active_keys = 0
            model.train()
            for indices in order:
                d = take(data["discovery"], indices)
                loss = objective(model, d, rec)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite fit")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
                for i, v in enumerate(arch["w"]):
                    work = batch * (sum(z != "x" for z in v["reads"]) + (d["x"].shape[1] if "x" in v["reads"] else 0))
                    keys += work
                    if i >= len(arch["w"]) - arch["g"]["last_k"]:
                        active_keys += work
            record = {
                "cell": name,
                "seed": s,
                "updates": n,
                "parameters": architecture(arch)["parameters"],
                "example_visits": n * batch * len(arch["w"]),
                "gradient_example_visits": n * batch * arch["g"]["last_k"],
                "attention_key_slots": keys,
                "gradient_attention_key_slots": active_keys,
                "train_seconds": time.perf_counter() - start,
                "sample_order_sha256": digest(order),
                "family_presentations": dict(
                    Counter(rows["discovery"][i]["config"]["family"] for ix in order for i in ix)
                ),
                "dev": evaluate(model, data["dev"], rows["dev"], batch),
                "holdout": evaluate(model, data["holdout"], rows["holdout"], batch),
            }
            write(out / f"{name}-{s}.json", record)
            records.append(record)
    report = {"protocol_sha256": digest(protocol), "records": records, "teacher_data_included": False}
    write(out / "report.json", report)
    return report
