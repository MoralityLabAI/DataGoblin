"""FG-X5.8: trained target with a delayed binary cue and long common context.

A fresh request contains the visible cue and eleven common tokens, but
no answer tokens. The target's first known token completes the common
run; the next token distinguishes the two modes. Local 1..4 context is
identical and prompt lookup with order <=8 has no answer to copy yet.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import torch
from torch.nn import functional as F

from .engine import AlephCPU, rms, rotary_table, schedule

COMMON = tuple(range(8, 20))
CUES = (30, 31)
ANSWER_LEN = 8
UPDATES = 300


def answer(bit):
    return [40+2*j+bit for j in range(ANSWER_LEN)]


def continuation(bit, steps):
    pattern = [COMMON[-1], *answer(bit), *COMMON[:-1]]
    return [pattern[i % len(pattern)] for i in range(steps)]


def make_prompt(bit, nuisance):
    return [*nuisance, CUES[bit], *COMMON[:-1]]


def panel():
    rows, seen = [], set()
    for split, seed, n in (("fit", 701, 24), ("cal", 809, 16), ("test", 937, 24)):
        rng = random.Random(seed)
        for i in range(n):
            bit = i % 2
            n_noise = (4, 8, 12)[(i//2) % 3]
            while True:
                nuisance = [rng.randrange(64, 128) for _ in range(n_noise)]
                prompt = make_prompt(bit, nuisance)
                if tuple(prompt) not in seen:
                    seen.add(tuple(prompt))
                    break
            rows.append({
                "root": f"carry-{split}-{i}", "split": split, "family": "delayed_cue",
                "bit": bit, "ids": prompt, "length": len(prompt),
            })
    return rows


def train(cfg):
    """Actual 24-visit target, independently sampled nuisance prefixes."""
    torch.manual_seed(29118)
    rng = random.Random(92118)
    net = AlephCPU(cfg)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    losses = []
    for _ in range(UPDATES):
        # Both modes have equal representation within each minibatch.
        n_noise = rng.choice((4, 8, 12))
        batch = [
            [*make_prompt(i % 2, [rng.randrange(64, 128) for _ in range(n_noise)]),
             *continuation(i % 2, 24)]
            for i in range(8)
        ]
        ids = torch.tensor(batch, dtype=torch.long)
        inp = ids[:, :-1]
        x = net.embed(inp).float()
        table = rotary_table(cfg.width//cfg.heads, 0, inp.shape[1])
        for block in schedule(2, 1):
            x = net.blocks[block](x, 0, table)
        logits = F.linear(rms(x, net.norm), net.embed.weight)
        per = F.cross_entropy(
            logits.reshape(-1, cfg.vocab), ids[:, 1:].reshape(-1), reduction="none",
        ).reshape_as(inp)
        weights = torch.zeros_like(per)
        weights[:, n_noise:] = 1
        # Upweight the delayed branch decision without changing the target law.
        weights[:, n_noise+len(COMMON)] = 6
        loss = (per*weights).sum()/weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return net.eval().requires_grad_(False), {
        "updates": len(losses), "first_loss": losses[0], "last_loss": losses[-1],
    }


def cue(history):
    """Task-aware cheap control reads a visible cue, never an answer label."""
    return next((t for t in reversed(history) if t in CUES), None)


def fit_cue_paths(records):
    counts = defaultdict(Counter)
    for prompt, out in records:
        key = cue(prompt)
        if key is not None and len(out) >= ANSWER_LEN+1 and out[0] == COMMON[-1]:
            counts[key][tuple(out[1:ANSWER_LEN+1])] += 1
    return {
        key: min(freq, key=lambda p: (-freq[p], p)) for key, freq in counts.items()
    }


def cue_draft(table, history, limit):
    if tuple(history[-len(COMMON):]) != COMMON:
        return []
    return list(table.get(cue(history), ())[:limit])
