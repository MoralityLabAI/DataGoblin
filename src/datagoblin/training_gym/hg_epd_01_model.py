"""CPU neural and analytic comparisons for HG-EPD-01.

The models see public prefixes only. Gold is used solely for the supervised
training loss or scoring. The action head estimates a bounded-lookahead
oracle, not a deployed policy or a full game solver on long horizons.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as fn

from .hg_epd_01 import (
    F, Config, Oracle, belief_targets, digest, initial_weights,
    make_split, observe, transition_targets,
)

ARMS = ("stateless", "gru", "tied", "rlt", "damp", "selective", "terminal", "no_value")
WIDTH_IN = 25


def feature(c, cues, steps, t):
    """Only pre-action information; never read steps[t]'s outcome or action."""
    s = steps[t]
    previous = steps[t - 1] if t else {}
    a = previous.get("executed_action", 0)
    dx, y = previous.get("observation", (0, 0))
    row = [float(c.mode == j) for j in range(4)]
    row += [c.engine_accuracy / 8, c.reaction_accuracy / 8, c.cue_accuracy / 8,
            c.private_accuracy / 8, *cues, t / c.horizon,
            float(c.shift_at >= 0), max(0, c.shift_at) / c.horizon,
            float(c.shift_at >= 0 and t >= c.shift_at),
            s["position"] / c.horizon, s["budget"] / 3,
            *[float(a == j) for j in range(5)], dx, y,
            float(t == 0), float(t == c.horizon)]
    if len(row) != WIDTH_IN:
        raise AssertionError("feature contract changed")
    return row


def tensorize(pack):
    """All episodes in one batch have the same horizon; masks cover legal actions."""
    x, target, truth, transitions, q, mask, realized, realized_action = [], [], [], [], [], [], [], []
    ids, families = [], []
    for p, g in pack:
        if p["root_id"] != g["root_id"]:
            raise ValueError("public/gold join mismatch")
        c = Config(**p["config"])
        steps = p["steps"]
        if len(steps) != len(g["targets"]):
            raise ValueError("time alignment mismatch")
        x.append([feature(c, p["cues"], steps, t) for t in range(len(steps))])
        target.append([[float(F(v)) for v in row["belief"]] for row in g["targets"]])
        truth.append([[float(F(v)) for v in row["truth"]] for row in g["targets"]])
        transitions.append([[float(F(v)) for v in row["transition"]] for row in g["targets"]])
        q.append([[float(F(row["q"][str(a)])) if str(a) in row["q"] else 0.0 for a in range(5)]
                  for row in g["targets"]])
        mask.append([[str(a) in row["q"] for a in range(5)] for row in g["targets"]])
        realized.append([float(s["observation"][0] == 1) if "observation" in s else 0.0 for s in steps])
        realized_action.append([s.get("executed_action", 0) for s in steps])
        ids.append(p["root_id"])
        families.append(p["family"])
    return {"x": torch.tensor(x, dtype=torch.float32),
            "belief": torch.tensor(target, dtype=torch.float32),
            "truth": torch.tensor(truth, dtype=torch.float32),
            "transition": torch.tensor(transitions, dtype=torch.float32),
            "q": torch.tensor(q, dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.bool),
            "realized": torch.tensor(realized, dtype=torch.float32),
            "realized_action": torch.tensor(realized_action, dtype=torch.long),
            "ids": ids, "families": families}


def take(data, indices):
    return {k: v[indices] for k, v in data.items() if isinstance(v, torch.Tensor)}


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.GELU(), nn.Linear(2*width, width))

    def forward(self, z, context):
        h = self.norm(z + context[:, None, :])
        z = z + self.attn(h, h, h, need_weights=False)[0]
        return z + self.ff(z + context[:, None, :])


class EpistemicNet(nn.Module):
    """Two persistent learned slots; gate only the NPC slot on opaque queries.

    The gate is a supplied structural inductive bias, not a learned discovery.
    Its comparator uses identical architecture and parameters without the gate.
    """
    def __init__(self, arm, width=32):
        super().__init__()
        if arm not in ARMS or width % 4:
            raise ValueError("invalid architecture")
        self.arm = arm
        self.width = width
        self.enc = nn.Sequential(nn.Linear(WIDTH_IN, width), nn.GELU(), nn.Linear(width, width))
        self.initial = nn.Parameter(torch.zeros(2, width))
        self.block = None if arm == "gru" else Block(width)
        self.gru = nn.GRUCell(width, 2*width) if arm == "gru" else None
        self.engine = nn.Linear(width, 1)
        self.npc = nn.Linear(width, 6)
        self.transition = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 4))
        self.value = nn.Sequential(nn.Linear(3*width, width), nn.GELU(), nn.Linear(width, 5))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, loops=3):
        b, turns, _ = x.shape
        z = self.initial[None, :, :].expand(b, -1, -1)
        beliefs, transitions, values = [], [], []
        for t in range(turns):
            c = self.enc(x[:, t])
            if self.arm == "stateless":
                z = self.initial[None, :, :].expand(b, -1, -1)
            old = z
            if self.gru is not None:
                z = self.gru(c, z.reshape(b, -1)).reshape(b, 2, self.width)
            else:
                depth = 1 if self.arm == "stateless" else loops
                for k in range(depth):
                    proposal = self.block(z, c)
                    eta = 1.0
                    if self.arm == "rlt":
                        eta = 1 / (depth-k)
                    elif self.arm == "damp" and k < depth-1:
                        eta = sum(1 / (depth-j) for j in range(depth-1)) / (depth-1)
                    z = z + eta*(proposal-z)
                if self.arm == "selective":
                    # Feature indices: opaque mode=0, previous actions 1/2=17/18.
                    freeze = (x[:, t, 0] > 0.5) & ((x[:, t, 17] + x[:, t, 18]) > 0.5)
                    npc = torch.where(freeze[:, None], old[:, 1], z[:, 1])
                    z = torch.stack((z[:, 0], npc), dim=1)
            h = self.norm(z)
            beliefs.append(torch.cat((self.engine(h[:, 0]), self.npc(h[:, 1])), dim=-1).sigmoid())
            transitions.append(self.transition(torch.cat((h[:, 0], c), dim=-1)).sigmoid())
            values.append(self.value(torch.cat((h[:, 0], h[:, 1], c), dim=-1)).sigmoid())
        return torch.stack(beliefs, 1), torch.stack(transitions, 1), torch.stack(values, 1)


def objective(model, data, loops):
    belief, transition, q = model(data["x"], loops)
    # Score future transition only where a transition is possible.
    nonterminal = data["mask"][:, :, 1:].any(-1)
    if model.arm == "terminal":
        b = fn.mse_loss(belief[:, -1], data["belief"][:, -1])
    else:
        b = fn.mse_loss(belief, data["belief"])
    t = ((transition - data["transition"]).square() * nonterminal[:, :, None]).sum()
    t /= (nonterminal.sum()*4).clamp_min(1)
    mask = data["mask"]
    v = ((q - data["q"]).square()*mask).sum()/mask.sum().clamp_min(1)
    return b + t + (0.0 if model.arm == "no_value" else 0.5)*v


@torch.no_grad()
def score_predictions(belief, transition, q, data):
    """Fixed-coverage scoring, macro over independent generated roots.

    Truth scores are against sampled hidden atoms; posterior scores are
    imitation of the exact conditional mean. Decision regret is local.
    """
    gold, truth = data["belief"], data["truth"]
    nont = data["mask"][:, :, 1:].any(-1)
    act = data["realized_action"]
    p = transition.gather(-1, (act-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    truth_dx = data["realized"]
    chosen = q.masked_fill(~data["mask"], -1e6).argmax(-1)
    best = data["q"].masked_fill(~data["mask"], -1e6).max(-1).values
    regret = best-data["q"].gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
    hidden = (belief[:, :, 1:3]-truth[:, :, 1:3]).abs().mean(-1)
    hidden_brier = (belief[:, :, 1:3]-truth[:, :, 1:3]).square().mean(-1)
    nested = (belief[:, :, 3:]-truth[:, :, 3:]).abs().mean(-1)
    trans_err = (transition-data["transition"]).abs().mean(-1)

    def avg(x, mask=None):
        if mask is None:
            return float(x.mean())
        return float((x*mask).sum()/mask.sum().clamp_min(1))

    return {"roots": int(belief.shape[0]), "coverage": 1.0,
            "hidden_mae": avg(hidden), "hidden_brier": avg(hidden_brier),
            "nested_mae": avg(nested),
            "posterior_mae": avg((belief-gold).abs()),
            "transition_probability_mae": avg(trans_err, nont),
            "realized_transition_brier": avg((p-truth_dx).square(), nont),
            "decision_regret": avg(regret, nont),
            "stop_rate": avg((chosen == 0).float(), nont),
            "per_turn_hidden_mae": hidden.mean(0).tolist(),
            "per_turn_transition_probability_mae": trans_err.mean(0).tolist(),
            "per_turn_decision_regret": regret.mean(0).tolist(),
            "root_hidden_mae": hidden.mean(1).tolist(),
            "root_transition_brier": (((p-truth_dx).square()*nont).sum(1) /
                                      nont.sum(1).clamp_min(1)).tolist(),
            "root_decision_regret": ((regret*nont).sum(1)/nont.sum(1).clamp_min(1)).tolist()}


def analytic(pack, kind):
    """Separate exact oracle, frozen prior, last-only, and misspecified IID update."""
    beliefs, transitions, values = [], [], []
    for p, g in pack:
        c = Config(**p["config"])
        prior = initial_weights(c, p["cues"])
        w, b = prior, c.audit_budget
        br, tr, qr = [], [], []
        # Misspecified channel treats every consultation as independent direct evidence.
        wrong = Config("direct_shift" if c.shift_at >= 0 else "direct", c.horizon,
                       c.engine_accuracy, c.reaction_accuracy, c.cue_accuracy,
                       c.private_accuracy, c.shift_at, c.audit_budget)
        assumed = wrong if kind == "naive_iid" else c
        oracle = Oracle(assumed)
        for t, step in enumerate(p["steps"]):
            current = prior if kind == "frozen" else w
            if kind == "last_only":
                current = prior
                if t:
                    prev = p["steps"][t-1]
                    _, current = observe(c, t-1, prior, prev["executed_action"], tuple(prev["observation"]))
            if current is None:
                raise AssertionError("invalid analytic baseline")
            q = oracle.q(t, b, current, min(g["lookahead"], c.horizon-t))
            br.append([float(v) for v in belief_targets(assumed, current)])
            tr.append([float(v) for v in transition_targets(assumed, t, current)])
            qr.append([float(q.get(a, 0)) for a in range(5)])
            if "observation" in step:
                a = step["executed_action"]
                _, w = observe(assumed, t, w, a, tuple(step["observation"]))
                if w is None:
                    raise AssertionError("generated law outside baseline support")
                b -= int(a >= 3)
        beliefs.append(br)
        transitions.append(tr)
        values.append(qr)
    return tuple(torch.tensor(z, dtype=torch.float32) for z in (beliefs, transitions, values))


def summarize_by_family(pred, data):
    result = {"all": score_predictions(*pred, data)}
    for family in sorted(set(data["families"])):
        indices = [i for i, f in enumerate(data["families"]) if f == family]
        result[family] = score_predictions(*(p[indices] for p in pred), take(data, indices))
    return result


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def train(out, *, arms=ARMS, seeds=(137, 163), count=32, eval_count=24,
          horizon=8, steps=100, batch_size=16, width=32, loops=3,
          wall_seconds=900, data_seed=20261129):
    """Actual matched CPU updates; fixed public development and OOD panels."""
    if (not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS)
            or not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 8
            or not 1 <= count <= 256 or not 1 <= eval_count <= 128
            or not 2 <= horizon <= 12 or not 1 <= steps <= 2000
            or not 1 <= batch_size <= 64 or width not in (16, 32, 48, 64)
            or not 1 <= loops <= 8 or not 1 <= wall_seconds <= 7200):
        raise ValueError("bounded CPU pilot configuration required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    deadline = time.monotonic() + wall_seconds
    raw = {s: make_split(s, count if s == "train" else eval_count, data_seed, horizon)
           for s in ("train", "dev", "ood")}
    data = {k: tensorize(v) for k, v in raw.items()}
    ids = [set(d["ids"]) for d in data.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise AssertionError("root leak")
    protocol = {"arms": list(arms), "seeds": list(seeds), "steps": steps,
                "horizon": horizon, "width": width, "loops": loops, "batch_size": batch_size,
                "data_seed": data_seed, "splits": {k: {"roots": len(v), "digest": digest(v)}
                                                  for k, v in raw.items()},
                "teacher_data_included": False,
                "scope": "offline prefix prediction and one-step decision targets; public dev/OOD"}
    write_json(out/"protocol.json", protocol)
    baseline = {}
    for kind in ("exact", "frozen", "last_only", "naive_iid"):
        baseline[kind] = {s: summarize_by_family(analytic(raw[s], kind), data[s]) for s in ("dev", "ood")}
    write_json(out/"baselines.json", baseline)
    results = []
    for seed in seeds:
        rng = random.Random(seed)
        order = [[rng.randrange(len(raw["train"])) for _ in range(batch_size)] for _ in range(steps)]
        torch.manual_seed(seed)
        anchor = EpistemicNet("tied", width).state_dict()
        for arm in arms:
            if time.monotonic() >= deadline:
                break
            torch.manual_seed(seed)
            model = EpistemicNet(arm, width)
            state = model.state_dict()
            for key in state:
                if key in anchor and state[key].shape == anchor[key].shape:
                    state[key] = anchor[key].clone()
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            model.train()
            done = 0
            history = []
            start = time.monotonic()
            for idx in order:
                if time.monotonic() >= deadline:
                    break
                loss = objective(model, take(data["train"], idx), loops)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                done += 1
                if done == 1 or done % 25 == 0 or done == steps:
                    history.append({"update": done, "loss": float(loss.detach())})
            model.eval()
            curves = {}
            if done == steps:
                depths = (1,) if arm in ("stateless", "gru") else (1, 2, 3, 4, 6)
                with torch.no_grad():
                    for depth in depths:
                        if time.monotonic() >= deadline:
                            break
                        curves[str(depth)] = {s: summarize_by_family(model(data[s]["x"], depth), data[s])
                                              for s in ("dev", "ood")}
            status = "completed" if done == steps and len(curves) == (1 if arm in ("stateless", "gru") else 5) else "censored"
            result = {"arm": arm, "seed": seed, "status": status, "updates": done,
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "root_presentations": done*batch_size,
                      "recurrent_visits": done*batch_size*(horizon+1)*(1 if arm in ("stateless", "gru") else loops),
                      "wall_seconds": time.monotonic()-start,
                      "history": history, "depth_curves": curves}
            write_json(out/f"{arm}-{seed}.json", result)
            results.append(result)
            if status == "completed":
                torch.save({"state_dict": model.state_dict(), "arm": arm, "width": width,
                            "protocol_sha256": digest(protocol), "data_seed": data_seed,
                            "training_horizon": horizon}, out/f"{arm}-{seed}.pt")
    final = {"planned_cells": len(arms)*len(seeds),
             "completed_cells": sum(r["status"] == "completed" for r in results),
             "protocol_sha256": digest(protocol), "results": results,
             "teacher_data_included": False,
             "scope": "descriptive CPU development results; no promotion or live-policy claim"}
    write_json(out/"report.json", final)
    return final
