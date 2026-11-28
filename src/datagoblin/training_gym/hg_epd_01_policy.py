"""HG-EPD-01: paired closed-loop three-turn policy evaluation.

All policies receive the same public information contract. Per-root private
truth and common random numbers are used exclusively inside the environment.
The Bellman regret is exact conditional on each reached history.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from .hg_epd_01 import (
    F, FAMILIES, Config, Oracle, action_cost, belief_targets, digest, draw_sign,
    engine_sign, initial_weights, legal, make_split, observe, reaction_truth,
)
from .hg_epd_01_model import EpistemicNet, feature


def policy_decision(kind, c, cues, public, w, budget, model=None, loops=3):
    t = len(public)-1
    if model is not None:
        x = torch.tensor([[feature(c, cues, public, j) for j in range(t+1)]], dtype=torch.float32)
        with torch.no_grad():
            p, _, q = model(x, loops)
        q = q[0, -1].tolist()
        p = p[0, -1, 1:3].tolist()
        action = max(legal(c, t, budget), key=lambda a: (q[a], -a))
        return action, tuple(1 if v >= .5 else -1 for v in p)
    assumed = c
    current = w
    if kind == "frozen":
        current = initial_weights(c, cues)
    elif kind in {"naive_iid", "last_only"}:
        if kind == "naive_iid":
            assumed = Config("direct_shift" if c.shift_at >= 0 else "direct", c.horizon,
                             c.engine_accuracy, c.reaction_accuracy, c.cue_accuracy,
                             c.private_accuracy, c.shift_at, c.audit_budget)
        current = initial_weights(assumed, cues)
        start = max(0, t-1) if kind == "last_only" else 0
        for j in range(start, t):
            prev = public[j]
            _, current = observe(assumed, j, current, prev["executed_action"], tuple(prev["observation"]))
    elif kind != "exact":
        raise ValueError("unknown policy")
    q = Oracle(assumed).q(t, budget, current, c.horizon-t)
    p = belief_targets(assumed, current)[1:3]
    return max(q, key=lambda a: (q[a], -a)), tuple(1 if v >= F(1,2) else -1 for v in p)


def rollout(public_root, gold_root, kind, model=None, loops=3):
    c = Config(**public_root["config"])
    if c.horizon > 3:
        raise ValueError("full-horizon evaluation is limited to three turns")
    atom = tuple(gold_root["hidden_atom"])
    cues = public_root["cues"]
    w = initial_weights(c, cues)
    budget, x = c.audit_budget, 0
    oracle = Oracle(c)
    start_value = oracle.value(0, budget, w, c.horizon)
    history, audit = [], []
    costs = F(0)
    gaps = F(0)
    for t in range(c.horizon+1):
        step = {"turn": t, "position": x, "budget": budget, "legal_actions": list(legal(c, t, budget))}
        history.append(step)
        action, guess = policy_decision(kind, c, cues, history, w, budget, model, loops)
        q = oracle.q(t, budget, w, c.horizon-t)
        if action not in q:
            raise AssertionError("illegal policy action")
        gap = max(q.values())-q[action]
        gaps += gap
        event = {"turn": t, "action": action, "q_regret": str(gap)}
        if action == 0:
            p = belief_targets(c, w)[1:3]
            report_value = sum(v if g == 1 else 1-v for v, g in zip(p, guess))/2
            terminal_gap = q[0]-report_value
            gaps += terminal_gap
            event["terminal_report_gap"] = str(terminal_gap)
            audit.append(event)
            reward = F(sum(g == z for g, z in zip(guess, atom[1:3])), 2)-costs
            return {"root_id": public_root["root_id"], "family": c.family,
                    "reward": str(reward), "oracle_initial_value": str(start_value),
                    "path_conditional_regret": str(gaps), "terminal_guess": list(guess),
                    "cost": str(costs), "queries": t, "audits": c.audit_budget-budget,
                    "public_history": history, "evaluator_receipts": audit}
        # Keyed common random numbers, rather than a different RNG stream per arm.
        rng = random.Random(int(digest([public_root["root_id"], t, action, "closed_loop"])[:15], 16))
        r, acc = reaction_truth(c, t, atom, action)
        dx = draw_sign(rng, engine_sign(c, t, atom, action), c.engine_accuracy)
        y = draw_sign(rng, r, acc)
        step.update({"executed_action": action, "observation": [dx, y]})
        _, w = observe(c, t, w, action, (dx, y))
        budget -= int(action >= 3)
        x += dx
        costs += action_cost(action)
        audit.append(event)
    raise AssertionError("terminal STOP was not enforced")


def policy_campaign(out, *, count=8, seed=20261130, checkpoints=(), loops=3):
    if not 1 <= count <= 64 or not 1 <= loops <= 8:
        raise ValueError("bounded policy evaluation")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    roots = make_split("dev", count, seed, 3) + make_split("ood", count, seed, 3)
    models = {}
    for path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "data_seed" not in state or state["data_seed"] == seed:
            raise ValueError("checkpoint requires a distinct recorded data seed")
        model = EpistemicNet(state["arm"], state["width"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        key = f"{Path(path).stem}:{digest(state['protocol_sha256'])[:8]}"
        if key in models:
            raise ValueError("duplicate checkpoint identity")
        models[key] = model
    summary = {}
    for kind in ("exact", "frozen", "last_only", "naive_iid", *models):
        rows = [rollout(p, g, kind, models.get(kind), loops) for p, g in roots]
        family = {}
        for name in FAMILIES:
            selected = [r for r in rows if r["family"] == name]
            if not selected:
                continue
            family[name] = {"roots": len(selected), **{
                k: str(sum(F(r[k]) for r in selected)/len(selected))
                for k in ("reward", "path_conditional_regret", "oracle_initial_value", "cost", "queries", "audits")
            }}
        summary[kind] = {"roots": len(rows), "by_family": family, **{
            k: str(sum(F(r[k]) for r in rows)/len(rows))
            for k in ("reward", "path_conditional_regret", "oracle_initial_value", "cost", "queries", "audits")
        }}
        # Output includes evaluator-only regret, never feed these records into actor memory.
        fname = digest(kind)[:16]+".jsonl"
        with (out/fname).open("x", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps(r, sort_keys=True, ensure_ascii=False)+"\n")
        summary[kind]["receipt_file"] = fname
    result = {"scope": "fresh generated three-turn games; full-horizon exact oracle; descriptive public evaluation",
              "data_seed": seed, "loops": loops, "root_digest": digest([p["root_id"] for p, _ in roots]),
              "teacher_data_included": False, "policies": summary}
    (out/"policy_report.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return result
