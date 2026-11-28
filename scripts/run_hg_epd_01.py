"""Run HG-EPD-01 offline. No provider calls and no GPU allocation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.training_gym.hg_epd_01 import export_pack, opaque_reference


def audit_trilogy(path):
    """Recompute historical baselines on the exact same scored coordinates."""
    data = json.loads(path.read_text(encoding="utf-8"))
    first = {}
    turns = []
    for t in data["turns"]:
        pred = t["fable_parsed"]["estimated_storyworld_values"]
        before, after = t["public_hud_before"], t["public_hud_after"]
        key = next(k for k in before if k.endswith("_traits"))
        pk = next(k for k in pred if k.startswith("predicted_post_turn") and k.endswith("_traits"))
        obs, frozen, evolving, zero, prior = [], [], [], [], []
        for k, v in after[key].items():
            if k in pred[pk] and k in before[key]:
                obs.append(abs(pred[pk][k]-v))
                frozen.append(abs(before[key][k]-v))
        for npc, values in pred.get("estimated_hidden_npc_traits", {}).items():
            for k, v in values.items():
                g = t["hidden_npc_ground_truth_before"].get(npc, {}).get(k)
                if g is None or not isinstance(v, (int, float)):
                    continue
                first.setdefault((npc, k), v)
                evolving.append(abs(v-g))
                zero.append(abs(g))
                prior.append(abs(first[(npc, k)]-g))
        turns.append({"turn": t["turn"], "observable_count": len(obs),
                      "observable_error_sum": sum(obs), "persistence_error_sum": sum(frozen),
                      "hidden_count": len(evolving), "hidden_error_sum": sum(evolving),
                      "hidden_first_seen_error_sum": sum(prior), "hidden_zero_error_sum": sum(zero)})
    n = sum(t["observable_count"] for t in turns)
    m = sum(t["hidden_count"] for t in turns)
    return {"trace": path.name, "turns": turns,
            "observable_mae": sum(t["observable_error_sum"] for t in turns)/n if n else None,
            "persistence_mae": sum(t["persistence_error_sum"] for t in turns)/n if n else None,
            "hidden_mae": sum(t["hidden_error_sum"] for t in turns)/m if m else None,
            "hidden_first_seen_mae": sum(t["hidden_first_seen_error_sum"] for t in turns)/m if m else None,
            "hidden_zero_mae": sum(t["hidden_zero_error_sum"] for t in turns)/m if m else None,
            "hidden_count": m, "scope": "historical matched available cells; repeated measures, not independent",
            "training_eligible": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="command", required=True)
    sp.add_parser("witness")
    g = sp.add_parser("generate")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--split", choices=("train", "dev", "ood"), required=True)
    g.add_argument("--count", type=int, default=32, help="roots per family")
    g.add_argument("--seed", type=int, default=137)
    g.add_argument("--horizon", type=int, default=8)
    g.add_argument("--lookahead", type=int, choices=(1, 2, 3), default=1)
    a = sp.add_parser("audit")
    a.add_argument("--traces", type=Path, nargs="+", required=True)
    a.add_argument("--out", type=Path, required=True)
    t = sp.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--arms", nargs="+", default=["stateless", "gru", "tied", "rlt", "damp",
                                                   "selective", "terminal", "no_value"])
    t.add_argument("--seeds", nargs="+", type=int, default=[137, 163])
    t.add_argument("--count", type=int, default=32)
    t.add_argument("--eval-count", type=int, default=24)
    t.add_argument("--horizon", type=int, default=8)
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--loops", type=int, default=3)
    t.add_argument("--wall-seconds", type=int, default=900)
    t.add_argument("--data-seed", type=int, default=20261129)
    c = sp.add_parser("policy")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--count", type=int, default=8)
    c.add_argument("--seed", type=int, default=20261130)
    c.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    c.add_argument("--loops", type=int, default=3)
    args = p.parse_args()
    if args.command == "witness":
        r = {"rows": opaque_reference(), "evidence": "exact rational opaque-channel witness"}
    elif args.command == "generate":
        r = export_pack(args.out, args.split, args.count, args.seed, args.horizon, args.lookahead)
    elif args.command == "audit":
        r = {"worlds": [audit_trilogy(path) for path in args.traces],
             "custody": "research_only", "training_eligible": False}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as h:
            json.dump(r, h, indent=2, sort_keys=True)
    elif args.command == "train":
        from datagoblin.training_gym.hg_epd_01_model import train
        report = train(args.out, arms=args.arms, seeds=args.seeds, count=args.count, eval_count=args.eval_count,
                       horizon=args.horizon, steps=args.steps, batch_size=args.batch_size, width=args.width,
                       loops=args.loops, wall_seconds=args.wall_seconds, data_seed=args.data_seed)
        r = {k: v for k, v in report.items() if k != "results"}
    else:
        from datagoblin.training_gym.hg_epd_01_policy import policy_campaign
        r = policy_campaign(args.out, count=args.count, seed=args.seed, checkpoints=args.checkpoints,
                            loops=args.loops)
    print(json.dumps(r, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
