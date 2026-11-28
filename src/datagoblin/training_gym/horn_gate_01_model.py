"""Small CPU tournament on HORN-GATE's paired proof-ranking tasks.

Models see public inputs only. Pair IDs, generator depth, family, shortest
proofs, and countermodels never enter the forward pass. The graph models
receive a parsed public Horn graph, unlike the lexical sequence controls.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .horn_gate_01 import MAX_NODES, MAX_RULES, bag_key, digest, forward, lexical_ids, replay_first, split_pack
from .lean_foundry_model import RECIPES, ProofTransformer, current_rss_mb

ARMS = ("legacy_bag", "legacy_flat", "legacy_reread", "local_one", "local_terminal", "local_trace", "local_shuffled")
GRAPH_ARMS = {"local_one", "local_terminal", "local_trace", "local_shuffled"}
DEPTHS_EVAL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
TRAIN_VISITS = 6
MAX_TOKENS = 512


def public_tensors(rows):
    """Batch the exact public representation. No hidden fields are used."""
    size = len(rows)
    source = torch.zeros(size, MAX_TOKENS, dtype=torch.long)
    bag = torch.zeros_like(source)
    candidates = torch.zeros(size, 2, 2, dtype=torch.long)
    facts = torch.zeros(size, MAX_NODES, 1)
    node_mask = torch.zeros(size, MAX_NODES, dtype=torch.bool)
    premise = torch.zeros(size, MAX_RULES, 2, dtype=torch.long)
    premise_mask = torch.zeros(size, MAX_RULES, 2)
    head = torch.zeros(size, MAX_RULES, dtype=torch.long)
    rule_mask = torch.zeros(size, MAX_RULES, 1)
    readout = torch.zeros(size, 2, dtype=torch.long)
    for i, row in enumerate(rows):
        p = row["public"]
        src = lexical_ids("STATEMENT " + p["statement"] + " GOAL " + p["goal"])
        bag_ids, cand_ids = bag_key(p)
        if len(src) > MAX_TOKENS or p["n"] > MAX_NODES or len(p["rules"]) > MAX_RULES:
            raise ValueError("oversize public input; no clipping")
        source[i, :len(src)] = torch.tensor(src)
        bag[i, :len(src)] = torch.tensor(bag_ids)
        candidates[i] = torch.tensor(cand_ids)
        node_mask[i, :p["n"]] = True
        readout[i] = torch.tensor(p["candidate_nodes"])
        for j, (_, ps, h) in enumerate(p["rules"]):
            if not ps:
                facts[i, h] = 1
            else:
                premise[i, j, :len(ps)] = torch.tensor(ps)
                premise_mask[i, j, :len(ps)] = 1
                head[i, j] = h
                rule_mask[i, j] = 1
    return {"source": source, "bag": bag, "candidates": candidates, "facts": facts,
            "node_mask": node_mask, "premise": premise, "premise_mask": premise_mask,
            "head": head, "rule_mask": rule_mask, "readout": readout}


def targets(rows):
    labels = torch.tensor([r["gold"]["target"] for r in rows])
    heights = torch.full((len(rows), MAX_NODES), MAX_NODES + 1, dtype=torch.long)
    for i, r in enumerate(rows):
        heights[i, :r["public"]["n"]] = torch.tensor(
            [MAX_NODES + 1 if h is None else h for h in r["gold"]["height"]]
        )
    return labels, heights


class LocalRanker(nn.Module):
    """Anonymous local messages, trainable shared update, no global pooling.

    A visit uses only the previous state of incoming premises, previous
    destination state, and the destination's immutable fact indicator.
    It therefore obeys the generator's exact radius bound. There is no
    hand-coded Boolean update or symbolic answer inside the model.
    """

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.initial = nn.Linear(1, width)
        self.message = nn.Sequential(nn.Linear(width + 1, 2 * width), nn.GELU(),
                                     nn.Linear(2 * width, width))
        self.update = nn.GRUCell(width + 1, width)
        self.readout = nn.Linear(width, 1)

    def forward(self, x, visits):
        facts = x["facts"]
        b, n, _ = facts.shape
        h = self.initial(facts)
        batch_index = torch.arange(b)[:, None, None]
        traces = []
        for _ in range(visits):
            prem = h[batch_index, x["premise"]]
            count = x["premise_mask"].sum(dim=2, keepdim=True)
            pooled = (prem * x["premise_mask"][..., None]).sum(dim=2)
            msg = self.message(torch.cat((pooled, count), dim=-1)) * x["rule_mask"]
            aggregated = torch.zeros_like(h).scatter_add(
                1, x["head"][..., None].expand(-1, -1, self.width), msg
            )
            h = self.update(torch.cat((aggregated, facts), dim=-1).reshape(b * n, -1),
                            h.reshape(b * n, -1)).reshape(b, n, -1)
            traces.append(self.readout(h).squeeze(-1))
        logits = torch.stack(traces, dim=1)
        scores = logits.gather(2, x["readout"][:, None, :].expand(-1, visits, -1))
        return scores, logits


def make_model(arm, width):
    if arm in GRAPH_ARMS:
        return LocalRanker(width)
    recipe = RECIPES[{"legacy_bag": "mlp_bag", "legacy_flat": "flat",
                      "legacy_reread": "reread"}[arm]]
    return ProofTransformer(recipe, width=width, slots=4, max_tokens=MAX_TOKENS)


def infer(model, arm, x, visits):
    if arm in GRAPH_ARMS:
        scores, trace = model(x, visits)
        return scores[:, -1], trace
    src = x["bag"] if arm == "legacy_bag" else x["source"]
    mask = torch.ones_like(x["readout"], dtype=torch.bool)
    scores, _, _ = model(src, x["candidates"], mask, visits)
    return scores, None


def slice_batch(x, ix):
    return {k: v[ix] for k, v in x.items()}


def training_loss(model, arm, x, labels, heights):
    visits = 1 if arm in {"legacy_bag", "legacy_flat", "local_one"} else TRAIN_VISITS
    scores, trace = infer(model, arm, x, visits)
    loss = F.cross_entropy(scores, labels)
    if arm in {"local_trace", "local_shuffled"}:
        # Pair-adjacent batch; swapped trace supervision is the negative control.
        # Same mask, number of positives and depth histogram as true traces.
        h = heights if arm == "local_trace" else heights[torch.arange(len(heights)) ^ 1]
        rounds = torch.arange(1, visits + 1)[None, :, None]
        truth = (h[:, None, :] <= rounds).float()
        mask = x["node_mask"][:, None, :].expand_as(truth)
        loss = loss + F.binary_cross_entropy_with_logits(trace[mask], truth[mask])
    return loss, visits


def summarize(rows, predictions):
    hits = [int(y == r["gold"]["target"]) for r, y in zip(rows, predictions, strict=True)]
    if len(rows) % 2 or any(rows[i]["pair_id"] != rows[i+1]["pair_id"] for i in range(0, len(rows), 2)):
        raise ValueError("expected adjacent intact pairs")
    groups = defaultdict(list)
    for r, y, hit in zip(rows, predictions, hits, strict=True):
        groups[(r["family"], r["depth"])].append((r, y, hit))
    paired = [hits[i] + hits[i+1] for i in range(0, len(rows), 2)]
    work = [replay_first(r, y, r["gold"]["proof_cost"]) for r, y in zip(rows, predictions, strict=True)]
    relaxed = [replay_first(r, y, r["gold"]["proof_cost"] + r["depth"] + 1)
               for r, y in zip(rows, predictions, strict=True)]
    return {"rows": len(rows), "pairs": len(paired), "accuracy": sum(hits)/len(hits),
            "both_correct": paired.count(2)/len(paired), "both_wrong": paired.count(0)/len(paired),
            "same_prediction": sum(predictions[i] == predictions[i+1] for i in range(0, len(rows), 2))/len(paired),
            "optimal_budget_closure": sum(x["closed"] for x in work)/len(work),
            "relaxed_budget_closure": sum(x["closed"] for x in relaxed)/len(relaxed),
            "mean_attempted_applications": sum(x["attempted_applications"] for x in relaxed)/len(relaxed),
            "mean_failed_applications": sum(x["failed_applications"] for x in relaxed)/len(relaxed),
            "by_family_depth": {f"{f}:{d}": {"n": len(v), "accuracy": sum(x[2] for x in v)/len(v)}
                                for (f,d), v in sorted(groups.items())}}


@torch.no_grad()
def evaluate(model, arm, x, rows, visits):
    model.eval()
    predictions = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), 64):
        scores, _ = infer(model, arm, slice_batch(x, slice(i, i+64)), visits)
        if not torch.isfinite(scores).all():
            raise RuntimeError("nonfinite scores")
        if arm == "legacy_bag" and not torch.equal(scores[::2], scores[1::2]):
            raise AssertionError("bag model sees different pair features")
        predictions.extend(scores.argmax(-1).tolist())
    elapsed = time.perf_counter() - t0
    result = summarize(rows, predictions)
    if arm == "legacy_bag" and result["accuracy"] != 0.5:
        raise AssertionError("bag ceiling violated")
    if arm in GRAPH_ARMS:
        for i in range(0, len(rows), 2):
            if visits < rows[i]["depth"] and predictions[i] != predictions[i+1]:
                raise AssertionError("local radius boundary violated")
    result["inference_seconds"] = elapsed
    result["executed_example_visits"] = visits * len(rows)
    return result, predictions


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(out, seed, data_seed, train_pairs, eval_pairs, steps, batch_pairs, width, arms):
    if not (1 <= steps <= 5000 and 1 <= batch_pairs <= 32 and width in (32,64)):
        raise ValueError("bounded CPU pilot")
    if not arms or not set(arms) <= set(ARMS) or len(arms) != len(set(arms)):
        raise ValueError("invalid arms")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    pack = split_pack(train_pairs, eval_pairs, data_seed)
    xs = {s: public_tensors(rows) for s, rows in pack.items()}
    labels, heights = targets(pack["train"])
    rng = random.Random(seed)
    batches = []
    for _ in range(steps):
        indices = [rng.randrange(train_pairs) for _ in range(batch_pairs)]
        batches.append(torch.tensor([2*j + side for j in indices for side in (0,1)]))
    protocol = {"seed": seed, "data_seed": data_seed, "train_pairs": train_pairs,
                "eval_pairs_per_split": eval_pairs, "steps": steps, "batch_pairs": batch_pairs,
                "width": width, "arms": list(arms), "train_visits": TRAIN_VISITS,
                "split_ids_sha256": {s: digest([r["id"] for r in rows]) for s, rows in pack.items()},
                "train_order_sha256": digest([x.tolist() for x in batches]),
                "teacher_data_included": False, "scope": "synthetic public depth-extrapolation pilot"}
    write_json(out/"protocol.json", protocol)
    baselines = {}
    for s in ("dev","ood"):
        rows = pack[s]
        lexical = [int(r["public"]["candidates"][1] < r["public"]["candidates"][0]) for r in rows]
        symbolic = []
        for r in rows:
            p = r["public"]
            h, _ = forward(p["n"], p["rules"])
            symbolic.append(next(i for i,v in enumerate(p["candidate_nodes"]) if h[v] is not None))
        baselines[s] = {"lexical": summarize(rows, lexical), "symbolic": summarize(rows, symbolic)}
        assert baselines[s]["lexical"]["accuracy"] == 0.5
        assert baselines[s]["symbolic"]["accuracy"] == 1.0
    write_json(out/"baselines.json", baselines)
    for arm in arms:
        torch.manual_seed(seed)
        model = make_model(arm, width)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        t0 = time.perf_counter()
        model.train()
        executed = 0
        last_loss = None
        for ix in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, visits = training_loss(model, arm, slice_batch(xs["train"], ix), labels[ix], heights[ix])
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            executed += len(ix)*visits
            last_loss = float(loss.detach())
        train_time = time.perf_counter()-t0
        report = {"arm": arm, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                  "training_example_visits": executed, "train_seconds": train_time,
                  "last_loss": last_loss, "peak_process_rss_mib": current_rss_mb(),
                  "splits": {}}
        for s in ("dev","ood"):
            visits_grid = DEPTHS_EVAL if arm in GRAPH_ARMS else (1,4,8,12)
            if arm in {"legacy_bag","legacy_flat","local_one"}:
                visits_grid = (1,)
            report["splits"][s] = {}
            for k in visits_grid:
                metrics, preds = evaluate(model, arm, xs[s], pack[s], k)
                report["splits"][s][str(k)] = metrics
                # Pair-level predictions suffice for paired comparisons across arms.
                write_json(out/f"{arm}-{s}-k{k}-predictions.json",
                           {"ids": [r["id"] for r in pack[s]], "predictions": preds})
        torch.save({"state_dict": model.state_dict(), "arm": arm, "width": width,
                    "protocol": protocol}, out/f"{arm}.pt")
        write_json(out/f"{arm}.json", report)
        print(json.dumps({"arm": arm, "seed": seed, "train_seconds": train_time,
                          "accuracy": {s: {k:v["accuracy"] for k,v in d.items()}
                                       for s,d in report["splits"].items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--data-seed", type=int, default=20261129)
    parser.add_argument("--train-pairs", type=int, default=1024)
    parser.add_argument("--eval-pairs", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    a = parser.parse_args()
    run(a.out,a.seed,a.data_seed,a.train_pairs,a.eval_pairs,a.steps,a.batch_pairs,a.width,a.arms)


if __name__ == "__main__":
    main()
