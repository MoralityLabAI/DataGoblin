"""Counterfactual audit of actual AdamW steps from matched optimizer states."""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

from . import lsa_wr02 as wr
from . import lsa_wr03 as w

SEEDS = (607, 613)
TRAJECTORIES = ("terminal", "budgeted")
TRIALS = ("terminal", "fixed", "budgeted")
STEPS = (1, 25, 100)


def apply(model, optimizer, main, aux, weight):
    from torch.nn.utils import clip_grad_norm_

    optimizer.zero_grad(set_to_none=True)
    for param, g, h in zip(model.parameters(), main, aux):
        if h is not None and weight:
            param.grad = (g if g is not None else 0) + weight*h
        elif g is not None:
            param.grad = g.clone()
    clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()


def audit(model, optimizer, rows, main, aux, stats, step):
    """Measure counterfactual steps without changing the training trajectory."""
    import torch

    before = copy.deepcopy(model.state_dict())
    opt_before = copy.deepcopy(optimizer.state_dict())
    params_before = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        loss_before = float(w.split_losses(model, rows)[0])
    result = {}
    for arm in TRIALS:
        model.load_state_dict(before)
        optimizer.load_state_dict(copy.deepcopy(opt_before))
        weight = w.weight_for(arm, step, stats)
        apply(model, optimizer, main, aux, weight)
        with torch.no_grad():
            actual = sum(float((g.double()*(p0-p).double()).sum())
                         for p, p0, g in zip(model.parameters(), params_before, main)
                         if g is not None)
            loss_after = float(w.split_losses(model, rows)[0])
        wr.require(math.isfinite(actual) and math.isfinite(loss_after), "nonfinite counterfactual")
        result[arm] = {"weight": weight, "actual_directional_descent": actual,
                       "same_batch_loss_decrease": loss_before-loss_after,
                       "raw_descent_fraction": (stats[0]+weight*stats[2])/stats[0] if stats[0] else None}
    model.load_state_dict(before)
    optimizer.load_state_dict(copy.deepcopy(opt_before))
    optimizer.zero_grad(set_to_none=True)
    ref = result["terminal"]["actual_directional_descent"]
    for row in result.values():
        row["actual_fraction_of_terminal"] = row["actual_directional_descent"]/ref if ref > 0 else None
    return {"terminal_loss_before": loss_before, "terminal_reference_positive": ref > 0,
            "trials": result}


def run(family, out, *, root=wr.ROOT):
    import torch

    from .lsa_wr01_model import ScheduledTransformer

    wr.require(family in w.FAMILIES, "registered family")
    source = wr.read(root/"reports/lsa_wr01/round1"/(family+"_frozen.json"))
    arch = source["proposal"]["architecture"]
    wr.validate_arch(arch)
    wr.require(source["identity"]["full_architecture_sha256"] == wr.digest(arch), "identity mismatch")
    # Reuse the WR03 training panel on purpose. This is a local optimization
    # diagnostic, not an independent OOD replication. No evaluator rows used.
    data = w.fresh_data("pilot", root)
    train = data["train"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"family": family, "seeds": SEEDS, "trajectories": TRAJECTORIES,
                "audit_steps": STEPS, "trials": TRIALS, "train_sha256": wr.digest(train),
                "source_frozen_sha256": source["frozen_sha256"],
                "optimizer": "AdamW lr=.001 clip=1", **wr.CUSTODY}
    wr.write(out/"protocol.json", protocol)
    records = []
    for seed in SEEDS:
        order = list(wr.recipe_indices(train, wr.baseline_recipe(), max(STEPS), 8, seed))
        for trajectory in TRAJECTORIES:
            torch.manual_seed(seed)
            model = ScheduledTransformer(arch)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            model.train()
            for step, indices in enumerate(order, 1):
                rows = [train[i] for i in indices]
                _, main, aux, *stats = w.raw_gradients(model, rows)
                if step in STEPS:
                    row = audit(model, optimizer, rows, main, aux, stats, step)
                    row.update(seed=seed, trajectory=trajectory, step=step, **wr.CUSTODY)
                    wr.write(out/f"{trajectory}-{seed}-{step}.json", row)
                    records.append(row)
                apply(model, optimizer, main, aux, w.weight_for(trajectory, step, stats))
    summary = {}
    for arm in TRIALS:
        values = [r["trials"][arm] for r in records]
        fractions = [r["actual_fraction_of_terminal"] for r in values
                     if r["actual_fraction_of_terminal"] is not None]
        raw = [r["raw_descent_fraction"] for r in values if r["raw_descent_fraction"] is not None]
        summary[arm] = {"audits": len(values), "positive_terminal_references": len(fractions),
                        "actual_below_90pct": sum(x < .90-1e-9 for x in fractions),
                        "raw_below_90pct": sum(x < .90-1e-9 for x in raw),
                        "actual_mean_fraction": sum(fractions)/len(fractions) if fractions else None,
                        "same_batch_loss_increased": sum(x["same_batch_loss_decrease"] < 0 for x in values)}
    result = {"schema": "dg.lsa_wr03.adamw_audit.v1", "family": family,
              "audits": len(records), "summary": summary, **wr.CUSTODY}
    wr.write(out/"report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=w.FAMILIES, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.family, a.out)


if __name__ == "__main__":
    main()
