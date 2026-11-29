"""WR03B: discrete AdamW guard, evaluated as a bounded exploratory control."""
from __future__ import annotations

import argparse
import copy
import math
import time
from collections import Counter
from pathlib import Path

from . import lsa_wr02 as wr
from . import lsa_wr02_confirmation as confirmation
from . import lsa_wr03 as w
from . import lsa_wr03_adamw_audit as audit

GRID = (0., .0625, .125, .25)
ARMS = ("terminal", "fixed", "guarded")
PROFILES = {
    "smoke": {"steps": (2,), "seeds": (619,), "count": 4, "eval_count": 2, "data_seed": 290200},
    "pilot": {"steps": (100, 300), "seeds": (631, 641, 647, 653), "count": 32,
              "eval_count": 32, "data_seed": 290201},
}


def choose(trials):
    """Largest tested coefficient with no measured local terminal sacrifice.

    Finite sampled grid, not a continuous optimum or generalization bound.
    """
    ref = trials[0.]
    if ref["descent"] <= 0 or ref["loss_decrease"] < 0:
        return 0.
    return max(weight for weight, row in trials.items()
               if row["descent"] >= ref["descent"]
               and row["loss_decrease"] >= ref["loss_decrease"])


def trial_grid(model, optimizer, rows, g, h):
    """All trials start from the same parameter and optimizer snapshot."""
    import torch

    before = copy.deepcopy(model.state_dict())
    opt_before = copy.deepcopy(optimizer.state_dict())
    params_before = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        loss_before = float(w.split_losses(model, rows)[0])
    trials = {}
    try:
        for weight in GRID:
            model.load_state_dict(before)
            optimizer.load_state_dict(copy.deepcopy(opt_before))
            audit.apply(model, optimizer, g, h, weight)
            with torch.no_grad():
                descent = sum(float((gi.double()*(p0-p).double()).sum())
                              for p, p0, gi in zip(model.parameters(), params_before, g)
                              if gi is not None)
                loss_decrease = loss_before-float(w.split_losses(model, rows)[0])
            wr.require(math.isfinite(descent) and math.isfinite(loss_decrease), "nonfinite trial")
            trials[weight] = {"descent": descent, "loss_decrease": loss_decrease}
    finally:
        model.load_state_dict(before)
        optimizer.load_state_dict(copy.deepcopy(opt_before))
        optimizer.zero_grad(set_to_none=True)
    return trials


def fresh_data(profile, root=wr.ROOT):
    p = PROFILES[profile]
    excluded = set()
    if profile == "pilot":
        history = wr.historical_ids(root)
        excluded.update(history)
        prior = wr.PROFILES["pilot"]
        for seed in confirmation.PILOT_SEEDS:
            excluded.update(confirmation.ids(wr.panel(seed, prior["count"], prior["eval_count"], history)))
        for rows in confirmation.panels(root).values():
            excluded.update(confirmation.ids(rows))
        excluded.update(confirmation.ids(w.fresh_data("pilot", root)))
    return wr.panel(p["data_seed"], p["count"], p["eval_count"], excluded)


def run(family, profile, out, *, root=wr.ROOT):
    import torch

    from .lsa_wr01_model import ScheduledTransformer, cost_counts, evaluate

    wr.require(family in w.FAMILIES and profile in PROFILES, "registered cell")
    p = PROFILES[profile]
    source = wr.read(root/"reports/lsa_wr01/round1"/(family+"_frozen.json"))
    arch = source["proposal"]["architecture"]
    wr.validate_arch(arch)
    wr.require(source["identity"]["full_architecture_sha256"] == wr.digest(arch)
               and source["identity"]["pin"] == wr.LSA_PIN, "identity mismatch")
    data = fresh_data(profile, root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"schema": "dg.lsa_wr03b.v1", "family": family, "profile": profile,
                "registration": p, "architecture": arch, "source_frozen_sha256": source["frozen_sha256"],
                "panel": {k: wr.digest(v) for k, v in data.items()}, "arms": ARMS, "grid": GRID,
                "guard": "largest tested coefficient preserving both measured terminal descent and loss decrease",
                "optimizer": "AdamW lr=.001 clip=1", "native_rechecked": False, **wr.CUSTODY}
    wr.write(out/"protocol.json", protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe = wr.baseline_recipe()
    receipts = []
    for seed in p["seeds"]:
        order = list(wr.recipe_indices(data["train"], recipe, max(p["steps"]), 8, seed))
        torch.manual_seed(seed)
        anchor = ScheduledTransformer(arch).state_dict()
        initial = wr.digest({k: v.tolist() for k, v in anchor.items()})
        for arm in ARMS:
            torch.manual_seed(seed)
            model = ScheduledTransformer(arch)
            model.load_state_dict(anchor)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            diag = Counter()
            histogram = Counter()
            costs = Counter()
            start = time.perf_counter()
            for step, indices in enumerate(order, 1):
                model.train()
                rows = [data["train"][i] for i in indices]
                _, g, h, *_ = w.raw_gradients(model, rows)
                trials = trial_grid(model, optimizer, rows, g, h)
                chosen = choose(trials)
                weight = {"terminal": 0., "fixed": .25, "guarded": chosen}[arm]
                ref, actual = trials[0.], trials[weight]
                good_ref = ref["descent"] > 0 and ref["loss_decrease"] >= 0
                loss_bad = actual["loss_decrease"] < ref["loss_decrease"]
                descent_bad = actual["descent"] < ref["descent"]
                diag["eligible_reference"] += int(good_ref)
                diag["directional_sacrifice"] += int(good_ref and descent_bad)
                diag["finite_loss_sacrifice"] += int(good_ref and loss_bad)
                diag["selected_positive"] += int(weight > 0)
                diag["feasible_positive"] += int(chosen > 0)
                diag["weight_sum"] += weight
                diag["counterfactual_steps"] += len(trials)
                histogram[str(weight)] += 1
                if arm == "guarded":
                    wr.require((not good_ref and weight == 0) or
                               (good_ref and not descent_bad and not loss_bad), "guard violation")
                audit.apply(model, optimizer, g, h, weight)
                costs.update(cost_counts(arch, rows))
                if step not in p["steps"]:
                    continue
                ood = evaluate(model, data["ood"], 8)
                dev = evaluate(model, data["dev"], 8)
                row = {"arm": arm, "seed": seed, "step": step, "ood": ood, "dev": dev,
                       "initial_sha256": initial, "order_sha256": wr.digest(order),
                       "nominal_training_cost": dict(costs), "diagnostics": dict(diag),
                       "weight_histogram": dict(histogram), "elapsed_seconds": time.perf_counter()-start,
                       **wr.CUSTODY}
                wr.write(out/f"{arm}-{seed}-{step}.json", row)
                receipts.append(row)
    idx = {(x["arm"], x["seed"], x["step"]): x for x in receipts}
    effects = []
    for seed in p["seeds"]:
        for step in p["steps"]:
            guard = idx["guarded", seed, step]
            for control in ("terminal", "fixed"):
                ref = idx[control, seed, step]
                effects.append({"seed": seed, "step": step, "control": control,
                                "macro_delta": guard["ood"]["macro_accuracy"]-ref["ood"]["macro_accuracy"],
                                "target_delta": guard["ood"]["by_family"][family]-ref["ood"]["by_family"][family]})
    result = {"models": len(ARMS)*len(p["seeds"]), "checkpoints": len(receipts),
              "expected_checkpoints": len(ARMS)*len(p["seeds"])*len(p["steps"]),
              "effects": effects, **wr.CUSTODY}
    wr.write(out/"report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=w.FAMILIES, required=True)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.family, a.profile, a.out)


if __name__ == "__main__":
    main()
