"""WR03: bounded auxiliary-gradient budget with matched CPU controls."""
from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

from . import lsa_wr02 as wr
from . import lsa_wr02_confirmation as confirmation

ARMS = ("terminal", "fixed", "delayed", "budgeted")
FAMILIES = ("belief", "horn")
MAX_WEIGHT = .25
ETA = .90
RATIO_CAP = .50
PROFILES = {
    "smoke": {"steps": (2,), "seeds": (601,), "count": 4, "eval_count": 2, "data_seed": 280200},
    "pilot": {"steps": (100, 300), "seeds": (557, 563, 577, 587), "count": 32,
              "eval_count": 32, "data_seed": 280201},
}


def effective_weight(main_sq, aux_sq, dot, cap=MAX_WEIGHT, eta=ETA, ratio_cap=RATIO_CAP):
    """Preserve eta of raw terminal descent and cap auxiliary gradient norm.

    Guarantee applies to an infinitesimal Euclidean SGD step, not AdamW,
    finite-step loss reduction, or held-out performance.
    """
    vals = (main_sq, aux_sq, dot, cap, eta, ratio_cap)
    if not all(math.isfinite(x) for x in vals) or min(main_sq, aux_sq, cap, ratio_cap) < 0:
        raise ValueError("invalid gradient statistics")
    if not 0 <= eta <= 1:
        raise ValueError("invalid descent fraction")
    if main_sq == 0 or aux_sq == 0:
        return 0.
    bound = min(cap, ratio_cap * math.sqrt(main_sq / aux_sq))
    if dot < 0:
        bound = min(bound, (1-eta)*main_sq/(-dot))
    return bound


def split_losses(model, rows):
    """Replicate WR01 objective's label alignment from one forward pass."""
    import torch
    from torch.nn import functional as F

    from .lsa_wr01_model import batch

    tokens, targets = batch(rows)
    logits = model(tokens)
    final = len(model.visits) - 1
    main = F.cross_entropy(logits[final], targets)
    indices = [j for j, row in enumerate(rows) if row["trace"]]
    aux = []
    if indices:
        for i, out in logits.items():
            if i == final:
                continue
            targets = [rows[j]["trace"][min(len(rows[j]["trace"])-1,
                       math.ceil((i+1)*len(rows[j]["trace"])/len(model.visits))-1)] for j in indices]
            aux.append(F.cross_entropy(out[indices], torch.tensor(targets, device=out.device)))
    return main, sum(aux)/len(aux) if aux else None


def raw_gradients(model, rows):
    import torch

    params = tuple(model.parameters())
    main, aux = split_losses(model, rows)
    if not bool(torch.isfinite(main)) or (aux is not None and not bool(torch.isfinite(aux))):
        raise ValueError("nonfinite objective")
    g = torch.autograd.grad(main, params, allow_unused=True, retain_graph=aux is not None)
    h = torch.autograd.grad(aux, params, allow_unused=True) if aux is not None else (None,)*len(params)
    def sq(grad):
        return sum(float(x.detach().double().square().sum()) for x in grad if x is not None)
    main_sq, aux_sq = sq(g), sq(h)
    dot = sum(float((a.detach().double()*b.detach().double()).sum())
              for a, b in zip(g, h) if a is not None and b is not None)
    wr.require(all(math.isfinite(v) for v in (main_sq, aux_sq, dot)), "nonfinite gradient")
    return params, g, h, main_sq, aux_sq, dot


def weight_for(arm, step, stats):
    if arm == "terminal":
        return 0.
    if arm == "fixed":
        return MAX_WEIGHT
    if arm == "delayed":
        return MAX_WEIGHT if step > 100 else 0.
    if arm == "budgeted":
        return effective_weight(*stats)
    raise ValueError("unknown arm")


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
    return wr.panel(p["data_seed"], p["count"], p["eval_count"], excluded)


def run(family, profile, out, *, root=wr.ROOT):
    import torch
    from torch.nn.utils import clip_grad_norm_

    from .lsa_wr01_model import ScheduledTransformer, cost_counts, evaluate

    wr.require(family in FAMILIES and profile in PROFILES, "registered cell")
    p = PROFILES[profile]
    source = wr.read(root / "reports/lsa_wr01/round1" / (family + "_frozen.json"))
    arch = source["proposal"]["architecture"]
    wr.validate_arch(arch)
    wr.require(source["identity"]["full_architecture_sha256"] == wr.digest(arch)
               and source["identity"]["pin"] == wr.LSA_PIN, "WR01 identity mismatch")
    data = fresh_data(profile, root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"schema": "dg.lsa_wr03.v1", "family": family, "profile": profile,
                "architecture": arch, "source_frozen_sha256": source["frozen_sha256"],
                "panel": {k: wr.digest(v) for k, v in data.items()}, "registration": p,
                "arms": ARMS, "max_weight": MAX_WEIGHT, "eta": ETA, "ratio_cap": RATIO_CAP,
                "optimizer": "AdamW lr=.001 clip=1", "native_rechecked": False, **wr.CUSTODY}
    wr.write(out / "protocol.json", protocol)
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
            cost = Counter()
            diag = Counter()
            t0 = time.perf_counter()
            for step, indices in enumerate(order, 1):
                model.train()
                rows = [data["train"][i] for i in indices]
                optimizer.zero_grad(set_to_none=True)
                params, main, aux, m2, a2, dot = raw_gradients(model, rows)
                weight = weight_for(arm, step, (m2, a2, dot))
                for param, g, h in zip(params, main, aux):
                    param.grad = ((g if g is not None else 0) + weight*h
                                  if h is not None and weight != 0 else g)
                fraction = (m2+weight*dot)/m2 if m2 else None
                ratio = weight*math.sqrt(a2/m2) if m2 else None
                if arm == "budgeted" and fraction is not None:
                    wr.require(fraction >= ETA-1e-9 and ratio <= RATIO_CAP+1e-9,
                               "raw gradient budget violation")
                diag["weight_sum"] += weight
                diag["conflict_steps"] += int(dot < 0)
                diag["active_steps"] += int(weight > 0 and a2 > 0)
                if fraction is not None:
                    diag["descent_fraction_sum"] += fraction
                    diag["defined_fraction_steps"] += 1
                    diag["below_eta_steps"] += int(fraction < ETA-1e-9)
                clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                cost.update(cost_counts(arch, rows))
                if step not in p["steps"]:
                    continue
                train_seconds = time.perf_counter()-t0
                ood = evaluate(model, data["ood"], 8)
                dev = evaluate(model, data["dev"], 8)
                row = {"arm": arm, "seed": seed, "step": step, "ood": ood, "dev": dev,
                       "initial_sha256": initial, "order_sha256": wr.digest(order),
                       "cost": dict(cost), "gradient_diagnostics": dict(diag),
                       "elapsed_seconds_including_prior_evals": train_seconds, **wr.CUSTODY}
                wr.write(out / f"{arm}-{seed}-{step}.json", row)
                receipts.append(row)
    by = {(row["arm"], row["seed"], row["step"]): row for row in receipts}
    effects = []
    for arm in ARMS[1:]:
        for step in p["steps"]:
            for seed in p["seeds"]:
                row = by[(arm, seed, step)]
                for control in ("terminal", "fixed", "delayed"):
                    if arm == control:
                        continue
                    base = by[(control, seed, step)]
                    effects.append({"arm": arm, "control": control, "step": step, "seed": seed,
                                    "macro_delta": row["ood"]["macro_accuracy"]-base["ood"]["macro_accuracy"],
                                    "target_delta": row["ood"]["by_family"][family]-base["ood"]["by_family"][family]})
    result = {"models": len(ARMS)*len(p["seeds"]), "checkpoints": len(receipts),
              "expected_checkpoints": len(ARMS)*len(p["seeds"])*len(p["steps"]),
              "effects": effects, **wr.CUSTODY}
    wr.write(out / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.family, a.profile, a.out)


if __name__ == "__main__":
    main()
