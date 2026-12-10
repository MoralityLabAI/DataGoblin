"""GoblinBench v3 metrics: dual-order invariance, Pareto budgets, regret, and paired CIs."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from fractions import Fraction
from typing import Any

BUDGET_THRESHOLDS = (512, 1024, 2048, 4096)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute comprehensive GoblinBench v3 metrics for one evaluated arm."""
    if not rows:
        return {"presentations": 0, "roots": 0}
    n = len(rows)
    correct = sum(int(bool(r["correct"])) for r in rows)
    clean = sum(int(bool(r["clean"])) for r in rows)
    wrong_completed = sum(int(bool(r.get("wrong_completed", r["clean"] and not r["correct"]))) for r in rows)
    truncated = sum(int(not bool(r["clean"])) for r in rows)
    tot_gen = sum(int(r["generated_tokens"]) for r in rows)
    tot_prompt = sum(int(r.get("prompt_tokens", 0)) for r in rows)

    regrets = [float(Fraction(r["regret"])) for r in rows if r.get("regret") is not None]
    # Group by root for dual-order invariance.
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[r["root"]].append(r)
    both_ok = sum(1 for grp in by_root.values() if all(bool(x["correct"]) for x in grp))
    order_flip = sum(
        1
        for grp in by_root.values()
        if len(grp) >= 2 and any(bool(x["correct"]) for x in grp) and not all(bool(x["correct"]) for x in grp)
    )

    budget_curve = {
        f"le_{cap}": sum(1 for r in rows if bool(r["correct"]) and int(r["generated_tokens"]) <= cap)
        for cap in BUDGET_THRESHOLDS
    }
    budget_rates = {k: v / n for k, v in budget_curve.items()}

    by_family: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fam_groups[r["family"]].append(r)
    for fam, frows in sorted(fam_groups.items()):
        f_roots: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in frows:
            f_roots[r["root"]].append(r)
        f_corr = sum(int(bool(r["correct"])) for r in frows)
        f_gen = sum(int(r["generated_tokens"]) for r in frows)
        f_reg = [float(Fraction(r["regret"])) for r in frows if r.get("regret") is not None]
        by_family[fam] = {
            "presentations": len(frows),
            "roots": len(f_roots),
            "correct": f_corr,
            "accuracy": f_corr / len(frows),
            "both_orders_correct": sum(1 for g in f_roots.values() if all(bool(x["correct"]) for x in g)),
            "both_orders_rate": sum(1 for g in f_roots.values() if all(bool(x["correct"]) for x in g)) / len(f_roots),
            "wrong_completed": sum(int(bool(r["clean"] and not r["correct"])) for r in frows),
            "truncated": sum(int(not bool(r["clean"])) for r in frows),
            "mean_gen_tokens": f_gen / len(frows),
            "exact_per_1k_comp_tokens": (1000.0 * f_corr / f_gen) if f_gen > 0 else 0.0,
            "mean_valid_regret": _mean(f_reg),
            "le_1024": sum(1 for r in frows if bool(r["correct"]) and int(r["generated_tokens"]) <= 1024),
            "le_2048": sum(1 for r in frows if bool(r["correct"]) and int(r["generated_tokens"]) <= 2048),
        }

    return {
        "presentations": n,
        "roots": len(by_root),
        "correct": correct,
        "accuracy": correct / n,
        "both_orders_correct": both_ok,
        "both_orders_rate": both_ok / len(by_root),
        "order_flips": order_flip,
        "clean": clean,
        "wrong_completed": wrong_completed,
        "truncated": truncated,
        "total_prompt_tokens": tot_prompt,
        "total_gen_tokens": tot_gen,
        "mean_gen_tokens": tot_gen / n,
        "exact_per_1k_comp_tokens": (1000.0 * correct / tot_gen) if tot_gen > 0 else 0.0,
        "mean_valid_regret": _mean(regrets),
        "budget_curve_counts": budget_curve,
        "budget_curve_rates": budget_rates,
        "by_family": by_family,
    }


def _exact_mcnemar_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_comparison(
    cand_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Root-clustered paired bootstrap & exact McNemar comparison (candidate minus baseline)."""
    key_c = {(r["root"], int(r.get("order", 0))): r for r in cand_rows}
    key_b = {(r["root"], int(r.get("order", 0))): r for r in base_rows}
    shared_keys = sorted(set(key_c) & set(key_b))
    if not shared_keys:
        raise ValueError("no matched (root, order) pairs")

    by_root: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for k in shared_keys:
        by_root[k[0]].append((key_c[k], key_b[k]))
    roots = sorted(by_root)

    # Root-level metrics (keeping both orders clustered together inside each root).
    root_acc_delta: list[float] = []
    root_both_delta: list[float] = []
    root_tok_cand: list[int] = []
    root_tok_base: list[int] = []
    root_wins = 0
    root_losses = 0
    pres_wins = 0
    pres_losses = 0
    for root in roots:
        pairs = by_root[root]
        c_acc = sum(int(bool(c["correct"])) for c, _ in pairs) / len(pairs)
        b_acc = sum(int(bool(b["correct"])) for _, b in pairs) / len(pairs)
        root_acc_delta.append(c_acc - b_acc)
        c_both = int(all(bool(c["correct"]) for c, _ in pairs))
        b_both = int(all(bool(b["correct"]) for _, b in pairs))
        root_both_delta.append(float(c_both - b_both))
        if c_both > b_both:
            root_wins += 1
        elif c_both < b_both:
            root_losses += 1
        for c, b in pairs:
            if bool(c["correct"]) and not bool(b["correct"]):
                pres_wins += 1
            elif bool(b["correct"]) and not bool(c["correct"]):
                pres_losses += 1
        root_tok_cand.append(sum(int(c["generated_tokens"]) for c, _ in pairs))
        root_tok_base.append(sum(int(b["generated_tokens"]) for _, b in pairs))

    rng = random.Random(seed)
    g = len(roots)
    boot_acc: list[float] = []
    boot_both: list[float] = []
    boot_tok_ratio: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(g) for _ in range(g)]
        boot_acc.append(sum(root_acc_delta[i] for i in idxs) / g)
        boot_both.append(sum(root_both_delta[i] for i in idxs) / g)
        tc = sum(root_tok_cand[i] for i in idxs)
        tb = sum(root_tok_base[i] for i in idxs)
        boot_tok_ratio.append(tc / tb if tb > 0 else 1.0)
    boot_acc.sort()
    boot_both.sort()
    boot_tok_ratio.sort()
    lo_i = int(0.025 * n_boot)
    hi_i = min(n_boot - 1, int(0.975 * n_boot))

    tot_c = sum(root_tok_cand)
    tot_b = sum(root_tok_base)
    return {
        "matched_roots": g,
        "matched_presentations": len(shared_keys),
        "presentation_acc_delta": sum(root_acc_delta) / g,
        "presentation_acc_ci95": [boot_acc[lo_i], boot_acc[hi_i]],
        "both_orders_delta": sum(root_both_delta) / g,
        "both_orders_ci95": [boot_both[lo_i], boot_both[hi_i]],
        "root_both_orders_wins": root_wins,
        "root_both_orders_losses": root_losses,
        "root_mcnemar_p": _exact_mcnemar_two_sided(root_wins, root_losses),
        "presentation_wins": pres_wins,
        "presentation_losses": pres_losses,
        "token_ratio_cand_over_base": (tot_c / tot_b) if tot_b > 0 else 1.0,
        "token_ratio_ci95": [boot_tok_ratio[lo_i], boot_tok_ratio[hi_i]],
        "token_savings_pct": (100.0 * (1.0 - tot_c / tot_b)) if tot_b > 0 else 0.0,
    }
