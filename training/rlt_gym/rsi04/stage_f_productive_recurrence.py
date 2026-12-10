"""Stage F: Productive internal recurrence — V(x, R) marginal-utility routing with feature acquisition costs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from datagoblin.training_gym.rlt_gym.tasks import FAMILIES

VISIT_COSTS = {1: 14.0, 2: 24.0, 3: 34.0, 4: 44.0}
DELTA_COST = 10.0  # Exact incremental physical block visits per additional core loop (10 core blocks)


def _extract_feature_sets(rec: dict[str, Any], r_cur: int) -> dict[str, list[float]]:
    """Extract feature vectors available AT depth `r_cur` (strictly respecting causal feature acquisition!)."""
    rk = f"R{r_cur}"
    cur = rec["by_R"][rk]
    fam_oh = [1.0 if rec["family"] == f else 0.0 for f in FAMILIES]
    ent = [float(cur["cand_entropy"]), float(cur["boundary_entropy"])]
    mar = [float(cur["cand_margin"]), float(cur["boundary_margin"])]
    ptok = float(rec["prompt_tokens"]) / 128.0

    # BPD loop-state geometry: displacement features ONLY exist if r_cur >= 2 (meaning R2 was already paid!)
    if r_cur >= 2:
        dk = f"R{r_cur - 1}_to_R{r_cur}"
        disp = rec["displacements"][dk]
        bpd_geom = [
            float(cur["cand_entropy"]),
            float(cur["cand_margin"]),
            float(cur["boundary_entropy"]),
            float(cur["boundary_margin"]),
            float(disp["prob_tv"]),
            float(disp["prob_kl"]),
            float(disp["score_l2"]),
            float(disp["entropy_delta"]),
            float(disp["margin_delta"]),
            ptok,
        ]
    else:
        # At R=1, only R=1 logit geometry is observable without paying for R=2!
        bpd_geom = [
            float(cur["cand_entropy"]),
            float(cur["cand_margin"]),
            float(cur["boundary_entropy"]),
            float(cur["boundary_margin"]),
            ptok,
        ]

    return {
        "family_only": fam_oh,
        "entropy": ent,
        "margin": mar,
        "bpd_raw": bpd_geom,
        "bpd": [*bpd_geom, *fam_oh],
    }


def _residualize_against_family(
    x_geom_train: torch.Tensor,
    x_fam_train: torch.Tensor,
    x_geom_eval: torch.Tensor,
    x_fam_eval: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project out the OLS linear span of `family_only` from BPD features (strictly fitted on train fold)."""
    # Add tiny ridge for numerical stability
    eye = torch.eye(x_fam_train.shape[1]) * 1e-4
    coef = torch.linalg.solve(x_fam_train.T @ x_fam_train + eye, x_fam_train.T @ x_geom_train)
    return x_geom_train - x_fam_train @ coef, x_geom_eval - x_fam_eval @ coef


def _fit_ridge(
    x_tr: torch.Tensor, y_tr: torch.Tensor, l2: float = 2.0
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    xn = (x_tr - mean) / std
    y_mean = float(y_tr.mean().item())
    eye = torch.eye(xn.shape[1])
    w = torch.linalg.solve(xn.T @ xn + l2 * eye, xn.T @ (y_tr - y_mean))
    return w, y_mean, mean, std


def _pred_ridge(x: torch.Tensor, w: torch.Tensor, y_mean: float, mean: torch.Tensor, std: torch.Tensor) -> list[float]:
    xn = (x - mean) / std
    return (xn @ w + y_mean).tolist()


def _spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return 0.0

    def _ranks(xs: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: xs[i])
        r = [0.0] * n
        for rank, idx in enumerate(order):
            r[idx] = float(rank)
        return r

    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return round(num / den, 6) if den > 1e-12 else 0.0


def evaluate_controller_pareto(
    records: list[dict[str, Any]],
    preds_by_r: dict[int, list[float]],
    *,
    min_start_r: int = 1,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Simulate sequential R=1->2->3->4 halting, strictly charging `min_start_r` acquisition cost!

    If a controller requires R1->R2 displacement features to make its first routing decision,
    `min_start_r` MUST be 2 (so every root pays at least R=2's 24 visits before routing to R=3/4).
    """
    n = len(records)
    if thresholds is None:
        all_v = [v for r in range(min_start_r, 4) for v in preds_by_r[r]]
        qs = sorted(all_v)
        thresholds = [-1e9] + [qs[int(q * (len(qs) - 1))] for q in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95)] + [1e9]

    pareto = []
    for tau in thresholds:
        exp_acc = 0.0
        greedy_acc = 0.0
        total_visits = 0.0
        total_cpu_s = 0.0
        depth_counts = {1: 0, 2: 0, 3: 0, 4: 0}

        for i, rec in enumerate(records):
            r_stop = min_start_r
            while r_stop < 4:
                if preds_by_r[r_stop][i] > tau:
                    r_stop += 1
                else:
                    break
            depth_counts[r_stop] += 1
            entry = rec["by_R"][f"R{r_stop}"]
            exp_acc += float(entry["gold_prob"])
            greedy_acc += float(entry["greedy_correct"])
            # Cumulative cost of evaluating the sequence up to r_stop:
            # In a looped transformer with adaptive early halting, executing up to depth R costs
            # exactly R's visits (14/24/34/44) per token — ONE forward pass stopped at R!
            total_visits += float(entry["visits"])
            total_cpu_s += float(entry["cpu_s"])

        pareto.append(
            {
                "threshold_tau": round(tau, 6) if abs(tau) < 1e8 else ("always_continue" if tau < 0 else "always_halt"),
                "min_start_r_charged": min_start_r,
                "mean_visits_per_token": round(sum(VISIT_COSTS[r] * c for r, c in depth_counts.items()) / n, 3),
                "depth_histogram": {f"R{r}": depth_counts[r] for r in (1, 2, 3, 4)},
                "expected_acc": round(exp_acc / n, 6),
                "greedy_acc": round(greedy_acc / n, 6),
                "total_visits": int(total_visits),
                "total_cpu_s": round(total_cpu_s, 4),
            }
        )
    return pareto


def run_stage_f_productive(
    *,
    stage_b_dir: Path,
    out_path: Path,
    checkpoint_label: str = "aleph_400m",
    seed: int = 20261202,
) -> dict[str, Any]:
    """Fit and cross-validate V(x, R) marginal-utility controllers on Stage B's paired 64-root R=1..4 data."""
    priv_path = Path(stage_b_dir) / f"ladder_{checkpoint_label}_private.json"
    data = json.loads(priv_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = data["root_records"]
    n = len(records)

    # Exact target: V(x, R) = (E[acc(x, R+1)] - E[acc(x, R)]) / DeltaCost(R -> R+1)
    true_v: dict[int, list[float]] = {}
    for r in (1, 2, 3):
        true_v[r] = [
            (float(rec["by_R"][f"R{r + 1}"]["gold_prob"]) - float(rec["by_R"][f"R{r}"]["gold_prob"])) / DELTA_COST
            for rec in records
        ]

    # Deterministic 4-fold out-of-sample CV across the 64 paired roots (16 held-out roots per fold)
    rng = random.Random(seed + 41)
    idxs = list(range(n))
    rng.shuffle(idxs)
    folds = [idxs[k::4] for k in range(4)]

    controller_names = (
        "family_only",
        "entropy",
        "margin",
        "bpd_r1_free",  # R1-observable geometry at R=1, displacement at R>=2 (no forced R2 cost)
        "bpd_displacement_r2",  # Uses R1->R2 displacement -> MUST pay R=2 acquisition cost (min_start_r=2)!
        "residualized_bpd",  # BPD features strictly orthogonalized against family_only!
        "shuffled_geometry",  # Permuted BPD features (causal negative control)
        "oracle",  # Exact ground-truth V(x, R) upper bound
    )
    oof_preds: dict[str, dict[int, list[float]]] = {
        name: {r: [0.0] * n for r in (1, 2, 3)} for name in controller_names
    }

    for r in (1, 2, 3):
        feats = [_extract_feature_sets(rec, r) for rec in records]
        y_all = torch.tensor(true_v[r], dtype=torch.float32)

        for fold in folds:
            val_set = set(fold)
            tr_idx = [i for i in range(n) if i not in val_set]
            va_idx = fold
            y_tr = y_all[tr_idx]

            # Simple feature controllers
            for cname, fkey in (
                ("family_only", "family_only"),
                ("entropy", "entropy"),
                ("margin", "margin"),
                ("bpd_r1_free", "bpd"),
                ("bpd_displacement_r2", "bpd"),
            ):
                x_tr = torch.tensor([feats[i][fkey] for i in tr_idx], dtype=torch.float32)
                x_va = torch.tensor([feats[i][fkey] for i in va_idx], dtype=torch.float32)
                w, ym, mu, sd = _fit_ridge(x_tr, y_tr)
                preds = _pred_ridge(x_va, w, ym, mu, sd)
                for i, p in zip(va_idx, preds, strict=True):
                    oof_preds[cname][r][i] = p

            # Residualized BPD: project out family_only linearly on train fold only
            xg_tr = torch.tensor([feats[i]["bpd_raw"] for i in tr_idx], dtype=torch.float32)
            xf_tr = torch.tensor([feats[i]["family_only"] for i in tr_idx], dtype=torch.float32)
            xg_va = torch.tensor([feats[i]["bpd_raw"] for i in va_idx], dtype=torch.float32)
            xf_va = torch.tensor([feats[i]["family_only"] for i in va_idx], dtype=torch.float32)
            res_tr, res_va = _residualize_against_family(xg_tr, xf_tr, xg_va, xf_va)
            w_r, ym_r, mu_r, sd_r = _fit_ridge(res_tr, y_tr)
            for i, p in zip(va_idx, _pred_ridge(res_va, w_r, ym_r, mu_r, sd_r), strict=True):
                oof_preds["residualized_bpd"][r][i] = p

            # Shuffled geometry causal control
            perm = list(tr_idx)
            rng.shuffle(perm)
            xs_tr = torch.tensor([feats[i]["bpd_raw"] for i in perm], dtype=torch.float32)
            w_s, ym_s, mu_s, sd_s = _fit_ridge(xs_tr, y_tr)
            for i, p in zip(va_idx, _pred_ridge(xg_va, w_s, ym_s, mu_s, sd_s), strict=True):
                oof_preds["shuffled_geometry"][r][i] = p

            # Oracle upper bound
            for i in va_idx:
                oof_preds["oracle"][r][i] = true_v[r][i]

    # Summarize fixed-depth baselines R=1, 2, 3, 4
    fixed_depths = {}
    for r in (1, 2, 3, 4):
        rk = f"R{r}"
        fixed_depths[rk] = {
            "visits_per_token": VISIT_COSTS[r],
            "expected_acc": round(sum(rec["by_R"][rk]["gold_prob"] for rec in records) / n, 6),
            "greedy_acc": round(sum(rec["by_R"][rk]["greedy_correct"] for rec in records) / n, 6),
            "total_visits": sum(rec["by_R"][rk]["visits"] for rec in records),
            "total_cpu_s": round(sum(rec["by_R"][rk]["cpu_s"] for rec in records), 4),
        }

    # Summarize per-controller predictive quality & full Pareto frontiers (strictly charging acquisition cost!)
    ctrl_results: dict[str, Any] = {}
    for cname in controller_names:
        min_r = 2 if cname == "bpd_displacement_r2" else 1
        per_step_metrics = {}
        for r in (1, 2, 3):
            ys = true_v[r]
            ps = oof_preds[cname][r]
            mse = sum((y - p) ** 2 for y, p in zip(ys, ps, strict=True)) / n
            # Direction accuracy: predicting sign(V(x, R) > 0)
            sign_acc = sum(int((y > 0) == (p > 0)) for y, p in zip(ys, ps, strict=True)) / n
            per_step_metrics[f"R{r}_to_R{r + 1}"] = {
                "mean_true_V": round(sum(ys) / n, 6),
                "positive_fraction": round(sum(1 for y in ys if y > 0) / n, 6),
                "mse": round(mse, 8),
                "spearman_rho": _spearman(ys, ps),
                "sign_acc": round(sign_acc, 6),
            }
        pareto = evaluate_controller_pareto(records, oof_preds[cname], min_start_r=min_r)
        # Find best accuracy on the Pareto curve and lowest-cost point matching R=2 expected accuracy
        best_pt = max(pareto, key=lambda pt: (pt["expected_acc"], -pt["mean_visits_per_token"]))
        ctrl_results[cname] = {
            "min_start_r_charged": min_r,
            "feature_acquisition_note": (
                "Charged mandatory R=2 (24 visits/tok) acquisition cost before reading R1->R2 displacement"
                if min_r == 2
                else "Starts routing at R=1 (14 visits/tok) using only R=1 observable signals"
            ),
            "per_transition_oof_metrics": per_step_metrics,
            "best_expected_acc_point": best_pt,
            "pareto_frontier": pareto,
        }

    receipt = {
        "schema": "dg-rsi-04.stage_f_productive_recurrence.v1",
        "checkpoint": checkpoint_label,
        "roots": n,
        "cv_folds": 4,
        "utility_definition": "V(x, R) = (E[acc(x, R+1)] - E[acc(x, R)]) / DeltaVisits(R -> R+1)",
        "fixed_depth_baselines": fixed_depths,
        "controllers": ctrl_results,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[Stage F] Productive recurrence COMPLETE ({checkpoint_label}, N={n}) | "
        f"R1={fixed_depths['R1']['expected_acc']:.4f} R2={fixed_depths['R2']['expected_acc']:.4f} "
        f"R3={fixed_depths['R3']['expected_acc']:.4f} R4={fixed_depths['R4']['expected_acc']:.4f} | "
        f"oracle_best={ctrl_results['oracle']['best_expected_acc_point']['expected_acc']:.4f} "
        f"bpd_r1_best={ctrl_results['bpd_r1_free']['best_expected_acc_point']['expected_acc']:.4f}",
        flush=True,
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, default="aleph_400m")
    args = parser.parse_args()
    run_stage_f_productive(stage_b_dir=args.stage_b_dir, out_path=args.out, checkpoint_label=args.checkpoint)


if __name__ == "__main__":
    main()
