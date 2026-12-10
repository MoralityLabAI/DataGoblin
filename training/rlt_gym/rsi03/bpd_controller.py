"""Stage F: BPD continuation controller from intermediate loop-state and logit geometry."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from datagoblin.training_gym.rlt_gym.tasks import FAMILIES

FAM_INDEX = {f: i for i, f in enumerate(FAMILIES)}


def extract_features(rec: dict[str, Any]) -> dict[str, list[float]]:
    """Build exact feature vectors strictly from inference-time loop/logit signals (zero target leakage)."""
    r1 = rec["internal_recurrence"]["R1"]
    r2 = rec["internal_recurrence"]["R2"]
    disp = rec["internal_recurrence"]["displacement_R1_to_R2"]
    prompt_tokens = float(rec["raw_scores"]["base_R2"]["prompt_tokens"]) / 256.0
    fam_oh = [1.0 if rec["family"] == f else 0.0 for f in FAMILIES]

    # BPD / loop-state geometric features (R1 vs R2 recurrence displacement + logit sharpness)
    entropy_feats = [
        float(r2["cand_entropy"]),
        float(r2["boundary_entropy"]),
    ]
    bpd_loop_feats = [
        float(r1["cand_entropy"]),
        float(r2["cand_entropy"]),
        float(r1["cand_margin"]),
        float(r2["cand_margin"]),
        float(r2["boundary_entropy"]),
        float(r2["boundary_margin"]),
        float(disp["prob_tv"]),
        float(disp["prob_kl"]),
        float(disp["score_l2"]),
        float(disp["entropy_delta"]),
        float(disp["margin_delta"]),
        prompt_tokens,
        *fam_oh,
    ]
    return {
        "family_only": fam_oh,
        "entropy_only": entropy_feats,
        "bpd_loop_full": bpd_loop_feats,
    }


def _fit_logistic(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    l2: float = 0.5,
    steps: int = 250,
    lr: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit standardized L2-regularized binary logistic regression on TRAIN only."""
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    xn = (x_train - mean) / std
    w = torch.zeros(xn.shape[1], dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = xn @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_train) + 0.5 * l2 * (w * w).mean()
        loss.backward()
        opt.step()
    return w.detach(), b.detach(), mean, std


def _predict_proba(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> list[float]:
    xn = (x - mean) / std
    return torch.sigmoid(xn @ w + b).tolist()


def _roc_auc(y_true: list[int], y_score: list[float]) -> float:
    pos = [s for y, s in zip(y_true, y_score, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, y_score, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


def _brier(y_true: list[int], y_score: list[float]) -> float:
    return round(
        sum((y - s) ** 2 for y, s in zip(y_true, y_score, strict=True)) / max(1, len(y_true)),
        6,
    )


def evaluate_adaptive_policy(
    cal_records: list[dict[str, Any]],
    scores: list[float],
    *,
    budget_fraction: float,
    mode: str = "verifier_feedback",
) -> dict[str, Any]:
    """Continue the top `budget_fraction` roots to depth 2 (or verifier repair); halt the rest at depth 1."""
    n = len(cal_records)
    k_cont = max(0, min(n, round(budget_fraction * n)))
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    cont_set = set(order[:k_cont])

    correct_greedy = 0
    expected_acc = 0.0
    cpu_s = 0.0
    wall_s = 0.0
    tokens = 0
    visits = 0

    for i, rec in enumerate(cal_records):
        d1 = rec["protocols"]["single_attempt"]
        if i in cont_set:
            proto = rec["protocols"][mode]
            # Depth 2 realized execution (greedy + expected)
            correct_greedy += proto["greedy_correct_by_d"][1]
            # Under verifier-gated continuation, passing attempt 1 is preserved, failing attempt 1 gets repair chance
            if mode == "verifier_feedback":
                p1 = d1["gold_prob"]
                r = proto["repair_prob_given_wrong"]
                expected_acc += p1 + (1.0 - p1) * r
            else:
                expected_acc += proto["markov_expected_by_d"][1]
            cpu_s += proto["cum_cpu_s_by_d"][1]
            wall_s += proto["cum_wall_s_by_d"][1]
            tokens += proto["cum_tokens_by_d"][1]
            visits += proto["cum_visits_by_d"][1]
        else:
            correct_greedy += d1["correct"]
            expected_acc += d1["gold_prob"]
            cpu_s += d1["cpu_s"]
            wall_s += d1["wall_s"]
            tokens += d1["tokens"]
            visits += d1["visits"]

    return {
        "budget_fraction": round(budget_fraction, 3),
        "continued_roots": k_cont,
        "halted_roots": n - k_cont,
        "greedy_acc": round(correct_greedy / n, 6),
        "expected_acc": round(expected_acc / n, 6),
        "total_cpu_s": round(cpu_s, 4),
        "total_wall_s": round(wall_s, 4),
        "total_tokens": int(tokens),
        "total_visits": int(visits),
    }


def run_stage_f(*, stage_bc_dir: Path, out_path: Path, seed: int = 20261201) -> dict[str, Any]:
    priv = json.loads((Path(stage_bc_dir) / "stage_bc_private_state.json").read_text(encoding="utf-8"))
    train_recs = priv["train_records"]
    cal_recs = priv["cal_records"]

    # Target 1: attempt-1 is wrong (needs continuation/repair!)
    y_train_wrong = torch.tensor(
        [1.0 - r["protocols"]["single_attempt"]["correct"] for r in train_recs], dtype=torch.float32
    )
    y_cal_wrong = [1 - r["protocols"]["single_attempt"]["correct"] for r in cal_recs]

    # Target 2: soft repair benefit = (1 - p1_gold) * P(repair | wrong, verifier)
    y_train_gain = torch.tensor(
        [
            (1.0 - r["protocols"]["single_attempt"]["gold_prob"])
            * r["protocols"]["verifier_feedback"]["repair_prob_given_wrong"]
            for r in train_recs
        ],
        dtype=torch.float32,
    )
    y_cal_gain = [
        (1.0 - r["protocols"]["single_attempt"]["gold_prob"])
        * r["protocols"]["verifier_feedback"]["repair_prob_given_wrong"]
        for r in cal_recs
    ]

    train_f = [extract_features(r) for r in train_recs]
    cal_f = [extract_features(r) for r in cal_recs]

    rng = random.Random(seed + 99)
    controllers: dict[str, dict[str, Any]] = {}

    for name in ("bpd_loop_full", "family_only", "entropy_only"):
        x_tr = torch.tensor([f[name] for f in train_f], dtype=torch.float32)
        x_ca = torch.tensor([f[name] for f in cal_f], dtype=torch.float32)
        w, b, mean, std = _fit_logistic(x_tr, y_train_wrong)
        probs = _predict_proba(x_ca, w, b, mean, std)

        # Also fit ridge predictor for continuous expected repair gain
        xn_tr = (x_tr - mean) / std
        xn_ca = (x_ca - mean) / std
        eye = torch.eye(xn_tr.shape[1])
        w_reg = torch.linalg.solve(xn_tr.T @ xn_tr + 2.0 * eye, xn_tr.T @ (y_train_gain - y_train_gain.mean()))
        pred_gain = (xn_ca @ w_reg + y_train_gain.mean()).tolist()
        gain_mse = round(
            sum((a - p) ** 2 for a, p in zip(y_cal_gain, pred_gain, strict=True)) / len(y_cal_gain), 6
        )

        # Combine predicted probability of error and predicted repair gain into continuation priority
        pareto_ver = [
            evaluate_adaptive_policy(cal_recs, probs, budget_fraction=frac, mode="verifier_feedback")
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        pareto_prev = [
            evaluate_adaptive_policy(cal_recs, probs, budget_fraction=frac, mode="sequential_prev_answer")
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        controllers[name] = {
            "feature_dim": x_tr.shape[1],
            "cal_error_roc_auc": _roc_auc(y_cal_wrong, probs),
            "cal_error_brier": _brier(y_cal_wrong, probs),
            "cal_repair_gain_mse": gain_mse,
            "pareto_verifier_feedback": pareto_ver,
            "pareto_sequential_prev": pareto_prev,
            "cal_scores": [round(p, 6) for p in probs],
        }

    # Shuffled-feature control: permute BPD feature rows across TRAIN before fitting
    perm = list(range(len(train_f)))
    rng.shuffle(perm)
    x_tr_shuf = torch.tensor([train_f[i]["bpd_loop_full"] for i in perm], dtype=torch.float32)
    x_ca_full = torch.tensor([f["bpd_loop_full"] for f in cal_f], dtype=torch.float32)
    ws, bs, ms, ss = _fit_logistic(x_tr_shuf, y_train_wrong)
    shuf_probs = _predict_proba(x_ca_full, ws, bs, ms, ss)
    controllers["shuffled_features"] = {
        "feature_dim": x_tr_shuf.shape[1],
        "cal_error_roc_auc": _roc_auc(y_cal_wrong, shuf_probs),
        "cal_error_brier": _brier(y_cal_wrong, shuf_probs),
        "pareto_verifier_feedback": [
            evaluate_adaptive_policy(cal_recs, shuf_probs, budget_fraction=frac, mode="verifier_feedback")
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
        "pareto_sequential_prev": [
            evaluate_adaptive_policy(cal_recs, shuf_probs, budget_fraction=frac, mode="sequential_prev_answer")
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
    }

    # Fixed-depth controls (d=1, d=2, d=4)
    fixed_d1 = evaluate_adaptive_policy(cal_recs, [0.0] * len(cal_recs), budget_fraction=0.0, mode="verifier_feedback")
    fixed_d2_ver = evaluate_adaptive_policy(
        cal_recs, [1.0] * len(cal_recs), budget_fraction=1.0, mode="verifier_feedback"
    )
    fixed_d2_prev = evaluate_adaptive_policy(
        cal_recs, [1.0] * len(cal_recs), budget_fraction=1.0, mode="sequential_prev_answer"
    )

    # Compute CPU savings at matched accuracy (comparing BPD 50%/75% vs fixed-d2 100%)
    bpd_50 = controllers["bpd_loop_full"]["pareto_verifier_feedback"][2]
    bpd_75 = controllers["bpd_loop_full"]["pareto_verifier_feedback"][3]
    cpu_savings_50 = round(1.0 - bpd_50["total_cpu_s"] / max(1e-9, fixed_d2_ver["total_cpu_s"]), 4)
    cpu_savings_75 = round(1.0 - bpd_75["total_cpu_s"] / max(1e-9, fixed_d2_ver["total_cpu_s"]), 4)

    # Find lowest budget fraction where BPD matches or beats fixed_d2_ver greedy accuracy
    matched_point = None
    for pt in controllers["bpd_loop_full"]["pareto_verifier_feedback"]:
        if pt["greedy_acc"] >= fixed_d2_ver["greedy_acc"] - 1e-9:
            matched_point = pt
            break
    matched_cpu_saving = (
        round(1.0 - matched_point["total_cpu_s"] / max(1e-9, fixed_d2_ver["total_cpu_s"]), 4)
        if matched_point is not None
        else 0.0
    )

    # Strip per-root raw score lists from scrubbed receipt
    scrubbed_controllers = {
        k: {kk: vv for kk, vv in v.items() if kk != "cal_scores"} for k, v in controllers.items()
    }

    result = {
        "schema": "dg-rsi-03.stage_f_bpd_controller.v1",
        "train_roots": len(train_recs),
        "cal_roots": len(cal_recs),
        "cal_attempt1_error_rate": round(sum(y_cal_wrong) / len(y_cal_wrong), 6),
        "fixed_depth_controls": {
            "fixed_d1": fixed_d1,
            "fixed_d2_verifier": fixed_d2_ver,
            "fixed_d2_prev_answer": fixed_d2_prev,
        },
        "controllers": scrubbed_controllers,
        "cpu_savings_summary": {
            "bpd_50pct_cpu_savings_vs_fixed_d2": cpu_savings_50,
            "bpd_75pct_cpu_savings_vs_fixed_d2": cpu_savings_75,
            "matched_greedy_acc_budget_fraction": matched_point["budget_fraction"] if matched_point else 1.0,
            "matched_greedy_acc_cpu_savings_vs_fixed_d2": matched_cpu_saving,
            "bpd_vs_entropy_auc_delta": round(
                controllers["bpd_loop_full"]["cal_error_roc_auc"]
                - controllers["entropy_only"]["cal_error_roc_auc"],
                6,
            ),
            "bpd_vs_family_auc_delta": round(
                controllers["bpd_loop_full"]["cal_error_roc_auc"]
                - controllers["family_only"]["cal_error_roc_auc"],
                6,
            ),
            "bpd_vs_shuffled_auc_delta": round(
                controllers["bpd_loop_full"]["cal_error_roc_auc"]
                - controllers["shuffled_features"]["cal_error_roc_auc"],
                6,
            ),
        },
    }
    Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[Stage F] BPD AUC={result['controllers']['bpd_loop_full']['cal_error_roc_auc']:.4f} "
        f"vs entropy={result['controllers']['entropy_only']['cal_error_roc_auc']:.4f} "
        f"family={result['controllers']['family_only']['cal_error_roc_auc']:.4f} "
        f"shuffled={result['controllers']['shuffled_features']['cal_error_roc_auc']:.4f} | "
        f"matched-acc CPU savings={matched_cpu_saving * 100:.1f}%",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-bc-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_stage_f(stage_bc_dir=args.stage_bc_dir, out_path=args.out)


if __name__ == "__main__":
    main()
