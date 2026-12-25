#!/usr/bin/env python3
"""EBR-TOY-02 Full CPU Qualification Harness.

Trains all 4 parameter-matched models natively on CPU across 3 independent seeds:
  - EBR_native_sxm (full EBR + SXM multi-trajectory training + contrastive decoy shaping)
  - EBR_no_sxm_single_traj (single-trajectory CE ablation without SXM / contrastive shaping)
  - CTRL_matched_recurrent_ce (parameter- and step-matched non-energy recurrent CE)
  - CTRL_matched_feedforward_ce (parameter-matched single-step feedforward CE)

Evaluates on strictly disjoint N_heldout = 64 unseen Stagecraft roots (plus N_dev = 64
exclusively for checkpoint selection, threshold calibration, probe fitting, and EvalMath
preflight planning — zero refit on heldout):
  A) Accuracy, multi-solution mode coverage, decoy false-consistency rate, and directly
     measured CPU inference wall-clock latency isolating eager autograd grad_z E cost.
  B) Correctness vs. stationarity 2x2 audit (dev-calibrated tau on ||grad_M E|| and eta
     on E_T), exposing Stationary & Wrong false-consistency attractors and P(Wrong | Stat & Low-E).
  C) Dev-fitted logistic observer reliability audit (base, +energy, +shuffled_energy,
     +local_deficit) with AUROC, Brier, 10-bin ECE, selective risk at {50,60,70,80}%
     coverage, paired root-bootstrap 95% CIs, and exact sign tests.
  D) Non-compensatory MAM-02 3D frontier (with and without exact symbolic oracle) and
     unmodified pinned EvalMath preflight CLI (--strict --report) receipts.

Writes `receipts/ebr_toy02_qualification.json` and `receipts/evalmath/*.json`.
Strictly CPU-only (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ebr_native_model import (  # noqa: E402
    MatchedFeedforwardCEModel,
    MatchedRecurrentCEModel,
    NativeEBRModel,
    build_matched_model_suite,
    compute_sxm_training_loss,
    multi_solution_smooth_ce,
    parameter_parity_report,
)
from eval_stats import (  # noqa: E402
    binary_auroc,
    holm_bonferroni,
    paired_root_bootstrap_ci,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
from mam02_frontier import (  # noqa: E402
    analyze_mam02_frontier,
    compute_ece_and_brier,
    verify_mam02_rational_witness,
)
from tiny_stagecraft_csp import (  # noqa: E402
    NUM_CHOICES,
    NUM_SCENES,
    StagecraftWorld,
    build_stagecraft_splits,
    check_mode_coverage,
    encode_world,
    exact_symbolic_solve,
    summarize_splits,
    verify_assignment,
)

SEEDS = [42, 137, 2026]
D_MODEL = 16
N_HEADS = 4
N_LAYERS = 1
NUM_STEPS = 4
EPOCHS = 32
BATCH_SIZE = 32
LR = 8e-3
WEIGHT_DECAY = 1e-4
K_TRAJ_TRAIN = 2
K_EVAL_BO = 8
EVALMATH_PREFLIGHT_PINNED_COMMIT = "bc45006d675378ab963aae42dd3270939e25e150"
EVALMATH_PREFLIGHT_EXPECTED_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"


def pack_worlds(worlds: list[StagecraftWorld]) -> dict[str, torch.Tensor]:
    nf = np.stack([encode_world(w)[0] for w in worlds])
    ef = np.stack([encode_world(w)[1] for w in worlds])
    max_sols = max(len(w.valid_solutions) for w in worlds)
    vs = np.zeros((len(worlds), max_sols, NUM_SCENES), dtype=np.int64)
    vm = np.zeros((len(worlds), max_sols), dtype=bool)
    for b, w in enumerate(worlds):
        for m, sol in enumerate(w.valid_solutions):
            vs[b, m] = sol
            vm[b, m] = True
    return {
        "node_feats": torch.tensor(nf, dtype=torch.float32),
        "edge_feats": torch.tensor(ef, dtype=torch.float32),
        "valid_sols": torch.tensor(vs, dtype=torch.long),
        "valid_mask": torch.tensor(vm, dtype=torch.bool),
    }


def deterministic_derangement(n: int, seed: int) -> np.ndarray:
    """Deterministic permutation with zero fixed points (perm[i] != i for all i)."""
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
    return np.roll(np.arange(n), 1)


def extract_confidence_features(logits: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-root output confidence statistics from logits [N, G, 3]."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    sorted_p = np.sort(probs, axis=-1)
    top1 = sorted_p[:, :, -1]
    top2 = sorted_p[:, :, -2]
    margin = top1 - top2
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1)
    return {
        "mean_top1_prob": top1.mean(axis=-1),
        "min_top1_prob": top1.min(axis=-1),
        "mean_margin": margin.mean(axis=-1),
        "mean_entropy": ent.mean(axis=-1),
    }


def evaluate_predictions(worlds: list[StagecraftWorld], preds: np.ndarray) -> dict[str, Any]:
    """Exact symbolic verification over all roots in a split."""
    n = len(worlds)
    exact = np.zeros(n, dtype=np.float64)
    local_sat = np.zeros(n, dtype=np.float64)
    decoy = np.zeros(n, dtype=np.float64)
    vc = np.zeros(n, dtype=np.float64)
    vg = np.zeros(n, dtype=np.float64)
    for i, w in enumerate(worlds):
        v = verify_assignment(w, preds[i])
        exact[i] = 1.0 if v["exact_solved"] else 0.0
        local_sat[i] = 1.0 if v["local_satisfied"] else 0.0
        decoy[i] = 1.0 if v["is_decoy_false_consistent"] else 0.0
        vc[i] = v["local_deficit_vc"]
        vg[i] = v["global_deficit_vg"]
    unique_mask = np.array([not w.is_multi_solution for w in worlds], dtype=bool)
    multi_mask = ~unique_mask
    wrong_mask = exact < 0.5
    return {
        "exact_per_root": exact,
        "local_sat_per_root": local_sat,
        "decoy_per_root": decoy,
        "vc_per_root": vc,
        "vg_per_root": vg,
        "exact_rate": float(exact.mean()),
        "exact_unique_rate": float(exact[unique_mask].mean()) if unique_mask.any() else 0.0,
        "exact_multi_rate": float(exact[multi_mask].mean()) if multi_mask.any() else 0.0,
        "local_sat_rate": float(local_sat.mean()),
        "decoy_rate": float(decoy.mean()),
        "decoy_given_wrong": float(decoy[wrong_mask].mean()) if wrong_mask.any() else 0.0,
        "mean_vc": float(vc.mean()),
        "mean_vg": float(vg.mean()),
    }


def fit_logistic_probe(X_train: np.ndarray, y_train: np.ndarray, l2_reg: float = 1.0) -> dict[str, Any]:
    """Fit L2-regularized logistic regression strictly on dev data (standardization from dev ONLY)."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    d = Xs.shape[1]

    # Guard degenerate single-class dev target cleanly
    if float(y.mean()) <= 0.0 or float(y.mean()) >= 1.0:
        p_const = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        b0 = math.log(p_const / (1.0 - p_const))
        return {"mu": mu, "sd": sd, "w": np.zeros(d, dtype=np.float64), "b": b0}

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Numerically stable binary cross-entropy + L2 penalty on weights (not intercept)
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (l2_reg / len(y)) * np.dot(w, w))
        diff = (p - y) / float(len(y))
        grad_w = Xs.T @ diff + (l2_reg / float(len(y))) * w
        grad_b = float(diff.sum())
        return loss, np.concatenate([grad_w, [grad_b]])

    init_p = np.zeros(d + 1, dtype=np.float64)
    p_bar = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    init_p[d] = math.log(p_bar / (1.0 - p_bar))
    res = minimize(obj_and_grad, init_p, jac=True, method="L-BFGS-B")
    return {"mu": mu, "sd": sd, "w": res.x[:d].copy(), "b": float(res.x[d])}


def predict_logistic_probe(probe: dict[str, Any], X_eval: np.ndarray) -> np.ndarray:
    Xs = (np.asarray(X_eval, dtype=np.float64) - probe["mu"]) / probe["sd"]
    z = np.clip(Xs @ probe["w"] + probe["b"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_selective_risk(y_true: np.ndarray, probs: np.ndarray, coverages: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)) -> dict[str, float]:
    """Selective error rate among the top-k highest-confidence accepted predictions."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    # Deterministic tie-breaking by stable descending sort
    order = np.argsort(-p, kind="mergesort")
    out: dict[str, float] = {}
    for cov in coverages:
        k = max(1, min(n, int(math.ceil(cov * n))))
        sel = order[:k]
        risk = float(1.0 - y[sel].mean())
        out[f"cov_{int(round(cov * 100))}pct"] = risk
    return out


def build_observer_feature_dict(record: dict[str, Any], perm_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Build all 4 observer feature matrices from a model rollout record."""
    base = np.column_stack(
        [
            record["mean_top1_prob"],
            record["min_top1_prob"],
            record["mean_margin"],
            record["mean_entropy"],
            record["last_move_norm"],
            record["steps_used"],
        ]
    )
    e_feats = np.column_stack(
        [
            record["energy_final"],
            record["delta_energy"],
            record["tan_grad_norm_final"],
        ]
    )
    e_shuf = e_feats[perm_idx]
    vc_col = record["vc_per_root"].reshape(-1, 1)
    return {
        "base": base,
        "base_plus_energy": np.hstack([base, e_feats]),
        "base_plus_shuffled_energy": np.hstack([base, e_shuf]),
        "base_plus_local_deficit": np.hstack([base, vc_col]),
    }


def _train_single_seed(
    seed: int,
    train_worlds: list[StagecraftWorld],
    train_pack: dict[str, torch.Tensor],
    dev_worlds: list[StagecraftWorld],
    dev_pack: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.nn.Module], dict[str, Any]]:
    """Train all 4 parameter-matched models for 1 seed with dev-only checkpoint selection."""
    torch.manual_seed(seed)
    suite = build_matched_model_suite(d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, num_steps=NUM_STEPS)
    train_info: dict[str, Any] = {}
    n_train = len(train_worlds)

    for model_name, model in suite.items():
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed * 1000 + abs(hash(model_name)) % 997)
        gen = torch.Generator().manual_seed(seed * 100 + 7)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.1)

        best_dev_exact = -1.0
        best_dev_local = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = EPOCHS
        final_loss_val = 0.0

        for ep in range(1, EPOCHS + 1):
            model.train()
            perm = rng.permutation(n_train)
            ep_losses = []
            for start in range(0, n_train, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                nf_b = train_pack["node_feats"][idx]
                ef_b = train_pack["edge_feats"][idx]
                vs_b = train_pack["valid_sols"][idx]
                vm_b = train_pack["valid_mask"][idx]

                opt.zero_grad(set_to_none=True)
                if model_name == "EBR_native_sxm":
                    assert isinstance(model, NativeEBRModel)
                    pos_list = []
                    neg_list = []
                    for i in idx:
                        w = train_worlds[int(i)]
                        sol = w.valid_solutions[int(rng.integers(0, len(w.valid_solutions)))]
                        pos_list.append(sol)
                        d1 = list(w.decoy_assignments[int(rng.integers(0, len(w.decoy_assignments)))])
                        c1 = list(sol)
                        s1 = int(rng.integers(0, NUM_SCENES))
                        c1[s1] = (c1[s1] + int(rng.integers(1, NUM_CHOICES))) % NUM_CHOICES
                        neg_list.append([d1, c1])
                    pos_y = torch.tensor(pos_list, dtype=torch.long)
                    neg_y = torch.tensor(neg_list, dtype=torch.long)
                    out = compute_sxm_training_loss(
                        model,
                        nf_b,
                        ef_b,
                        vs_b,
                        vm_b,
                        pos_y,
                        neg_y,
                        k_traj=K_TRAJ_TRAIN,
                        noise_scale=0.12,
                        proto_noise_scale=0.08,
                        generator=gen,
                    )
                    loss = out["total_loss"]
                elif model_name == "EBR_no_sxm_single_traj":
                    assert isinstance(model, NativeEBRModel)
                    tr = model.run_descent(
                        nf_b,
                        ef_b,
                        create_graph=True,
                        noise_scale=0.12,
                        compute_final_grad=False,
                        generator=gen,
                    )
                    loss = multi_solution_smooth_ce(tr.logits_final, vs_b, vm_b).mean()
                elif model_name == "CTRL_matched_recurrent_ce":
                    assert isinstance(model, MatchedRecurrentCEModel)
                    r = model.run_recurrence(nf_b, ef_b, noise_scale=0.12, generator=gen)
                    loss = multi_solution_smooth_ce(r["logits_final"], vs_b, vm_b).mean()
                else:
                    assert isinstance(model, MatchedFeedforwardCEModel)
                    r = model(nf_b, ef_b)
                    loss = multi_solution_smooth_ce(r["logits_final"], vs_b, vm_b).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_losses.append(float(loss.item()))
            sched.step()
            final_loss_val = float(np.mean(ep_losses))

            # Dev-only checkpoint selection (zero heldout contact!)
            if ep in (24, 28, EPOCHS):
                model.eval()
                eval_g = torch.Generator().manual_seed(seed * 10 + 99)
                if isinstance(model, NativeEBRModel):
                    tr_d = model.run_descent(
                        dev_pack["node_feats"],
                        dev_pack["edge_feats"],
                        create_graph=False,
                        noise_scale=0.0,
                        generator=eval_g,
                    )
                    dev_preds = tr_d.logits_final.argmax(-1).detach().numpy()
                elif isinstance(model, MatchedRecurrentCEModel):
                    with torch.no_grad():
                        r_d = model.run_recurrence(
                            dev_pack["node_feats"],
                            dev_pack["edge_feats"],
                            noise_scale=0.0,
                            generator=eval_g,
                        )
                        dev_preds = r_d["logits_final"].argmax(-1).numpy()
                else:
                    with torch.no_grad():
                        r_d = model(dev_pack["node_feats"], dev_pack["edge_feats"])
                        dev_preds = r_d["logits_final"].argmax(-1).numpy()
                ev = evaluate_predictions(dev_worlds, dev_preds)
                if (ev["exact_rate"] > best_dev_exact + 1e-12) or (
                    abs(ev["exact_rate"] - best_dev_exact) <= 1e-12 and ev["local_sat_rate"] > best_dev_local
                ):
                    best_dev_exact = ev["exact_rate"]
                    best_dev_local = ev["local_sat_rate"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = ep

        model.load_state_dict(best_state)
        model.eval()
        train_secs = time.perf_counter() - t0
        train_info[model_name] = {
            "train_seconds": float(train_secs),
            "best_dev_epoch": int(best_epoch),
            "best_dev_exact_rate": float(best_dev_exact),
            "best_dev_local_sat_rate": float(best_dev_local),
            "final_train_loss": float(final_loss_val),
        }

    return suite, train_info


def _eval_ebr_split(
    model: NativeEBRModel,
    worlds: list[StagecraftWorld],
    pack: dict[str, torch.Tensor],
    *,
    seed: int,
    split_tag: str,
    tau_adaptive: float | None = None,
) -> dict[str, Any]:
    """Evaluate EBR model in single-sample (k1), adaptive stopping, and best-of-8 modes."""
    model.eval()
    B = len(worlds)
    nf, ef = pack["node_feats"], pack["edge_feats"]
    ctx = model.encode_context(nf, ef)
    tag_offset = 101 if split_tag == "dev" else 202

    # 1. Single-sample deterministic descent (K=1)
    g1 = torch.Generator().manual_seed(seed * 1000 + tag_offset)
    tr1 = model.run_descent_from_ctx(ctx, create_graph=False, noise_scale=0.0, compute_final_grad=True, generator=g1)
    logits1 = tr1.logits_final.detach().numpy()
    preds1 = logits1.argmax(axis=-1)
    ev1 = evaluate_predictions(worlds, preds1)
    conf1 = extract_confidence_features(logits1)
    rec_k1 = {
        **ev1,
        **conf1,
        "preds": preds1,
        "energy_init": tr1.energy_init.detach().numpy(),
        "energy_final": tr1.energy_final.detach().numpy(),
        "delta_energy": (tr1.energy_final - tr1.energy_init).detach().numpy(),
        "tan_grad_norm_final": tr1.tan_grad_norm_final.detach().numpy(),
        "last_move_norm": tr1.last_move_norm.detach().numpy(),
        "steps_used": tr1.steps_used.detach().numpy().astype(np.float64),
    }

    # 2. Best-of-8 noisy parallel trajectories (K=8)
    g8 = torch.Generator().manual_seed(seed * 1000 + tag_offset + 55)
    ctx8 = ctx.repeat_for_k(K_EVAL_BO)
    tr8 = model.run_descent_from_ctx(
        ctx8,
        create_graph=False,
        noise_scale=0.08,
        compute_final_grad=True,
        generator=g8,
    )
    logits8 = tr8.logits_final.detach().numpy().reshape(B, K_EVAL_BO, NUM_SCENES, NUM_CHOICES)
    preds8 = logits8.argmax(axis=-1)  # [B, 8, 6]
    e_init8 = tr8.energy_init.detach().numpy().reshape(B, K_EVAL_BO)
    e_fin8 = tr8.energy_final.detach().numpy().reshape(B, K_EVAL_BO)
    gnorm8 = tr8.tan_grad_norm_final.detach().numpy().reshape(B, K_EVAL_BO)
    move8 = tr8.last_move_norm.detach().numpy().reshape(B, K_EVAL_BO)
    steps8 = tr8.steps_used.detach().numpy().reshape(B, K_EVAL_BO).astype(np.float64)

    # Best-of-8 lowest-energy selection
    best_idx = np.argmin(e_fin8, axis=-1)
    row_idx = np.arange(B)
    preds_bo8 = preds8[row_idx, best_idx]
    logits_bo8 = logits8[row_idx, best_idx]
    ev_bo8 = evaluate_predictions(worlds, preds_bo8)
    conf_bo8 = extract_confidence_features(logits_bo8)
    rec_bo8 = {
        **ev_bo8,
        **conf_bo8,
        "preds": preds_bo8,
        "energy_init": e_init8[row_idx, best_idx],
        "energy_final": e_fin8[row_idx, best_idx],
        "delta_energy": (e_fin8 - e_init8)[row_idx, best_idx],
        "tan_grad_norm_final": gnorm8[row_idx, best_idx],
        "last_move_norm": move8[row_idx, best_idx],
        "steps_used": steps8[row_idx, best_idx],
    }

    # Multi-solution mode coverage across the 8 trajectories
    multi_cov_list = []
    multi_distinct_list = []
    multi_ge2_list = []
    pass_at_8_list = []
    for b, w in enumerate(worlds):
        cands = [preds8[b, k].tolist() for k in range(K_EVAL_BO)]
        mc = check_mode_coverage(w, cands)
        pass_at_8_list.append(1.0 if mc["hit_any_valid"] else 0.0)
        if w.is_multi_solution:
            multi_cov_list.append(mc["mode_coverage_fraction"])
            multi_distinct_list.append(float(mc["n_distinct_modes_found"]))
            multi_ge2_list.append(1.0 if mc["n_distinct_modes_found"] >= 2 else 0.0)
    mode_cov_summary = {
        "pass_at_8_all": float(np.mean(pass_at_8_list)),
        "multi_mode_coverage_fraction": float(np.mean(multi_cov_list)) if multi_cov_list else 0.0,
        "multi_mean_distinct_valid_modes": float(np.mean(multi_distinct_list)) if multi_distinct_list else 0.0,
        "multi_ge2_modes_rate": float(np.mean(multi_ge2_list)) if multi_ge2_list else 0.0,
    }

    # Shuffled-energy control on the EXACT SAME 8 trajectories (instance-permuted sham energy)
    shuf_perm = deterministic_derangement(B, seed * 100 + tag_offset + 7)
    e_sham = e_fin8[shuf_perm]
    sham_idx = np.argmin(e_sham, axis=-1)
    preds_sham = preds8[row_idx, sham_idx]
    ev_sham = evaluate_predictions(worlds, preds_sham)
    rec_sham = {**ev_sham, "preds": preds_sham}

    # Uniform random best-of-8 trajectory selection control on the EXACT SAME 8 trajectories
    rng_rand = np.random.default_rng(seed * 100 + tag_offset + 13)
    rand_idx = rng_rand.integers(0, K_EVAL_BO, size=B)
    preds_rand = preds8[row_idx, rand_idx]
    ev_rand = evaluate_predictions(worlds, preds_rand)
    rec_rand = {**ev_rand, "preds": preds_rand}

    out: dict[str, Any] = {
        "k1": rec_k1,
        "bo8": rec_bo8,
        "shuffled_energy_bo8": rec_sham,
        "random_bo8": rec_rand,
        "mode_coverage": mode_cov_summary,
    }

    # 3. Optional adaptive gradient-norm stopping using dev-calibrated tau
    if tau_adaptive is not None:
        ga = torch.Generator().manual_seed(seed * 1000 + tag_offset)
        tra = model.run_descent_from_ctx(
            ctx,
            create_graph=False,
            noise_scale=0.0,
            adaptive_tau=tau_adaptive,
            compute_final_grad=True,
            generator=ga,
        )
        logits_a = tra.logits_final.detach().numpy()
        preds_a = logits_a.argmax(axis=-1)
        ev_a = evaluate_predictions(worlds, preds_a)
        conf_a = extract_confidence_features(logits_a)
        out["adaptive"] = {
            **ev_a,
            **conf_a,
            "preds": preds_a,
            "energy_init": tra.energy_init.detach().numpy(),
            "energy_final": tra.energy_final.detach().numpy(),
            "delta_energy": (tra.energy_final - tra.energy_init).detach().numpy(),
            "tan_grad_norm_final": tra.tan_grad_norm_final.detach().numpy(),
            "last_move_norm": tra.last_move_norm.detach().numpy(),
            "steps_used": tra.steps_used.detach().numpy().astype(np.float64),
            "mean_steps_used": float(tra.steps_used.float().mean().item()),
        }

    return out


def _eval_recurrent_split(
    model: MatchedRecurrentCEModel,
    worlds: list[StagecraftWorld],
    pack: dict[str, torch.Tensor],
    *,
    seed: int,
    split_tag: str,
) -> dict[str, Any]:
    """Evaluate parameter- & step-matched recurrent CE control in k1 and 8-sample majority modes."""
    model.eval()
    B = len(worlds)
    nf, ef = pack["node_feats"], pack["edge_feats"]
    tag_offset = 101 if split_tag == "dev" else 202

    with torch.no_grad():
        ctx = model.encode_context(nf, ef)
        g1 = torch.Generator().manual_seed(seed * 1000 + tag_offset)
        r1 = model.run_recurrence_from_ctx(ctx, noise_scale=0.0, generator=g1)
        logits1 = r1["logits_final"].numpy()
        preds1 = logits1.argmax(axis=-1)
        ev1 = evaluate_predictions(worlds, preds1)
        conf1 = extract_confidence_features(logits1)
        rec_k1 = {
            **ev1,
            **conf1,
            "preds": preds1,
            "last_move_norm": r1["last_move_norm"].numpy(),
            "steps_used": r1["steps_used"].numpy().astype(np.float64),
        }

        # 8-sample stochastic recurrence + majority vote (and mode coverage)
        g8 = torch.Generator().manual_seed(seed * 1000 + tag_offset + 55)
        r8 = model.run_recurrence_from_ctx(ctx.repeat_for_k(K_EVAL_BO), noise_scale=0.08, generator=g8)
        logits8 = r8["logits_final"].numpy().reshape(B, K_EVAL_BO, NUM_SCENES, NUM_CHOICES)
        preds8 = logits8.argmax(axis=-1)  # [B, 8, 6]
        # Per-root majority vote over full 6-scene assignments (tie-break by mean logit sum)
        preds_maj = np.zeros((B, NUM_SCENES), dtype=np.int64)
        multi_cov_list, multi_dist_list, multi_ge2_list, pass8_list = [], [], [], []
        for b, w in enumerate(worlds):
            counts: dict[tuple[int, ...], int] = {}
            for k in range(K_EVAL_BO):
                t = tuple(int(v) for v in preds8[b, k])
                counts[t] = counts.get(t, 0) + 1
            best_t = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            preds_maj[b] = np.array(best_t, dtype=np.int64)
            mc = check_mode_coverage(w, [preds8[b, k].tolist() for k in range(K_EVAL_BO)])
            pass8_list.append(1.0 if mc["hit_any_valid"] else 0.0)
            if w.is_multi_solution:
                multi_cov_list.append(mc["mode_coverage_fraction"])
                multi_dist_list.append(float(mc["n_distinct_modes_found"]))
                multi_ge2_list.append(1.0 if mc["n_distinct_modes_found"] >= 2 else 0.0)

        ev_maj = evaluate_predictions(worlds, preds_maj)
        rec_maj = {**ev_maj, "preds": preds_maj}
        mode_cov = {
            "pass_at_8_all": float(np.mean(pass8_list)),
            "multi_mode_coverage_fraction": float(np.mean(multi_cov_list)) if multi_cov_list else 0.0,
            "multi_mean_distinct_valid_modes": float(np.mean(multi_dist_list)) if multi_dist_list else 0.0,
            "multi_ge2_modes_rate": float(np.mean(multi_ge2_list)) if multi_ge2_list else 0.0,
        }

    return {"k1": rec_k1, "bo8_maj": rec_maj, "mode_coverage": mode_cov}


def _eval_feedforward_split(
    model: MatchedFeedforwardCEModel,
    worlds: list[StagecraftWorld],
    pack: dict[str, torch.Tensor],
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        r = model(pack["node_feats"], pack["edge_feats"])
        logits = r["logits_final"].numpy()
        preds = logits.argmax(axis=-1)
    ev = evaluate_predictions(worlds, preds)
    conf = extract_confidence_features(logits)
    return {
        **ev,
        **conf,
        "preds": preds,
        "last_move_norm": r["last_move_norm"].numpy(),
        "steps_used": r["steps_used"].numpy().astype(np.float64),
    }


def measure_inference_latency_per_root(
    suite: dict[str, torch.nn.Module],
    worlds: list[StagecraftWorld],
    pack: dict[str, torch.Tensor],
    tau_adaptive: float,
) -> dict[str, Any]:
    """Directly measure per-root (B=1) CPU inference wall-clock latency isolating autograd grad_z E overhead."""
    ebr = suite["EBR_native_sxm"]
    rec = suite["CTRL_matched_recurrent_ce"]
    ff = suite["CTRL_matched_feedforward_ce"]
    assert isinstance(ebr, NativeEBRModel)
    assert isinstance(rec, MatchedRecurrentCEModel)
    assert isinstance(ff, MatchedFeedforwardCEModel)
    ebr.eval()
    rec.eval()
    ff.eval()

    n = len(worlds)
    nf_all, ef_all = pack["node_feats"], pack["edge_feats"]

    # Warmup (excluded from timing)
    for idx in range(min(4, n)):
        nf1, ef1 = nf_all[idx : idx + 1], ef_all[idx : idx + 1]
        _ = ebr.run_descent(nf1, ef1, create_graph=False, noise_scale=0.0)
        with torch.no_grad():
            _ = rec.run_recurrence(nf1, ef1, noise_scale=0.0)
            _ = ff(nf1, ef1)
        _ = exact_symbolic_solve(worlds[idx])

    lat: dict[str, list[float]] = {
        "EBR_native_sxm_k1": [],
        "EBR_native_sxm_fwd_only_no_autograd": [],
        "EBR_native_sxm_adaptive": [],
        "EBR_native_sxm_bo8": [],
        "CTRL_matched_recurrent_ce": [],
        "CTRL_matched_recurrent_ce_bo8_maj": [],
        "CTRL_matched_feedforward_ce": [],
        "ORACLE_exact_symbolic_csp": [],
    }

    for i in range(n):
        nf1, ef1 = nf_all[i : i + 1], ef_all[i : i + 1]

        # 1. EBR k1 full (includes eager autograd grad_z E at every step + final step)
        t0 = time.perf_counter()
        _ = ebr.run_descent(nf1, ef1, create_graph=False, noise_scale=0.0, generator=torch.Generator().manual_seed(i))
        lat["EBR_native_sxm_k1"].append((time.perf_counter() - t0) * 1000.0)

        # 2. EBR pure forward E_fwd ONLY (same T+1 forward passes with torch.no_grad(), isolating autograd overhead!)
        t0 = time.perf_counter()
        with torch.no_grad():
            ctx1 = ebr.encode_context(nf1, ef1)
            z_tmp = ebr.sample_initial_state(1, generator=torch.Generator().manual_seed(i))
            for _ in range(ebr.num_steps + 1):
                _ = ebr.energy_from_ctx(z_tmp, ctx1)
            _ = ebr.decode_logits(z_tmp)
        lat["EBR_native_sxm_fwd_only_no_autograd"].append((time.perf_counter() - t0) * 1000.0)

        # 3. EBR adaptive stopping
        t0 = time.perf_counter()
        _ = ebr.run_descent(
            nf1, ef1, create_graph=False, noise_scale=0.0, adaptive_tau=tau_adaptive, generator=torch.Generator().manual_seed(i)
        )
        lat["EBR_native_sxm_adaptive"].append((time.perf_counter() - t0) * 1000.0)

        # 4. EBR Bo8
        t0 = time.perf_counter()
        ctx_i = ebr.encode_context(nf1, ef1).repeat_for_k(K_EVAL_BO)
        tr8 = ebr.run_descent_from_ctx(ctx_i, create_graph=False, noise_scale=0.08, generator=torch.Generator().manual_seed(i))
        _ = int(torch.argmin(tr8.energy_final).item())
        lat["EBR_native_sxm_bo8"].append((time.perf_counter() - t0) * 1000.0)

        # 5. Matched Recurrent CE k1 (no autograd)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = rec.run_recurrence(nf1, ef1, noise_scale=0.0, generator=torch.Generator().manual_seed(i))
        lat["CTRL_matched_recurrent_ce"].append((time.perf_counter() - t0) * 1000.0)

        # 6. Matched Recurrent CE Bo8 majority
        t0 = time.perf_counter()
        with torch.no_grad():
            ctx_r = rec.encode_context(nf1, ef1).repeat_for_k(K_EVAL_BO)
            _ = rec.run_recurrence_from_ctx(ctx_r, noise_scale=0.08, generator=torch.Generator().manual_seed(i))
        lat["CTRL_matched_recurrent_ce_bo8_maj"].append((time.perf_counter() - t0) * 1000.0)

        # 7. Matched Feedforward CE
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = ff(nf1, ef1)
        lat["CTRL_matched_feedforward_ce"].append((time.perf_counter() - t0) * 1000.0)

        # 8. Exact symbolic CSP oracle
        res_o = exact_symbolic_solve(worlds[i])
        lat["ORACLE_exact_symbolic_csp"].append(float(res_o["elapsed_ms"]))

    means = {k: float(np.mean(v)) for k, v in lat.items()}
    autograd_overhead_ms = means["EBR_native_sxm_k1"] - means["EBR_native_sxm_fwd_only_no_autograd"]
    return {
        "per_root_ms": lat,
        "mean_ms_per_root": means,
        "median_ms_per_root": {k: float(np.median(v)) for k, v in lat.items()},
        "isolated_autograd_grad_z_overhead_ms": float(autograd_overhead_ms),
        "autograd_fraction_of_ebr_k1": float(autograd_overhead_ms / max(1e-9, means["EBR_native_sxm_k1"])),
        "ebr_k1_over_recurrent_ce_ratio": float(means["EBR_native_sxm_k1"] / max(1e-9, means["CTRL_matched_recurrent_ce"])),
        "ebr_k1_over_feedforward_ce_ratio": float(means["EBR_native_sxm_k1"] / max(1e-9, means["CTRL_matched_feedforward_ce"])),
        "ebr_bo8_over_recurrent_bo8_ratio": float(
            means["EBR_native_sxm_bo8"] / max(1e-9, means["CTRL_matched_recurrent_ce_bo8_maj"])
        ),
        "ebr_k1_over_symbolic_oracle_ratio": float(means["EBR_native_sxm_k1"] / max(1e-9, means["ORACLE_exact_symbolic_csp"])),
    }


def stationarity_2x2_audit(
    dev_recs: list[dict[str, Any]],
    held_recs: list[dict[str, Any]],
    quantile: float = 0.75,
) -> dict[str, Any]:
    """Audit Correctness vs. Stationarity 2x2 table using dev-calibrated thresholds (zero heldout refit)."""
    per_seed = []
    agg_grad = {"stat_solved": 0, "stat_wrong": 0, "nonstat_solved": 0, "nonstat_wrong": 0, "stat_wrong_decoy": 0}
    agg_joint = {"stat_lowE_solved": 0, "stat_lowE_wrong": 0, "other_solved": 0, "other_wrong": 0, "stat_lowE_wrong_decoy": 0}
    taus = []
    etas = []

    for s_idx, (dr, hr) in enumerate(zip(dev_recs, held_recs)):
        # Calibrate tau (||grad_M E_T||) and eta (E_T) strictly on dev solved roots
        dev_solved = dr["exact_per_root"] > 0.5
        if dev_solved.any():
            tau = float(np.quantile(dr["tan_grad_norm_final"][dev_solved], quantile))
            eta = float(np.quantile(dr["energy_final"][dev_solved], quantile))
        else:
            tau = float(np.quantile(dr["tan_grad_norm_final"], quantile))
            eta = float(np.quantile(dr["energy_final"], quantile))
        taus.append(tau)
        etas.append(eta)

        h_sol = hr["exact_per_root"] > 0.5
        h_wrong = ~h_sol
        h_decoy = hr["decoy_per_root"] > 0.5
        h_stat = hr["tan_grad_norm_final"] <= tau
        h_low_e = hr["energy_final"] <= eta
        h_joint = h_stat & h_low_e

        g_counts = {
            "stat_solved": int((h_stat & h_sol).sum()),
            "stat_wrong": int((h_stat & h_wrong).sum()),
            "nonstat_solved": int(((~h_stat) & h_sol).sum()),
            "nonstat_wrong": int(((~h_stat) & h_wrong).sum()),
            "stat_wrong_decoy": int((h_stat & h_wrong & h_decoy).sum()),
        }
        j_counts = {
            "stat_lowE_solved": int((h_joint & h_sol).sum()),
            "stat_lowE_wrong": int((h_joint & h_wrong).sum()),
            "other_solved": int(((~h_joint) & h_sol).sum()),
            "other_wrong": int(((~h_joint) & h_wrong).sum()),
            "stat_lowE_wrong_decoy": int((h_joint & h_wrong & h_decoy).sum()),
        }
        for k in agg_grad:
            agg_grad[k] += g_counts[k]
        for k in agg_joint:
            agg_joint[k] += j_counts[k]

        n_stat = g_counts["stat_solved"] + g_counts["stat_wrong"]
        n_joint = j_counts["stat_lowE_solved"] + j_counts["stat_lowE_wrong"]
        n_wrong = int(h_wrong.sum())
        per_seed.append(
            {
                "seed": SEEDS[s_idx],
                "dev_tau_grad": tau,
                "dev_eta_energy": eta,
                "grad_stationarity_2x2": g_counts,
                "joint_stat_lowE_2x2": j_counts,
                "p_wrong_given_stationary": float(g_counts["stat_wrong"] / n_stat) if n_stat > 0 else 0.0,
                "p_wrong_given_stat_and_lowE": float(j_counts["stat_lowE_wrong"] / n_joint) if n_joint > 0 else 0.0,
                "p_stat_and_lowE_given_wrong": float(j_counts["stat_lowE_wrong"] / n_wrong) if n_wrong > 0 else 0.0,
            }
        )

    tot_stat = agg_grad["stat_solved"] + agg_grad["stat_wrong"]
    tot_joint = agg_joint["stat_lowE_solved"] + agg_joint["stat_lowE_wrong"]
    tot_wrong = agg_grad["stat_wrong"] + agg_grad["nonstat_wrong"]
    return {
        "dev_calibration_quantile": quantile,
        "mean_dev_tau_grad": float(np.mean(taus)),
        "mean_dev_eta_energy": float(np.mean(etas)),
        "pooled_3seed_n": int(sum(agg_grad[k] for k in ("stat_solved", "stat_wrong", "nonstat_solved", "nonstat_wrong"))),
        "pooled_grad_stationarity_2x2": agg_grad,
        "pooled_joint_stat_lowE_2x2": agg_joint,
        "pooled_p_wrong_given_stationary": float(agg_grad["stat_wrong"] / tot_stat) if tot_stat > 0 else 0.0,
        "pooled_p_wrong_given_stat_and_lowE": float(agg_joint["stat_lowE_wrong"] / tot_joint) if tot_joint > 0 else 0.0,
        "pooled_p_stat_given_wrong": float(agg_grad["stat_wrong"] / tot_wrong) if tot_wrong > 0 else 0.0,
        "pooled_p_stat_and_lowE_given_wrong": float(agg_joint["stat_lowE_wrong"] / tot_wrong) if tot_wrong > 0 else 0.0,
        "pooled_decoy_share_of_stat_lowE_wrong": (
            float(agg_joint["stat_lowE_wrong_decoy"] / agg_joint["stat_lowE_wrong"])
            if agg_joint["stat_lowE_wrong"] > 0
            else 0.0
        ),
        "per_seed": per_seed,
    }


def observer_reliability_audit(
    dev_recs: list[dict[str, Any]],
    held_recs: list[dict[str, Any]],
    arm_tag: str,
) -> dict[str, Any]:
    """Dev-fitted logistic observer audit evaluated strictly out-of-sample on heldout N=64."""
    probe_names = ("base", "base_plus_energy", "base_plus_shuffled_energy", "base_plus_local_deficit")
    n_held = len(held_recs[0]["exact_per_root"])
    n_dev = len(dev_recs[0]["exact_per_root"])

    per_seed_metrics: dict[str, list[dict[str, Any]]] = {p: [] for p in probe_names}
    per_root_one_minus_brier: dict[str, list[np.ndarray]] = {p: [] for p in probe_names}
    raw_aurocs: dict[str, list[float]] = {
        "raw_neg_energy": [],
        "raw_neg_tan_grad_norm": [],
        "raw_one_minus_vc": [],
        "raw_mean_top1_prob": [],
    }
    # Also compute 4-fold out-of-fold dev 1-Brier strictly on dev N=64 for EvalMath preflight planning!
    dev_oof_1mb: dict[str, list[np.ndarray]] = {p: [] for p in probe_names}

    for s_idx, (dr, hr) in enumerate(zip(dev_recs, held_recs)):
        seed = SEEDS[s_idx]
        dev_perm = deterministic_derangement(n_dev, seed * 31 + 11)
        held_perm = deterministic_derangement(n_held, seed * 31 + 29)
        dev_feats = build_observer_feature_dict(dr, dev_perm)
        held_feats = build_observer_feature_dict(hr, held_perm)
        y_dev = dr["exact_per_root"]
        y_held = hr["exact_per_root"]

        raw_aurocs["raw_neg_energy"].append(binary_auroc(y_held, -hr["energy_final"]))
        raw_aurocs["raw_neg_tan_grad_norm"].append(binary_auroc(y_held, -hr["tan_grad_norm_final"]))
        raw_aurocs["raw_one_minus_vc"].append(binary_auroc(y_held, 1.0 - hr["vc_per_root"]))
        raw_aurocs["raw_mean_top1_prob"].append(binary_auroc(y_held, hr["mean_top1_prob"]))

        for p_name in probe_names:
            probe = fit_logistic_probe(dev_feats[p_name], y_dev, l2_reg=2.0)
            probs = predict_logistic_probe(probe, held_feats[p_name])
            cal = compute_ece_and_brier(y_held, probs, n_bins=10)
            auroc = binary_auroc(y_held, probs)
            sel_risk = compute_selective_risk(y_held, probs)
            one_minus_brier_vec = 1.0 - (probs - y_held) ** 2
            per_root_one_minus_brier[p_name].append(one_minus_brier_vec)
            per_seed_metrics[p_name].append(
                {
                    "seed": seed,
                    "auroc": float(auroc),
                    "brier": float(cal["brier"]),
                    "one_minus_brier": float(1.0 - cal["brier"]),
                    "ece_10bin": float(cal["ece"]),
                    "selective_risk": sel_risk,
                }
            )

            # 4-fold strictly dev-only out-of-fold 1-Brier (for EvalMath pilot planning, zero heldout contact!)
            oof_probs = np.zeros(n_dev, dtype=np.float64)
            for fold in range(4):
                val_mask = (np.arange(n_dev) % 4) == fold
                tr_mask = ~val_mask
                fp = fit_logistic_probe(dev_feats[p_name][tr_mask], y_dev[tr_mask], l2_reg=2.0)
                oof_probs[val_mask] = predict_logistic_probe(fp, dev_feats[p_name][val_mask])
            dev_oof_1mb[p_name].append(1.0 - (oof_probs - y_dev) ** 2)

    probe_summary: dict[str, Any] = {}
    mean_root_1mb: dict[str, list[float]] = {}
    for p_name in probe_names:
        rows = per_seed_metrics[p_name]
        mean_root_vec = np.mean(per_root_one_minus_brier[p_name], axis=0)
        mean_root_1mb[p_name] = [float(x) for x in mean_root_vec]
        probe_summary[p_name] = {
            "mean_auroc": float(np.mean([r["auroc"] for r in rows])),
            "std_auroc": float(np.std([r["auroc"] for r in rows], ddof=1)),
            "mean_brier": float(np.mean([r["brier"] for r in rows])),
            "mean_one_minus_brier": float(np.mean([r["one_minus_brier"] for r in rows])),
            "mean_ece_10bin": float(np.mean([r["ece_10bin"] for r in rows])),
            "mean_selective_risk": {
                cov_k: float(np.mean([r["selective_risk"][cov_k] for r in rows]))
                for cov_k in rows[0]["selective_risk"]
            },
            "per_seed": rows,
        }

    # Paired root-level observer contrasts on heldout N=64 (3-seed averaged per-root 1-Brier)
    contrasts = [
        summarize_paired_contrast(
            f"{arm_tag}: (+energy) - base [1-Brier]",
            mean_root_1mb["base_plus_energy"],
            mean_root_1mb["base"],
            seed=20261225,
        ),
        summarize_paired_contrast(
            f"{arm_tag}: (+energy) - (+shuffled_energy) [1-Brier]",
            mean_root_1mb["base_plus_energy"],
            mean_root_1mb["base_plus_shuffled_energy"],
            seed=20261226,
        ),
        summarize_paired_contrast(
            f"{arm_tag}: (+local_deficit) - base [1-Brier]",
            mean_root_1mb["base_plus_local_deficit"],
            mean_root_1mb["base"],
            seed=20261227,
        ),
        summarize_paired_contrast(
            f"{arm_tag}: (+local_deficit) - (+energy) [1-Brier]",
            mean_root_1mb["base_plus_local_deficit"],
            mean_root_1mb["base_plus_energy"],
            seed=20261228,
        ),
    ]
    adj_ps = holm_bonferroni([c["two_sided_sign_p"] for c in contrasts])
    for c, ap in zip(contrasts, adj_ps):
        c["holm_bonferroni_p"] = float(ap)

    # Also summarize per-root dev OOF vectors for EvalMath preflight
    dev_oof_mean = {p: [float(x) for x in np.mean(dev_oof_1mb[p], axis=0)] for p in probe_names}

    return {
        "arm": arm_tag,
        "raw_signal_aurocs": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "per_seed": [float(x) for x in v]}
            for k, v in raw_aurocs.items()
        },
        "probes": probe_summary,
        "paired_heldout_contrasts_1_minus_brier": contrasts,
        "dev_oof_1_minus_brier_per_root": dev_oof_mean,
    }


def _aggregate_arm_across_seeds(
    seed_recs: list[dict[str, Any]],
    worlds: list[StagecraftWorld],
) -> dict[str, Any]:
    """Aggregate 3-seed metrics AND strict binary 3-seed majority over independent roots."""
    n = len(worlds)
    exact_mat = np.stack([r["exact_per_root"] for r in seed_recs], axis=0)  # [3, N]
    local_mat = np.stack([r["local_sat_per_root"] for r in seed_recs], axis=0)
    decoy_mat = np.stack([r["decoy_per_root"] for r in seed_recs], axis=0)

    # Strict binary 3-seed majority vector per root (exact k/N multiples!)
    maj_exact = (exact_mat.sum(axis=0) >= 2.0).astype(np.float64)
    maj_decoy = (decoy_mat.sum(axis=0) >= 2.0).astype(np.float64)

    return {
        "exact_rate_3seed_mean": float(np.mean([r["exact_rate"] for r in seed_recs])),
        "exact_rate_3seed_std": float(np.std([r["exact_rate"] for r in seed_recs], ddof=1)),
        "exact_unique_3seed_mean": float(np.mean([r["exact_unique_rate"] for r in seed_recs])),
        "exact_multi_3seed_mean": float(np.mean([r["exact_multi_rate"] for r in seed_recs])),
        "exact_per_seed_k_of_n": [int(round(r["exact_per_root"].sum())) for r in seed_recs],
        "exact_maj3_k_of_n": int(round(maj_exact.sum())),
        "exact_maj3_rate": float(maj_exact.mean()),
        "local_sat_3seed_mean": float(np.mean([r["local_sat_rate"] for r in seed_recs])),
        "decoy_rate_3seed_mean": float(np.mean([r["decoy_rate"] for r in seed_recs])),
        "decoy_given_wrong_3seed_mean": float(np.mean([r["decoy_given_wrong"] for r in seed_recs])),
        "mean_vc": float(np.mean([r["mean_vc"] for r in seed_recs])),
        "mean_vg": float(np.mean([r["mean_vg"] for r in seed_recs])),
        "exact_per_root_3seed_mean": [float(x) for x in exact_mat.mean(axis=0)],
        "exact_per_root_maj3_binary": [float(x) for x in maj_exact],
        "decoy_per_root_3seed_mean": [float(x) for x in decoy_mat.mean(axis=0)],
        "decoy_per_root_maj3_binary": [float(x) for x in maj_decoy],
        "n_roots": n,
    }


def main() -> dict[str, Any]:
    t_start = time.perf_counter()
    assert not torch.cuda.is_initialized(), "CUDA must NEVER be initialized in EBR-TOY-02"

    # Verify unmodified evalmath_preflight.py SHA-256
    preflight_path = THIS_DIR / "evalmath_preflight.py"
    preflight_sha256 = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
    assert preflight_sha256 == EVALMATH_PREFLIGHT_EXPECTED_SHA256, (
        f"evalmath_preflight.py hash mismatch: {preflight_sha256} != {EVALMATH_PREFLIGHT_EXPECTED_SHA256}"
    )

    # 1. Build strictly disjoint Stagecraft CSP splits
    splits = build_stagecraft_splits(n_train=256, n_dev=64, n_heldout=64)
    split_summary = summarize_splits(splits)
    train_worlds, dev_worlds, held_worlds = splits["train"], splits["dev"], splits["heldout"]
    train_pack = pack_worlds(train_worlds)
    dev_pack = pack_worlds(dev_worlds)
    held_pack = pack_worlds(held_worlds)

    # Exact parameter parity check
    ref_suite = build_matched_model_suite(d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, num_steps=NUM_STEPS)
    param_parity = parameter_parity_report(ref_suite)

    # 2. Train all 4 models across 3 independent seeds natively on CPU
    all_train_logs: dict[str, Any] = {}
    dev_records: dict[str, list[dict[str, Any]]] = {
        "EBR_native_sxm_k1": [],
        "EBR_native_sxm_adaptive": [],
        "EBR_native_sxm_bo8": [],
        "CTRL_shuffled_energy_stop": [],
        "CTRL_random_best_of_k": [],
        "EBR_no_sxm_single_traj_k1": [],
        "EBR_no_sxm_single_traj_bo8": [],
        "CTRL_matched_recurrent_ce": [],
        "CTRL_matched_recurrent_ce_bo8_maj": [],
        "CTRL_matched_feedforward_ce": [],
    }
    held_records: dict[str, list[dict[str, Any]]] = {k: [] for k in dev_records}
    mode_cov_held: dict[str, list[dict[str, Any]]] = {
        "EBR_native_sxm": [],
        "EBR_no_sxm_single_traj": [],
        "CTRL_matched_recurrent_ce": [],
    }
    adaptive_taus_per_seed: list[float] = []
    adaptive_steps_held_per_seed: list[float] = []
    first_seed_suite: dict[str, torch.nn.Module] | None = None

    for seed in SEEDS:
        suite, tr_log = _train_single_seed(seed, train_worlds, train_pack, dev_worlds, dev_pack)
        all_train_logs[f"seed_{seed}"] = tr_log
        if first_seed_suite is None:
            first_seed_suite = suite

        ebr_sxm = suite["EBR_native_sxm"]
        ebr_no = suite["EBR_no_sxm_single_traj"]
        rec_ce = suite["CTRL_matched_recurrent_ce"]
        ff_ce = suite["CTRL_matched_feedforward_ce"]
        assert isinstance(ebr_sxm, NativeEBRModel)
        assert isinstance(ebr_no, NativeEBRModel)
        assert isinstance(rec_ce, MatchedRecurrentCEModel)
        assert isinstance(ff_ce, MatchedFeedforwardCEModel)

        # Evaluate dev first so adaptive stopping threshold tau is calibrated strictly on dev!
        d_sxm_pre = _eval_ebr_split(ebr_sxm, dev_worlds, dev_pack, seed=seed, split_tag="dev")
        dev_sol_mask = d_sxm_pre["k1"]["exact_per_root"] > 0.5
        if dev_sol_mask.any():
            # 50th percentile of dev solved final tangential gradient norm for adaptive stopping
            tau_adapt = float(np.quantile(d_sxm_pre["k1"]["tan_grad_norm_final"][dev_sol_mask], 0.50))
        else:
            tau_adapt = float(np.quantile(d_sxm_pre["k1"]["tan_grad_norm_final"], 0.50))
        adaptive_taus_per_seed.append(tau_adapt)

        d_sxm = _eval_ebr_split(ebr_sxm, dev_worlds, dev_pack, seed=seed, split_tag="dev", tau_adaptive=tau_adapt)
        h_sxm = _eval_ebr_split(ebr_sxm, held_worlds, held_pack, seed=seed, split_tag="heldout", tau_adaptive=tau_adapt)
        adaptive_steps_held_per_seed.append(float(h_sxm["adaptive"]["mean_steps_used"]))

        d_no = _eval_ebr_split(ebr_no, dev_worlds, dev_pack, seed=seed, split_tag="dev")
        h_no = _eval_ebr_split(ebr_no, held_worlds, held_pack, seed=seed, split_tag="heldout")

        d_rec = _eval_recurrent_split(rec_ce, dev_worlds, dev_pack, seed=seed, split_tag="dev")
        h_rec = _eval_recurrent_split(rec_ce, held_worlds, held_pack, seed=seed, split_tag="heldout")

        d_ff = _eval_feedforward_split(ff_ce, dev_worlds, dev_pack)
        h_ff = _eval_feedforward_split(ff_ce, held_worlds, held_pack)

        dev_records["EBR_native_sxm_k1"].append(d_sxm["k1"])
        dev_records["EBR_native_sxm_adaptive"].append(d_sxm["adaptive"])
        dev_records["EBR_native_sxm_bo8"].append(d_sxm["bo8"])
        dev_records["CTRL_shuffled_energy_stop"].append(d_sxm["shuffled_energy_bo8"])
        dev_records["CTRL_random_best_of_k"].append(d_sxm["random_bo8"])
        dev_records["EBR_no_sxm_single_traj_k1"].append(d_no["k1"])
        dev_records["EBR_no_sxm_single_traj_bo8"].append(d_no["bo8"])
        dev_records["CTRL_matched_recurrent_ce"].append(d_rec["k1"])
        dev_records["CTRL_matched_recurrent_ce_bo8_maj"].append(d_rec["bo8_maj"])
        dev_records["CTRL_matched_feedforward_ce"].append(d_ff)

        held_records["EBR_native_sxm_k1"].append(h_sxm["k1"])
        held_records["EBR_native_sxm_adaptive"].append(h_sxm["adaptive"])
        held_records["EBR_native_sxm_bo8"].append(h_sxm["bo8"])
        held_records["CTRL_shuffled_energy_stop"].append(h_sxm["shuffled_energy_bo8"])
        held_records["CTRL_random_best_of_k"].append(h_sxm["random_bo8"])
        held_records["EBR_no_sxm_single_traj_k1"].append(h_no["k1"])
        held_records["EBR_no_sxm_single_traj_bo8"].append(h_no["bo8"])
        held_records["CTRL_matched_recurrent_ce"].append(h_rec["k1"])
        held_records["CTRL_matched_recurrent_ce_bo8_maj"].append(h_rec["bo8_maj"])
        held_records["CTRL_matched_feedforward_ce"].append(h_ff)

        mode_cov_held["EBR_native_sxm"].append(h_sxm["mode_coverage"])
        mode_cov_held["EBR_no_sxm_single_traj"].append(h_no["mode_coverage"])
        mode_cov_held["CTRL_matched_recurrent_ce"].append(h_rec["mode_coverage"])

    # 3. Direct CPU inference latency isolation on heldout N=64
    assert first_seed_suite is not None
    latency_audit = measure_inference_latency_per_root(
        first_seed_suite, held_worlds, held_pack, tau_adaptive=adaptive_taus_per_seed[0]
    )

    # Exact symbolic oracle summary on heldout N=64
    n_held = len(held_worlds)
    oracle_summary = {
        "exact_rate_3seed_mean": 1.0,
        "exact_rate_3seed_std": 0.0,
        "exact_unique_3seed_mean": 1.0,
        "exact_multi_3seed_mean": 1.0,
        "exact_per_seed_k_of_n": [n_held, n_held, n_held],
        "exact_maj3_k_of_n": n_held,
        "exact_maj3_rate": 1.0,
        "local_sat_3seed_mean": 1.0,
        "decoy_rate_3seed_mean": 0.0,
        "decoy_given_wrong_3seed_mean": 0.0,
        "mean_vc": 0.0,
        "mean_vg": 0.0,
        "exact_per_root_3seed_mean": [1.0] * n_held,
        "exact_per_root_maj3_binary": [1.0] * n_held,
        "decoy_per_root_3seed_mean": [0.0] * n_held,
        "decoy_per_root_maj3_binary": [0.0] * n_held,
        "n_roots": n_held,
    }

    # Aggregate all arms on heldout & dev
    held_arm_summaries: dict[str, Any] = {
        arm: _aggregate_arm_across_seeds(recs, held_worlds) for arm, recs in held_records.items()
    }
    held_arm_summaries["ORACLE_exact_symbolic_csp"] = oracle_summary
    dev_arm_summaries: dict[str, Any] = {
        arm: _aggregate_arm_across_seeds(recs, dev_worlds) for arm, recs in dev_records.items()
    }

    # Multi-solution mode coverage summary
    mode_cov_summary: dict[str, Any] = {}
    for k, rows in mode_cov_held.items():
        mode_cov_summary[k] = {
            metric: float(np.mean([r[metric] for r in rows])) for metric in rows[0]
        }
    mode_cov_summary["ORACLE_exact_symbolic_csp"] = {
        "pass_at_8_all": 1.0,
        "multi_mode_coverage_fraction": 1.0,
        "multi_mean_distinct_valid_modes": float(np.mean([w.n_solutions for w in held_worlds if w.is_multi_solution])),
        "multi_ge2_modes_rate": 1.0,
    }

    # Cold training wall-clock time per model family
    cold_train_summary: dict[str, Any] = {}
    for m_name in ("EBR_native_sxm", "EBR_no_sxm_single_traj", "CTRL_matched_recurrent_ce", "CTRL_matched_feedforward_ce"):
        secs = [all_train_logs[f"seed_{s}"][m_name]["train_seconds"] for s in SEEDS]
        cold_train_summary[m_name] = {
            "mean_train_seconds_per_seed": float(np.mean(secs)),
            "total_train_seconds_3seeds": float(np.sum(secs)),
            "per_seed_seconds": secs,
        }

    # 4. Paired root-level accuracy contrasts on unseen heldout N=64 (both 3-seed mean AND strict binary maj3!)
    contrast_pairs = [
        ("EBR_native_sxm_k1", "CTRL_matched_recurrent_ce"),
        ("EBR_native_sxm_k1", "CTRL_matched_feedforward_ce"),
        ("EBR_native_sxm_k1", "EBR_no_sxm_single_traj_k1"),
        ("EBR_native_sxm_bo8", "CTRL_shuffled_energy_stop"),
        ("EBR_native_sxm_bo8", "CTRL_random_best_of_k"),
        ("EBR_native_sxm_bo8", "CTRL_matched_recurrent_ce"),
        ("EBR_native_sxm_bo8", "CTRL_matched_recurrent_ce_bo8_maj"),
        ("EBR_native_sxm_bo8", "EBR_native_sxm_k1"),
        ("EBR_native_sxm_adaptive", "EBR_native_sxm_k1"),
        ("ORACLE_exact_symbolic_csp", "EBR_native_sxm_bo8"),
    ]
    paired_contrasts_3seed_mean = []
    paired_contrasts_maj3_binary = []
    for idx_c, (a, b) in enumerate(contrast_pairs):
        c_mean = summarize_paired_contrast(
            f"{a} - {b} [3seed-mean]",
            held_arm_summaries[a]["exact_per_root_3seed_mean"],
            held_arm_summaries[b]["exact_per_root_3seed_mean"],
            seed=20261224 + idx_c * 7,
        )
        c_bin = summarize_paired_contrast(
            f"{a} - {b} [maj3-binary]",
            held_arm_summaries[a]["exact_per_root_maj3_binary"],
            held_arm_summaries[b]["exact_per_root_maj3_binary"],
            seed=20262224 + idx_c * 7,
        )
        paired_contrasts_3seed_mean.append(c_mean)
        paired_contrasts_maj3_binary.append(c_bin)

    for grp in (paired_contrasts_3seed_mean, paired_contrasts_maj3_binary):
        adj = holm_bonferroni([c["two_sided_sign_p"] for c in grp])
        for c, ap in zip(grp, adj):
            c["holm_bonferroni_p"] = float(ap)

    # 5. Audit B: Correctness vs. Stationarity 2x2 audit (dev-calibrated thresholds, zero heldout refit)
    stationarity_audit = {
        "EBR_native_sxm_k1_q75": stationarity_2x2_audit(
            dev_records["EBR_native_sxm_k1"], held_records["EBR_native_sxm_k1"], quantile=0.75
        ),
        "EBR_native_sxm_k1_q50_strict": stationarity_2x2_audit(
            dev_records["EBR_native_sxm_k1"], held_records["EBR_native_sxm_k1"], quantile=0.50
        ),
        "EBR_native_sxm_bo8_q75": stationarity_2x2_audit(
            dev_records["EBR_native_sxm_bo8"], held_records["EBR_native_sxm_bo8"], quantile=0.75
        ),
        "EBR_no_sxm_single_traj_k1_q75": stationarity_2x2_audit(
            dev_records["EBR_no_sxm_single_traj_k1"], held_records["EBR_no_sxm_single_traj_k1"], quantile=0.75
        ),
    }

    # 6. Audit C: Observer Reliability Audit (dev-fitted probes, zero refit on heldout N=64)
    observer_audit = {
        "EBR_native_sxm_k1": observer_reliability_audit(
            dev_records["EBR_native_sxm_k1"], held_records["EBR_native_sxm_k1"], "EBR_native_sxm_k1"
        ),
        "EBR_native_sxm_bo8": observer_reliability_audit(
            dev_records["EBR_native_sxm_bo8"], held_records["EBR_native_sxm_bo8"], "EBR_native_sxm_bo8"
        ),
        "EBR_no_sxm_single_traj_k1": observer_reliability_audit(
            dev_records["EBR_no_sxm_single_traj_k1"], held_records["EBR_no_sxm_single_traj_k1"], "EBR_no_sxm_single_traj_k1"
        ),
    }

    # 7. Audit D1: Non-Compensatory MAM-02 Frontier (with AND without exact symbolic oracle)
    mam02_witness = verify_mam02_rational_witness()
    cost_lookup: dict[str, list[float]] = {
        "EBR_native_sxm_k1": latency_audit["per_root_ms"]["EBR_native_sxm_k1"],
        "EBR_native_sxm_adaptive": latency_audit["per_root_ms"]["EBR_native_sxm_adaptive"],
        "EBR_native_sxm_bo8": latency_audit["per_root_ms"]["EBR_native_sxm_bo8"],
        "CTRL_shuffled_energy_stop": latency_audit["per_root_ms"]["EBR_native_sxm_bo8"],
        "CTRL_random_best_of_k": latency_audit["per_root_ms"]["EBR_native_sxm_bo8"],
        "EBR_no_sxm_single_traj_k1": latency_audit["per_root_ms"]["EBR_native_sxm_k1"],
        "EBR_no_sxm_single_traj_bo8": latency_audit["per_root_ms"]["EBR_native_sxm_bo8"],
        "CTRL_matched_recurrent_ce": latency_audit["per_root_ms"]["CTRL_matched_recurrent_ce"],
        "CTRL_matched_recurrent_ce_bo8_maj": latency_audit["per_root_ms"]["CTRL_matched_recurrent_ce_bo8_maj"],
        "CTRL_matched_feedforward_ce": latency_audit["per_root_ms"]["CTRL_matched_feedforward_ce"],
        "ORACLE_exact_symbolic_csp": latency_audit["per_root_ms"]["ORACLE_exact_symbolic_csp"],
    }

    mam02_candidates_full: dict[str, dict[str, Any]] = {}
    for arm_name, cost_vec in cost_lookup.items():
        s_arm = held_arm_summaries[arm_name]
        u_vec = np.asarray(s_arm["exact_per_root_3seed_mean"], dtype=np.float64)
        fc_err_vec = np.asarray(s_arm["decoy_per_root_3seed_mean"], dtype=np.float64)
        c_vec = np.asarray(cost_vec, dtype=np.float64)
        F_mat = np.column_stack([u_vec, 1.0 - fc_err_vec, -c_vec])
        mam02_candidates_full[arm_name] = {
            "per_root_F": F_mat,
            "feasible": True,
            "meta": {
                "mean_cost_ms": float(c_vec.mean()),
                "cold_train_seconds_per_seed": (
                    cold_train_summary["EBR_native_sxm"]["mean_train_seconds_per_seed"]
                    if arm_name.startswith("EBR_native_sxm") or arm_name in ("CTRL_shuffled_energy_stop", "CTRL_random_best_of_k")
                    else cold_train_summary["EBR_no_sxm_single_traj"]["mean_train_seconds_per_seed"]
                    if arm_name.startswith("EBR_no_sxm")
                    else cold_train_summary["CTRL_matched_recurrent_ce"]["mean_train_seconds_per_seed"]
                    if arm_name.startswith("CTRL_matched_recurrent")
                    else cold_train_summary["CTRL_matched_feedforward_ce"]["mean_train_seconds_per_seed"]
                    if arm_name == "CTRL_matched_feedforward_ce"
                    else 0.0
                ),
            },
        }

    # Explicit admissible neighborhoods N(m) per MAM-02 §7.2 (1-axis or adjacent mechanism edits)
    neighborhood_full = {
        "EBR_native_sxm_k1": ["EBR_native_sxm_adaptive", "EBR_native_sxm_bo8", "EBR_no_sxm_single_traj_k1", "CTRL_matched_recurrent_ce"],
        "EBR_native_sxm_adaptive": ["EBR_native_sxm_k1", "CTRL_matched_recurrent_ce"],
        "EBR_native_sxm_bo8": ["EBR_native_sxm_k1", "CTRL_shuffled_energy_stop", "CTRL_random_best_of_k", "CTRL_matched_recurrent_ce_bo8_maj", "EBR_no_sxm_single_traj_bo8"],
        "CTRL_shuffled_energy_stop": ["EBR_native_sxm_bo8", "CTRL_random_best_of_k"],
        "CTRL_random_best_of_k": ["EBR_native_sxm_bo8", "CTRL_shuffled_energy_stop"],
        "EBR_no_sxm_single_traj_k1": ["EBR_native_sxm_k1", "EBR_no_sxm_single_traj_bo8", "CTRL_matched_recurrent_ce"],
        "EBR_no_sxm_single_traj_bo8": ["EBR_no_sxm_single_traj_k1", "EBR_native_sxm_bo8"],
        "CTRL_matched_recurrent_ce": ["EBR_native_sxm_k1", "EBR_no_sxm_single_traj_k1", "CTRL_matched_feedforward_ce", "CTRL_matched_recurrent_ce_bo8_maj"],
        "CTRL_matched_recurrent_ce_bo8_maj": ["CTRL_matched_recurrent_ce", "EBR_native_sxm_bo8"],
        "CTRL_matched_feedforward_ce": ["CTRL_matched_recurrent_ce", "ORACLE_exact_symbolic_csp"],
        "ORACLE_exact_symbolic_csp": ["CTRL_matched_feedforward_ce", "CTRL_matched_recurrent_ce", "EBR_native_sxm_bo8"],
    }
    mam02_full = analyze_mam02_frontier(mam02_candidates_full, neighborhood_full, alpha=0.05, seed=20261225)

    mam02_candidates_neural = {k: v for k, v in mam02_candidates_full.items() if k != "ORACLE_exact_symbolic_csp"}
    neighborhood_neural = {
        k: [nb for nb in v if nb != "ORACLE_exact_symbolic_csp"]
        for k, v in neighborhood_full.items()
        if k != "ORACLE_exact_symbolic_csp"
    }
    mam02_neural_only = analyze_mam02_frontier(mam02_candidates_neural, neighborhood_neural, alpha=0.05, seed=20261225)

    # 8. Audit D2: Unmodified pinned EvalMath preflight CLI (--strict --report) on strictly DEV-ONLY N=64 pilots
    evalmath_dir = THIS_DIR / "receipts" / "evalmath"
    dev_unit_ids = [w.root_id for w in dev_worlds]
    dev_sham_acc = [
        [float(a - b)]
        for a, b in zip(
            dev_arm_summaries["CTRL_shuffled_energy_stop"]["exact_per_root_3seed_mean"],
            dev_arm_summaries["CTRL_random_best_of_k"]["exact_per_root_3seed_mean"],
        )
    ]

    preflight_ebr_vs_rec = run_evalmath_preflight(
        experiment_id="ebr_toy_02_ebr_sxm_k1_vs_matched_recurrent_ce",
        independent_unit="stagecraft_csp_root",
        unit_ids=dev_unit_ids,
        paired_effects=[
            float(a - b)
            for a, b in zip(
                dev_arm_summaries["EBR_native_sxm_k1"]["exact_per_root_3seed_mean"],
                dev_arm_summaries["CTRL_matched_recurrent_ce"]["exact_per_root_3seed_mean"],
            )
        ],
        sham_pairs=dev_sham_acc,
        scientific_min_effect="0.05",
        target_effect="0.10",
        measurement_resolution="0.001",
        planned_comparisons=3,
        confirm_units_planned=64,
        out_dir=evalmath_dir,
        slug="ebr_sxm_k1_vs_recurrent_ce_dev",
    )
    preflight_bo8_vs_rec_bo8 = run_evalmath_preflight(
        experiment_id="ebr_toy_02_ebr_sxm_bo8_vs_recurrent_bo8_maj",
        independent_unit="stagecraft_csp_root",
        unit_ids=dev_unit_ids,
        paired_effects=[
            float(a - b)
            for a, b in zip(
                dev_arm_summaries["EBR_native_sxm_bo8"]["exact_per_root_3seed_mean"],
                dev_arm_summaries["CTRL_matched_recurrent_ce_bo8_maj"]["exact_per_root_3seed_mean"],
            )
        ],
        sham_pairs=dev_sham_acc,
        scientific_min_effect="0.05",
        target_effect="0.10",
        measurement_resolution="0.001",
        planned_comparisons=3,
        confirm_units_planned=64,
        out_dir=evalmath_dir,
        slug="ebr_sxm_bo8_vs_recurrent_bo8_dev",
    )
    dev_oof = observer_audit["EBR_native_sxm_k1"]["dev_oof_1_minus_brier_per_root"]
    preflight_observer = run_evalmath_preflight(
        experiment_id="ebr_toy_02_observer_energy_vs_base_1_minus_brier",
        independent_unit="stagecraft_csp_root",
        unit_ids=dev_unit_ids,
        paired_effects=[float(a - b) for a, b in zip(dev_oof["base_plus_energy"], dev_oof["base"])],
        sham_pairs=[[float(a - b)] for a, b in zip(dev_oof["base_plus_shuffled_energy"], dev_oof["base"])],
        scientific_min_effect="0.02",
        target_effect="0.05",
        measurement_resolution="0.001",
        planned_comparisons=3,
        confirm_units_planned=64,
        out_dir=evalmath_dir,
        slug="observer_energy_vs_base_dev",
    )

    total_elapsed_s = time.perf_counter() - t_start
    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized after qualification"

    # Strip large per-root dev OOF arrays from observer_audit before serializing clean receipt
    observer_clean = {}
    for k, v in observer_audit.items():
        vc = dict(v)
        vc.pop("dev_oof_1_minus_brier_per_root", None)
        observer_clean[k] = vc

    # Strip raw per_root_ms arrays from latency_audit to keep JSON concise while preserving summary stats
    latency_clean = {k: v for k, v in latency_audit.items() if k != "per_root_ms"}

    receipt = {
        "schema": "ebr_toy_02.qualification_receipt.v1",
        "cpu_only_verified": True,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "gpu_vram_mib": 0,
        "total_wall_clock_seconds": float(total_elapsed_s),
        "config": {
            "seeds": SEEDS,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "n_layers": N_LAYERS,
            "num_steps": NUM_STEPS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "k_traj_train_sxm": K_TRAJ_TRAIN,
            "k_eval_bo": K_EVAL_BO,
            "adaptive_taus_per_seed_dev": adaptive_taus_per_seed,
            "adaptive_mean_steps_heldout_per_seed": adaptive_steps_held_per_seed,
        },
        "evalmath_preflight_pin": {
            "pinned_upstream_commit": EVALMATH_PREFLIGHT_PINNED_COMMIT,
            "file_sha256": preflight_sha256,
            "unmodified_verified": bool(preflight_sha256 == EVALMATH_PREFLIGHT_EXPECTED_SHA256),
        },
        "split_summary": split_summary,
        "parameter_parity": param_parity,
        "training_logs": all_train_logs,
        "cold_training_cost": cold_train_summary,
        "heldout_arm_summaries": held_arm_summaries,
        "dev_arm_summaries": {
            k: {
                "exact_rate_3seed_mean": v["exact_rate_3seed_mean"],
                "local_sat_3seed_mean": v["local_sat_3seed_mean"],
                "decoy_rate_3seed_mean": v["decoy_rate_3seed_mean"],
            }
            for k, v in dev_arm_summaries.items()
        },
        "multi_solution_mode_coverage_heldout": mode_cov_summary,
        "inference_latency_audit": latency_clean,
        "paired_heldout_contrasts_3seed_mean": paired_contrasts_3seed_mean,
        "paired_heldout_contrasts_maj3_binary": paired_contrasts_maj3_binary,
        "stationarity_vs_correctness_2x2": stationarity_audit,
        "observer_reliability_audit": observer_clean,
        "mam02_rational_witness": mam02_witness,
        "mam02_frontier_full_with_oracle": mam02_full,
        "mam02_frontier_neural_only": mam02_neural_only,
        "evalmath_preflight_dev_receipts": {
            "ebr_sxm_k1_vs_recurrent_ce_dev": preflight_ebr_vs_rec,
            "ebr_sxm_bo8_vs_recurrent_bo8_dev": preflight_bo8_vs_rec_bo8,
            "observer_energy_vs_base_dev": preflight_observer,
        },
    }

    out_path = THIS_DIR / "receipts" / "ebr_toy02_qualification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    rec = main()
    print(f"EBR-TOY-02 Qualification complete in {rec['total_wall_clock_seconds']:.2f}s (CUDA init: {rec['cuda_initialized']})")
    print("\n=== Heldout N=64 Exact Solve / Local / Decoy / Latency ===")
    lat = rec["inference_latency_audit"]["mean_ms_per_root"]
    for arm, s in rec["heldout_arm_summaries"].items():
        ms = lat.get(arm, lat.get("EBR_native_sxm_bo8" if "bo8" in arm or "shuffled" in arm or "random" in arm else "EBR_native_sxm_k1"))
        print(
            f"  {arm:34s} | exact={s['exact_rate_3seed_mean']*100:5.2f}% (maj3 {s['exact_maj3_k_of_n']:2d}/64) "
            f"| local={s['local_sat_3seed_mean']*100:5.2f}% | decoy={s['decoy_rate_3seed_mean']*100:5.2f}% | {ms:6.3f} ms/root"
        )
    print("\n=== 2x2 Stationarity vs Correctness (EBR_native_sxm_k1, q75) ===")
    st = rec["stationarity_vs_correctness_2x2"]["EBR_native_sxm_k1_q75"]
    print("  Grad 2x2:", st["pooled_grad_stationarity_2x2"], "P(Wrong|Stat):", round(st["pooled_p_wrong_given_stationary"], 4))
    print("  Joint 2x2:", st["pooled_joint_stat_lowE_2x2"], "P(Wrong|Stat&LowE):", round(st["pooled_p_wrong_given_stat_and_lowE"], 4))
    print("\n=== Observer Reliability (EBR_native_sxm_k1, heldout N=64) ===")
    obs = rec["observer_reliability_audit"]["EBR_native_sxm_k1"]
    print("  Raw -E AUROC:", round(obs["raw_signal_aurocs"]["raw_neg_energy"]["mean"], 4),
          "| Raw -grad AUROC:", round(obs["raw_signal_aurocs"]["raw_neg_tan_grad_norm"]["mean"], 4))
    for pn, pv in obs["probes"].items():
        print(f"  {pn:28s} | AUROC={pv['mean_auroc']:.4f} | 1-Brier={pv['mean_one_minus_brier']:.5f} | ECE={pv['mean_ece_10bin']:.4f}")
    print("\n=== MAM-02 Certified Global Frontiers ===")
    print("  Full (with Oracle):", rec["mam02_frontier_full_with_oracle"]["certified_global_frontier"])
    print("  Neural-only:", rec["mam02_frontier_neural_only"]["certified_global_frontier"])
    print("\n=== EvalMath Preflight Verdicts (Dev-Only Pilots) ===")
    for k, v in rec["evalmath_preflight_dev_receipts"].items():
        print(f"  {k:36s} | exit={v['strict_exit_code']} | verdict={v['verdict']} | gate={v['statistical_gate']} | auth={v['confirmation_authorized']}")
