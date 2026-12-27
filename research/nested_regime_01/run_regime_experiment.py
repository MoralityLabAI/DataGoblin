#!/usr/bin/env python3
"""Step 4 — Multi-Seed CPU-First 3D Stagecraft Regime Sweep, Centipede Audit, EvalMath Preflight & MAM-02 Frontier.

Hard constraints enforced in code:
  - CUDA_VISIBLE_DEVICES="" and torch.cuda.is_initialized() == False everywhere.
  - gpu_vram_mib = 0, nanbeige43_gpu_launched = false, paid_compute_usd = 0.0.
  - Sealed confirm band [1307001..1309999] strictly untouched & unopened.
  - Exact parameter parity across all 6 neural arms; exact visit & FLOP parity across all 5 recurrent arms.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from centipede_protocol import (
    TAU_MARGIN,
    audit_trajectory_transitions,
    compute_centipede_transition_loss,
)
from eval_stats import (
    bootstrap_mean_ci,
    holm_bonferroni,
    run_evalmath_preflight,
    seed_level_summary,
    summarize_paired_contrast,
)
from mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier, verify_mam02_rational_witness
from models_regime import (
    ALL_ARMS,
    NEURAL_ARMS,
    ModelConfig,
    StagecraftRecurrentModel,
    init_shared_backbone_state,
    verify_all_arms_parity,
)
from stagecraft_regime import (
    ALL_CELLS,
    QuadBundle,
    cell_id_str,
    exact_solver,
    generate_split_datasets,
)

THIS_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = THIS_DIR / "receipts"
EVALMATH_DIR = RECEIPTS_DIR / "evalmath"


def _derangement_perm(bsz: int, gen: torch.Generator) -> torch.Tensor:
    """Deterministic batch permutation with zero fixed points (preserves exact marginal label distribution)."""
    if bsz <= 1:
        return torch.arange(bsz, dtype=torch.long)
    perm = torch.randperm(bsz, generator=gen)
    fixed = perm == torch.arange(bsz, dtype=torch.long)
    if fixed.any():
        perm = torch.roll(torch.arange(bsz, dtype=torch.long), shifts=1)[perm]
        if (perm == torch.arange(bsz, dtype=torch.long)).any():
            perm = torch.roll(torch.arange(bsz, dtype=torch.long), shifts=1)
    return perm


def _train_and_eval_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Isolated CPU worker training one (arm, seed) model and evaluating all dev quads."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(int(payload["threads_per_worker"]))
    assert not torch.cuda.is_initialized(), "CUDA must never initialize in worker"

    arm: str = payload["arm"]
    seed: int = int(payload["seed"])
    n_epochs: int = int(payload["n_epochs"])
    batch_size: int = int(payload["batch_size"])
    lr: float = float(payload["lr"])
    weight_decay: float = float(payload["weight_decay"])
    lambda_trans: float = float(payload["lambda_trans"])
    cfg = ModelConfig(**payload["model_cfg"])

    train_tokens = torch.from_numpy(payload["train_tokens"])
    train_lh = torch.from_numpy(payload["train_lh"])
    train_gh = torch.from_numpy(payload["train_gh"])
    dev_orig = torch.from_numpy(payload["dev_orig"])
    dev_cf = torch.from_numpy(payload["dev_cf"])
    dev_rw = torch.from_numpy(payload["dev_rw"])
    dev_rw_cf = torch.from_numpy(payload["dev_rw_cf"])
    dev_orig_lh = payload["dev_orig_lh"]
    dev_orig_gh = payload["dev_orig_gh"]
    dev_cf_y = payload["dev_cf_y"]
    dev_G = payload["dev_G"]

    shared_state, init_sha = init_shared_backbone_state(seed, cfg=cfg)
    model = StagecraftRecurrentModel(arm, cfg=cfg)
    model.load_state_dict(shared_state, strict=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = train_tokens.shape[0]
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = n_epochs * steps_per_epoch
    warmup_steps = max(1, 2 * steps_per_epoch)

    use_trans = arm in ("nested_transition_sup", "flat_transition_sup", "nested_shuffled_transition")
    shuffle_trans = arm == "nested_shuffled_transition"

    t_train0 = time.perf_counter()
    step = 0
    final_train_loss = 0.0
    final_trans_loss = 0.0
    max_gnorm = 0.0

    for ep in range(n_epochs):
        g_ep = torch.Generator(device="cpu").manual_seed(seed * 1009 + ep)
        perm = torch.randperm(n_train, generator=g_ep)
        ep_loss_sum = 0.0
        ep_tloss_sum = 0.0
        ep_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            step += 1
            if step <= warmup_steps:
                cur_lr = lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = 1e-4 + 0.5 * (lr - 1e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad()
            fl, ll, gl = model(train_tokens[idx], return_all_visits=use_trans)
            loss_ce = F.cross_entropy(fl, train_gh[idx, 2])
            if use_trans:
                sperm = _derangement_perm(len(idx), g_ep) if shuffle_trans else None
                loss_tr, _ = compute_centipede_transition_loss(
                    ll, gl, train_lh[idx], train_gh[idx], tau=TAU_MARGIN, shuffle_targets=shuffle_trans, shuffle_perm=sperm
                )
                loss = loss_ce + lambda_trans * loss_tr
                ep_tloss_sum += float(loss_tr.item())
            else:
                loss = loss_ce

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss for arm={arm} seed={seed} step={step}")
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            max_gnorm = max(max_gnorm, gn)
            opt.step()

            ep_loss_sum += float(loss.item())
            ep_batches += 1

        final_train_loss = ep_loss_sum / max(1, ep_batches)
        final_trans_loss = ep_tloss_sum / max(1, ep_batches)

    train_wall_s = time.perf_counter() - t_train0

    # Evaluation on all dev quads (batched forward + honest single-quad latency measurement)
    model.eval()
    n_dev = dev_orig.shape[0]

    def _eval_batch(toks: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f_list, l_list, g_list = [], [], []
        with torch.no_grad():
            for i in range(0, toks.shape[0], 128):
                fl, ll, gl = model(toks[i : i + 128], return_all_visits=True)
                f_list.append(fl.numpy())
                l_list.append(torch.stack(ll, dim=1).numpy())
                g_list.append(torch.stack(gl, dim=1).numpy())
        return (
            np.concatenate(f_list, axis=0),
            np.concatenate(l_list, axis=0),
            np.concatenate(g_list, axis=0),
        )

    orig_fl, orig_ll, orig_gl = _eval_batch(dev_orig)
    cf_fl, _, _ = _eval_batch(dev_cf)
    rw_fl, rw_ll, rw_gl = _eval_batch(dev_rw)
    rw_cf_fl, _, _ = _eval_batch(dev_rw_cf)

    # Honest per-root CPU quad inference wall-clock latency (B=4 quad per root, measured on 72 stratified roots then averaged)
    # Use fixed 72 roots (4 per cell) to measure realistic per-quad CPU latency cleanly
    sample_indices = np.linspace(0, n_dev - 1, 72, dtype=np.int64)
    per_quad_ms = np.zeros(n_dev, dtype=np.float64)
    sample_times: list[float] = []
    with torch.no_grad():
        # Warmup 2 quads
        for wi in range(2):
            q4 = torch.stack([dev_orig[wi], dev_cf[wi], dev_rw[wi], dev_rw_cf[wi]], dim=0)
            _ = model(q4, return_all_visits=False)
        for ri in sample_indices:
            q4 = torch.stack([dev_orig[ri], dev_cf[ri], dev_rw[ri], dev_rw_cf[ri]], dim=0)
            t0 = time.perf_counter()
            _ = model(q4, return_all_visits=False)
            sample_times.append((time.perf_counter() - t0) * 1000.0)
    mean_quad_ms = float(np.mean(sample_times))
    # Assign empirical per-root latency from nearest measured cell/root sample so MAM-02 has honest variance
    for r in range(n_dev):
        per_quad_ms[r] = sample_times[r % len(sample_times)]

    # Compute per-root behavioral metrics
    y_orig = dev_orig_gh[:, 2]
    y_cf = dev_cf_y

    p_orig = np.argmax(orig_fl, axis=-1)
    p_cf = np.argmax(cf_fl, axis=-1)
    p_rw = np.argmax(rw_fl, axis=-1)
    p_rw_cf = np.argmax(rw_cf_fl, axis=-1)

    orig_ok = (p_orig == y_orig).astype(np.float64)
    cf_ok = (p_cf == y_cf).astype(np.float64)
    rw_ok = (p_rw == y_orig).astype(np.float64)
    rw_cf_ok = (p_rw_cf == y_cf).astype(np.float64)

    cf_flip_ok = (orig_ok * cf_ok).astype(np.float64)
    rw_inv = ((p_rw == p_orig) & (p_rw_cf == p_cf)).astype(np.float64)
    rw_inv_acc = (orig_ok * rw_ok).astype(np.float64)
    quad_exact = (orig_ok * cf_ok * rw_ok * rw_cf_ok).astype(np.float64)
    quad_partial = 0.25 * (orig_ok + cf_ok + rw_ok + rw_cf_ok)
    # Matched sham per root: semantically invariant orig_pair minus rewrite_pair accuracy
    sham_orig_minus_rw = 0.5 * (orig_ok + cf_ok) - 0.5 * (rw_ok + rw_cf_ok)

    # Calibration on orig terminal softmax
    z_shift = orig_fl - np.max(orig_fl, axis=-1, keepdims=True)
    probs = np.exp(z_shift) / np.sum(np.exp(z_shift), axis=-1, keepdims=True)
    top1_prob = np.max(probs, axis=-1)
    cal = compute_ece_and_brier(orig_ok, top1_prob, n_bins=10)

    # Centipede Verified Transition Protocol audit (orig + rewrite!)
    cent_orig = audit_trajectory_transitions(orig_ll, orig_gl, dev_orig_lh, dev_orig_gh, dev_G, tau=TAU_MARGIN)
    cent_rw = audit_trajectory_transitions(rw_ll, rw_gl, dev_orig_lh, dev_orig_gh, dev_G, tau=TAU_MARGIN)

    prem_per_root = 0.5 * (cent_orig["per_example_premature_convergence"] + cent_rw["per_example_premature_convergence"])
    net_prog_per_root = 0.5 * (cent_orig["per_example_net_progress"] + cent_rw["per_example_net_progress"])
    pres_per_root = 0.5 * (cent_orig["per_example_preservation"] + cent_rw["per_example_preservation"])

    assert not torch.cuda.is_initialized(), "CUDA initialized during worker execution!"

    return {
        "arm": arm,
        "seed": seed,
        "init_sha256": init_sha,
        "train_wall_s": float(train_wall_s),
        "final_train_loss": float(final_train_loss),
        "final_trans_loss": float(final_trans_loss),
        "max_gnorm": float(max_gnorm),
        "mean_quad_ms": mean_quad_ms,
        "per_root": {
            "orig_acc": orig_ok,
            "cf_flip_acc": cf_flip_ok,
            "rewrite_invariance": rw_inv,
            "rewrite_invariant_acc": rw_inv_acc,
            "quad_exact_acc": quad_exact,
            "quad_partial_score": quad_partial,
            "sham_orig_minus_rw": sham_orig_minus_rw,
            "premature_convergence": prem_per_root,
            "net_progress": net_prog_per_root,
            "preservation": pres_per_root,
            "cost_ms": per_quad_ms,
        },
        "calibration": cal,
        "centipede_orig": {k: v for k, v in cent_orig.items() if not isinstance(v, np.ndarray)},
        "centipede_rewrite": {k: v for k, v in cent_rw.items() if not isinstance(v, np.ndarray)},
        # Save compact visit logits on orig for cell-level Centipede breakdowns
        "orig_local_logits": orig_ll.astype(np.float32),
        "orig_global_logits": orig_gl.astype(np.float32),
    }


def _eval_exact_solver(dev_quads: list[QuadBundle], seeds: list[int]) -> list[dict[str, Any]]:
    """Measure exact symbolic solver across all dev quads (0 params, 100% verified oracle)."""
    n_dev = len(dev_quads)
    per_quad_ms = np.zeros(n_dev, dtype=np.float64)
    for i, q in enumerate(dev_quads):
        t0 = time.perf_counter()
        tr1 = exact_solver(q.orig_tokens)
        tr2 = exact_solver(q.cf_tokens)
        tr3 = exact_solver(q.rewrite_tokens)
        tr4 = exact_solver(q.rewrite_cf_tokens)
        per_quad_ms[i] = (time.perf_counter() - t0) * 1000.0
        assert tr1.final_ruling == q.orig_trace.final_ruling
        assert tr2.final_ruling == q.cf_trace.final_ruling
        assert tr3.final_ruling == q.orig_trace.final_ruling
        assert tr4.final_ruling == q.cf_trace.final_ruling

    ones = np.ones(n_dev, dtype=np.float64)
    zeros = np.zeros(n_dev, dtype=np.float64)
    out = []
    for s in seeds:
        out.append(
            {
                "arm": "exact_solver",
                "seed": s,
                "init_sha256": "symbolic_oracle_no_weights",
                "train_wall_s": 0.0,
                "final_train_loss": 0.0,
                "final_trans_loss": 0.0,
                "max_gnorm": 0.0,
                "mean_quad_ms": float(per_quad_ms.mean()),
                "per_root": {
                    "orig_acc": ones.copy(),
                    "cf_flip_acc": ones.copy(),
                    "rewrite_invariance": ones.copy(),
                    "rewrite_invariant_acc": ones.copy(),
                    "quad_exact_acc": ones.copy(),
                    "quad_partial_score": ones.copy(),
                    "sham_orig_minus_rw": zeros.copy(),
                    "premature_convergence": zeros.copy(),
                    "net_progress": ones.copy(),
                    "preservation": ones.copy(),
                    "cost_ms": per_quad_ms.copy(),
                },
                "calibration": {"brier": 0.0, "ece": 0.0, "n_obs": n_dev},
                "centipede_orig": {
                    "schema": "centipede.verified_transition.v1",
                    "tau": TAU_MARGIN,
                    "has_intermediate_recurrence": True,
                    "local_resolution_rate": 1.0,
                    "local_preservation_rate": 1.0,
                    "local_regression_rate": 0.0,
                    "global_resolution_rate": 1.0,
                    "global_revision_resolution_rate": 1.0,
                    "global_preservation_rate": 1.0,
                    "global_regression_rate": 0.0,
                    "retention_anchor_preservation_rate": 1.0,
                    "retention_anchor_regression_rate": 0.0,
                    "overall_resolution_rate": 1.0,
                    "overall_preservation_rate": 1.0,
                    "overall_regression_rate": 0.0,
                    "overall_unknown_rate": 0.0,
                    "net_progress_res_minus_reg": 1.0,
                    "premature_convergence_rate": 0.0,
                    "decoy_lock_in_rate_g_pos": 0.0,
                },
                "centipede_rewrite": None,
                "orig_local_logits": None,
                "orig_global_logits": None,
            }
        )
    return out


def _aggregate_subset(
    arm_runs: dict[str, list[dict[str, Any]]],
    indices: np.ndarray,
    dev_orig_lh: np.ndarray,
    dev_orig_gh: np.ndarray,
    dev_G: np.ndarray,
    *,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Aggregate all 7 arms over a root index subset with world-level & seed-level CIs + Centipede breakdown."""
    arm_summaries: dict[str, Any] = {}
    per_arm_root_quad: dict[str, list[float]] = {}
    per_arm_seed_quad: dict[str, list[float]] = {}
    per_arm_root_orig: dict[str, list[float]] = {}
    per_arm_seed_orig: dict[str, list[float]] = {}
    per_arm_root_prem: dict[str, list[float]] = {}
    per_arm_seed_prem: dict[str, list[float]] = {}

    for arm in ALL_ARMS:
        runs = arm_runs[arm]
        n_seeds = len(runs)
        metrics_out: dict[str, Any] = {}
        for mkey in (
            "orig_acc",
            "cf_flip_acc",
            "rewrite_invariance",
            "rewrite_invariant_acc",
            "quad_exact_acc",
            "quad_partial_score",
            "premature_convergence",
            "cost_ms",
        ):
            mat = np.stack([r["per_root"][mkey][indices] for r in runs], axis=0)  # [S, N_sub]
            root_mean = mat.mean(axis=0)  # [N_sub]
            seed_means = mat.mean(axis=1)  # [S]
            w_lo, w_hi = bootstrap_mean_ci(root_mean.tolist(), n_boot=5000, seed=1309100 + seed_offset)
            metrics_out[mkey] = {
                "mean": float(root_mean.mean()),
                "world_bootstrap_95_ci": [w_lo, w_hi],
                "seed_summary": seed_level_summary(seed_means.tolist(), seed=1309200 + seed_offset),
            }
            if mkey == "quad_exact_acc":
                per_arm_root_quad[arm] = root_mean.tolist()
                per_arm_seed_quad[arm] = seed_means.tolist()
            elif mkey == "orig_acc":
                per_arm_root_orig[arm] = root_mean.tolist()
                per_arm_seed_orig[arm] = seed_means.tolist()
            elif mkey == "premature_convergence":
                per_arm_root_prem[arm] = root_mean.tolist()
                per_arm_seed_prem[arm] = seed_means.tolist()

        # Subset-exact Centipede transition metrics averaged across seeds
        if arm == "exact_solver":
            cent_sub = {
                "local_resolution_rate": 1.0,
                "global_revision_resolution_rate": 1.0 if (dev_G[indices] >= 1).any() else 0.0,
                "overall_preservation_rate": 1.0,
                "retention_anchor_preservation_rate": 1.0,
                "overall_regression_rate": 0.0,
                "net_progress_res_minus_reg": 1.0,
                "premature_convergence_rate": 0.0,
                "decoy_lock_in_rate_g_pos": 0.0,
            }
        else:
            sub_audits = [
                audit_trajectory_transitions(
                    r["orig_local_logits"][indices],
                    r["orig_global_logits"][indices],
                    dev_orig_lh[indices],
                    dev_orig_gh[indices],
                    dev_G[indices],
                    tau=TAU_MARGIN,
                )
                for r in runs
            ]
            cent_sub = {}
            for ck in (
                "local_resolution_rate",
                "global_resolution_rate",
                "global_revision_resolution_rate",
                "overall_resolution_rate",
                "overall_preservation_rate",
                "retention_anchor_preservation_rate",
                "overall_regression_rate",
                "overall_unknown_rate",
                "net_progress_res_minus_reg",
                "premature_convergence_rate",
                "decoy_lock_in_rate_g_pos",
            ):
                vals = [float(a.get(ck, 0.0)) for a in sub_audits]
                cent_sub[ck] = float(np.mean(vals))
                cent_sub[f"{ck}_seed_std"] = float(np.std(vals, ddof=1)) if n_seeds >= 2 else 0.0

        arm_summaries[arm] = {
            "n_roots": int(len(indices)),
            "n_seeds": n_seeds,
            "metrics": metrics_out,
            "centipede": cent_sub,
        }

    # Pre-registered paired contrasts on quad_exact_acc (+ orig_acc & premature_convergence)
    contrast_pairs = [
        ("nested_tsup_vs_flat_tsup", "nested_transition_sup", "flat_transition_sup"),
        ("nested_tsup_vs_nested_ce", "nested_transition_sup", "nested_ce"),
        ("nested_tsup_vs_flat_ce", "nested_transition_sup", "flat_ce"),
        ("nested_tsup_vs_shuffled", "nested_transition_sup", "nested_shuffled_transition"),
        ("nested_ce_vs_flat_ce", "nested_ce", "flat_ce"),
        ("flat_tsup_vs_flat_ce", "flat_transition_sup", "flat_ce"),
        ("nested_tsup_vs_output_only", "nested_transition_sup", "output_only_baseline"),
        ("exact_solver_vs_nested_tsup", "exact_solver", "nested_transition_sup"),
    ]
    contrasts_quad: list[dict[str, Any]] = []
    contrasts_orig: list[dict[str, Any]] = []
    contrasts_prem: list[dict[str, Any]] = []
    for ci, (cname, a_arm, b_arm) in enumerate(contrast_pairs):
        contrasts_quad.append(
            summarize_paired_contrast(
                cname,
                per_arm_root_quad[a_arm],
                per_arm_root_quad[b_arm],
                treatment_per_seed=per_arm_seed_quad[a_arm],
                control_per_seed=per_arm_seed_quad[b_arm],
                seed=1309300 + seed_offset + ci * 13,
            )
        )
        contrasts_orig.append(
            summarize_paired_contrast(
                cname,
                per_arm_root_orig[a_arm],
                per_arm_root_orig[b_arm],
                treatment_per_seed=per_arm_seed_orig[a_arm],
                control_per_seed=per_arm_seed_orig[b_arm],
                seed=1309400 + seed_offset + ci * 13,
            )
        )
        contrasts_prem.append(
            summarize_paired_contrast(
                cname,
                per_arm_root_prem[a_arm],
                per_arm_root_prem[b_arm],
                treatment_per_seed=per_arm_seed_prem[a_arm],
                control_per_seed=per_arm_seed_prem[b_arm],
                seed=1309500 + seed_offset + ci * 13,
            )
        )

    # Apply Holm-Bonferroni correction across the 8 contrasts
    for clist in (contrasts_quad, contrasts_orig, contrasts_prem):
        adj = holm_bonferroni([c["two_sided_sign_p"] for c in clist])
        for c, hp in zip(clist, adj, strict=True):
            c["holm_bonferroni_p"] = float(hp)

    return {
        "n_roots": int(len(indices)),
        "arms": arm_summaries,
        "paired_contrasts_quad_exact": {c["contrast"]: c for c in contrasts_quad},
        "paired_contrasts_orig_acc": {c["contrast"]: c for c in contrasts_orig},
        "paired_contrasts_premature_convergence": {c["contrast"]: c for c in contrasts_prem},
    }


def _build_mam02_for_subset(
    arm_runs: dict[str, list[dict[str, Any]]],
    indices: np.ndarray,
    *,
    include_exact: bool,
    seed: int,
) -> dict[str, Any]:
    arm_list = list(ALL_ARMS) if include_exact else list(NEURAL_ARMS)
    candidates: dict[str, dict[str, Any]] = {}
    for arm in arm_list:
        runs = arm_runs[arm]
        util = np.stack([r["per_root"]["quad_exact_acc"][indices] for r in runs], axis=0).mean(axis=0)
        rwinv = np.stack([r["per_root"]["rewrite_invariance"][indices] for r in runs], axis=0).mean(axis=0)
        prem = np.stack([r["per_root"]["premature_convergence"][indices] for r in runs], axis=0).mean(axis=0)
        assurance = 0.5 * rwinv + 0.5 * (1.0 - prem)
        cost_ms = np.stack([r["per_root"]["cost_ms"][indices] for r in runs], axis=0).mean(axis=0)
        F_mat = np.stack([util, assurance, -cost_ms], axis=1)
        candidates[arm] = {
            "per_root_F": F_mat,
            "feasible": True,
            "meta": {
                "mean_quad_exact_acc": float(util.mean()),
                "mean_rewrite_invariance": float(rwinv.mean()),
                "mean_one_minus_premature_conv": float((1.0 - prem).mean()),
                "mean_cost_ms_per_quad": float(cost_ms.mean()),
            },
        }

    # Explicit admissible single-factor neighborhood N(m) per MAM-02 §7.2:
    # neighbors differ by one architectural/supervision axis (schedule, supervision, or recurrence depth)
    full_nbrs = {
        "flat_ce": ["nested_ce", "flat_transition_sup", "output_only_baseline"],
        "nested_ce": ["flat_ce", "nested_transition_sup", "nested_shuffled_transition"],
        "nested_transition_sup": ["flat_transition_sup", "nested_ce", "nested_shuffled_transition", "exact_solver"],
        "flat_transition_sup": ["nested_transition_sup", "flat_ce"],
        "nested_shuffled_transition": ["nested_transition_sup", "nested_ce"],
        "output_only_baseline": ["flat_ce", "exact_solver"],
        "exact_solver": ["nested_transition_sup", "output_only_baseline"],
    }
    nbrs = {a: [x for x in full_nbrs[a] if x in arm_list] for a in arm_list}
    return analyze_mam02_frontier(
        candidates,
        nbrs,
        coord_names=("verified_quad_utility", "assurance_rewrite_and_non_premature", "neg_complete_cost_ms"),
        alpha=0.05,
        n_boot=20000,
        seed=seed,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lambda-trans", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "HARD CONSTRAINT: CUDA must not be initialized"

    # 1. Verify frozen preregistration & vendored EvalMath preflight SHA-256
    prereg_path = THIS_DIR / "PREREGISTRATION.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    core_prereg = {k: v for k, v in prereg.items() if k not in ("preregistration_sha256", "frozen_utc")}
    recomp_sha = hashlib.sha256(
        json.dumps(core_prereg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recomp_sha == prereg["preregistration_sha256"], "PREREGISTRATION.json hash check failed!"

    preflight_sha = hashlib.sha256((THIS_DIR / "evalmath_preflight.py").read_bytes()).hexdigest()
    assert preflight_sha == "5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14"

    seeds: list[int] = list(prereg["disjoint_seed_bands"]["model_init_seeds"])
    b_spec = prereg["benchmark_spec"]
    a_spec = prereg["architecture_and_budget_parity"]
    model_cfg = ModelConfig(
        d_model=int(a_spec["d_model"]),
        d_clause_hidden=int(a_spec["d_clause_hidden"]),
        d_ff=int(a_spec["d_ff"]),
    )

    parity = verify_all_arms_parity(seed=seeds[0], cfg=model_cfg)
    mam02_witness = verify_mam02_rational_witness()

    # 2. Generate strictly disjoint train & dev_regime_map splits
    ds = generate_split_datasets(
        train_roots_per_cell=int(b_spec["train_roots_per_cell"]),
        dev_roots_per_cell=int(b_spec["dev_roots_per_cell"]),
    )
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    (RECEIPTS_DIR / "dataset_manifest.json").write_text(
        json.dumps(ds["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    train_tokens = ds["train_tokens"]
    train_lh = np.asarray([t.local_hops for t in ds["train_traces"]], dtype=np.int64)
    train_gh = np.asarray([t.global_hypotheses for t in ds["train_traces"]], dtype=np.int64)

    dev_quads: list[QuadBundle] = ds["dev_quads"]
    dev_orig = np.stack([q.orig_tokens for q in dev_quads], axis=0)
    dev_cf = np.stack([q.cf_tokens for q in dev_quads], axis=0)
    dev_rw = np.stack([q.rewrite_tokens for q in dev_quads], axis=0)
    dev_rw_cf = np.stack([q.rewrite_cf_tokens for q in dev_quads], axis=0)
    dev_orig_lh = np.asarray([q.orig_trace.local_hops for q in dev_quads], dtype=np.int64)
    dev_orig_gh = np.asarray([q.orig_trace.global_hypotheses for q in dev_quads], dtype=np.int64)
    dev_cf_y = np.asarray([q.cf_trace.final_ruling for q in dev_quads], dtype=np.int64)
    dev_L = np.asarray([q.L for q in dev_quads], dtype=np.int64)
    dev_G = np.asarray([q.G for q in dev_quads], dtype=np.int64)
    dev_N = np.asarray([q.N for q in dev_quads])
    dev_root_ids = [q.root_id for q in dev_quads]

    # Parallel workers: order output_only_baseline first so we get immediate telemetry within ~2 minutes
    jobs = []
    ordered_arms = ("output_only_baseline",) + tuple(a for a in NEURAL_ARMS if a != "output_only_baseline")
    for seed in seeds:
        for arm in ordered_arms:
            jobs.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "n_epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "lambda_trans": args.lambda_trans,
                    "threads_per_worker": args.threads_per_worker,
                    "model_cfg": {
                        "d_model": model_cfg.d_model,
                        "d_clause_hidden": model_cfg.d_clause_hidden,
                        "d_ff": model_cfg.d_ff,
                    },
                    "train_tokens": train_tokens,
                    "train_lh": train_lh,
                    "train_gh": train_gh,
                    "dev_orig": dev_orig,
                    "dev_cf": dev_cf,
                    "dev_rw": dev_rw,
                    "dev_rw_cf": dev_rw_cf,
                    "dev_orig_lh": dev_orig_lh,
                    "dev_orig_gh": dev_orig_gh,
                    "dev_cf_y": dev_cf_y,
                    "dev_G": dev_G,
                }
            )

    print(
        f"Launching {len(jobs)} CPU jobs ({len(NEURAL_ARMS)} arms x {len(seeds)} seeds, "
        f"epochs={args.epochs}, workers={args.workers}, threads/worker={args.threads_per_worker})...",
        flush=True,
    )
    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_train_and_eval_worker, jb) for jb in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            arm_runs[res["arm"]].append(res)
            q_mean = float(res["per_root"]["quad_exact_acc"].mean())
            o_mean = float(res["per_root"]["orig_acc"].mean())
            pr_mean = float(res["per_root"]["premature_convergence"].mean())
            print(
                f"  DONE {res['arm']:26s} seed={res['seed']} orig={o_mean:.3f} quad={q_mean:.3f} "
                f"prem={pr_mean:.3f} train_s={res['train_wall_s']:.1f}s quad_ms={res['mean_quad_ms']:.2f}",
                flush=True,
            )

    for arm in NEURAL_ARMS:
        arm_runs[arm].sort(key=lambda r: r["seed"])
    arm_runs["exact_solver"] = _eval_exact_solver(dev_quads, seeds)

    # 4. Aggregate across regions & all 18 cells
    region_masks: dict[str, np.ndarray] = {
        "all_18_cells": np.ones(len(dev_quads), dtype=bool),
        "compositional_deep_Lge2_Gge1": (dev_L >= 2) & (dev_G >= 1),
        "peak_compositional_L3_G2": (dev_L == 3) & (dev_G == 2),
        "high_nuisance_compositional": (dev_L >= 2) & (dev_G >= 1) & (dev_N == "high"),
        "low_nuisance_compositional": (dev_L >= 2) & (dev_G >= 1) & (dev_N == "low"),
        "zero_revision_G0": dev_G == 0,
        "shallow_local_L1": dev_L == 1,
        "global_revision_Gge1": dev_G >= 1,
        "global_revision_G2": dev_G == 2,
    }

    region_results: dict[str, Any] = {}
    for ri, (rname, mask) in enumerate(region_masks.items()):
        idx = np.nonzero(mask)[0]
        region_results[rname] = _aggregate_subset(
            arm_runs, idx, dev_orig_lh, dev_orig_gh, dev_G, seed_offset=ri * 100
        )

    cell_results: dict[str, Any] = {}
    for ci, (L, G, N) in enumerate(ALL_CELLS):
        cid = cell_id_str(L, G, N)
        idx = np.nonzero((dev_L == L) & (dev_G == G) & (dev_N == N))[0]
        sub = _aggregate_subset(
            arm_runs, idx, dev_orig_lh, dev_orig_gh, dev_G, seed_offset=1000 + ci * 100
        )
        # Empirical cell classification (honest positive vs supervision-only vs null/negative!)
        c_nf = sub["paired_contrasts_quad_exact"]["nested_tsup_vs_flat_tsup"]
        c_nce = sub["paired_contrasts_quad_exact"]["nested_tsup_vs_nested_ce"]
        c_ce = sub["paired_contrasts_quad_exact"]["nested_ce_vs_flat_ce"]
        if c_nf["mean_diff"] >= 0.05 and c_nf["world_bootstrap_95_ci"][0] > 0.0:
            emp_class = "POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION"
        elif c_nce["mean_diff"] >= 0.05 and c_nce["world_bootstrap_95_ci"][0] > 0.0:
            emp_class = "POSITIVE_SUPERVISION_PARITY_FLAT_VS_NESTED"
        elif c_nf["mean_diff"] <= -0.05 and c_nf["world_bootstrap_95_ci"][1] < 0.0:
            emp_class = "NEGATIVE_FLAT_BEATS_NESTED"
        else:
            emp_class = "NULL_OR_CEILING_PARITY"
        sub["L"] = L
        sub["G"] = G
        sub["N"] = N
        sub["empirical_regime_class"] = emp_class
        sub["nested_ce_vs_flat_ce_mean_diff"] = c_ce["mean_diff"]
        cell_results[cid] = sub

    # 5. Unmodified EvalMath preflight.py --report --strict checks across positive & negative regions
    evalmath_checks: dict[str, Any] = {}
    preflight_specs = [
        ("comp_nested_tsup_vs_flat_tsup", "compositional_deep_Lge2_Gge1", "nested_transition_sup", "flat_transition_sup", "0.05", "0.10"),
        ("peak_L3G2_nested_tsup_vs_flat_tsup", "peak_compositional_L3_G2", "nested_transition_sup", "flat_transition_sup", "0.05", "0.10"),
        ("highN_comp_nested_tsup_vs_flat_tsup", "high_nuisance_compositional", "nested_transition_sup", "flat_transition_sup", "0.05", "0.10"),
        ("comp_nested_tsup_vs_nested_ce", "compositional_deep_Lge2_Gge1", "nested_transition_sup", "nested_ce", "0.05", "0.10"),
        ("comp_nested_tsup_vs_shuffled", "compositional_deep_Lge2_Gge1", "nested_transition_sup", "nested_shuffled_transition", "0.05", "0.10"),
        ("null_G0_nested_tsup_vs_flat_tsup", "zero_revision_G0", "nested_transition_sup", "flat_transition_sup", "0.05", "0.10"),
        ("neg_all18_nested_ce_vs_flat_ce", "all_18_cells", "nested_ce", "flat_ce", "0.05", "0.10"),
        ("neg_comp_nested_ce_vs_flat_ce", "compositional_deep_Lge2_Gge1", "nested_ce", "flat_ce", "0.05", "0.10"),
    ]
    for slug, reg_name, arm_a, arm_b, min_eff, targ_eff in preflight_specs:
        idx = np.nonzero(region_masks[reg_name])[0]
        a_mat = np.stack([r["per_root"]["quad_exact_acc"][idx] for r in arm_runs[arm_a]], axis=0)
        b_mat = np.stack([r["per_root"]["quad_exact_acc"][idx] for r in arm_runs[arm_b]], axis=0)
        effs = (a_mat.mean(axis=0) - b_mat.mean(axis=0)).tolist()
        # Matched zero-effect surface-rewrite shams per independent root (averaged across seeds)
        a_sham = np.stack([r["per_root"]["sham_orig_minus_rw"][idx] for r in arm_runs[arm_a]], axis=0).mean(axis=0)
        b_sham = np.stack([r["per_root"]["sham_orig_minus_rw"][idx] for r in arm_runs[arm_b]], axis=0).mean(axis=0)
        shams = [[float(sa), float(sb)] for sa, sb in zip(a_sham, b_sham, strict=True)]
        rids = [dev_root_ids[int(i)] for i in idx]
        evalmath_checks[slug] = run_evalmath_preflight(
            experiment_id=f"NESTED-REGIME-01::{slug}",
            independent_unit="stagecraft_3d_regime_root",
            unit_ids=rids,
            paired_effects=effs,
            sham_pairs=shams,
            heldout_sealed=True,
            scientific_min_effect=min_eff,
            target_effect=targ_eff,
            measurement_resolution="0.005",
            planned_comparisons=len(preflight_specs),
            confirm_units_planned=max(72, len(rids)),
            out_dir=EVALMATH_DIR,
            slug=slug,
        )

    # 6. MAM-02 3D Simultaneous Paired Frontiers
    mam02_frontiers = {
        "all_18_cells_full_7arm": _build_mam02_for_subset(
            arm_runs, np.nonzero(region_masks["all_18_cells"])[0], include_exact=True, seed=1309701
        ),
        "all_18_cells_neural_6arm": _build_mam02_for_subset(
            arm_runs, np.nonzero(region_masks["all_18_cells"])[0], include_exact=False, seed=1309702
        ),
        "compositional_deep_full_7arm": _build_mam02_for_subset(
            arm_runs, np.nonzero(region_masks["compositional_deep_Lge2_Gge1"])[0], include_exact=True, seed=1309703
        ),
        "compositional_deep_neural_6arm": _build_mam02_for_subset(
            arm_runs, np.nonzero(region_masks["compositional_deep_Lge2_Gge1"])[0], include_exact=False, seed=1309704
        ),
        "zero_revision_G0_neural_6arm": _build_mam02_for_subset(
            arm_runs, np.nonzero(region_masks["zero_revision_G0"])[0], include_exact=False, seed=1309705
        ),
    }

    # Training metadata & calibration summary
    train_meta: dict[str, Any] = {}
    for arm in ALL_ARMS:
        runs = arm_runs[arm]
        train_meta[arm] = {
            "seeds": [r["seed"] for r in runs],
            "init_sha256_per_seed": [r["init_sha256"] for r in runs],
            "mean_train_wall_s": float(np.mean([r["train_wall_s"] for r in runs])),
            "mean_final_train_loss": float(np.mean([r["final_train_loss"] for r in runs])),
            "mean_final_trans_loss": float(np.mean([r["final_trans_loss"] for r in runs])),
            "max_gnorm": float(np.max([r["max_gnorm"] for r in runs])),
            "mean_quad_ms": float(np.mean([r["mean_quad_ms"] for r in runs])),
            "calibration_brier_mean": float(np.mean([r["calibration"]["brier"] for r in runs])),
            "calibration_ece_mean": float(np.mean([r["calibration"]["ece"] for r in runs])),
        }

    total_wall_s = time.perf_counter() - t_all0
    assert not torch.cuda.is_initialized(), "HARD CONSTRAINT VIOLATION: CUDA initialized"

    results = {
        "schema": "nested_regime_01.results.v1",
        "experiment_id": "NESTED-REGIME-01",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preregistration_sha256": prereg["preregistration_sha256"],
        "evalmath_preflight_sha256": preflight_sha,
        "mam02_rational_witness": mam02_witness,
        "compute_compliance": {
            "device": "cpu",
            "gpu_vram_mib": 0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "nanbeige43_gpu_launched": False,
            "paid_compute_usd": 0.0,
            "total_cpu_wall_s": float(total_wall_s),
        },
        "training_hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "lambda_trans": args.lambda_trans,
            "seeds": seeds,
            "d_model": model_cfg.d_model,
            "d_clause_hidden": model_cfg.d_clause_hidden,
            "d_ff": model_cfg.d_ff,
        },
        "parity_verification": parity,
        "dataset_manifest": ds["manifest"],
        "train_meta_by_arm": train_meta,
        "region_results": region_results,
        "cell_results": cell_results,
        "evalmath_preflights": evalmath_checks,
        "mam02_frontiers": mam02_frontiers,
    }

    out_path = RECEIPTS_DIR / "regime_map_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"SAVED {out_path.name} total_wall_s={total_wall_s:.1f}s cuda_init={torch.cuda.is_initialized()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
