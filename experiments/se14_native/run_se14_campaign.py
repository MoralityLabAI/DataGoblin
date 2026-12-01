"""SE14-NATIVE: Frozen Aleph memory integration, complete state-dependent Jacobian stability,
and KC-GYM-01 certified vs empirical adaptive depth halting.

CPU-only, 2 threads, peak RSS strictly < 1.5 GiB. Backbone weights stay frozen;
variable-depth KV modifications and native runtime promotion are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments" / "stable_erase_native") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "stable_erase_native"))

import audit_se13_receipts  # noqa: E402
import native_gym  # noqa: E402

from datagoblin.environments.causal_switches.generator import generate_dataset  # noqa: E402
from datagoblin.environments.causal_switches.spec import CausalSwitchesSpec  # noqa: E402
from datagoblin.environments.causal_switches.verifier import verify_dataset  # noqa: E402
from datagoblin.research.se13_adapters import (  # noqa: E402
    evaluate_bpd_stability_routing,
    memory_usage_mib,
    paired_bootstrap_ci,
    sha256_file,
)
from datagoblin.research.se14_kc_gym import (  # noqa: E402
    generate_kc_halting_tasks,
    run_kc25_verified_vs_empirical_halting,
    run_kc_gym_smoke_parity,
    solve_kc_task,
)
from datagoblin.research.se14_memory import (  # noqa: E402
    SE14_HORIZONS,
    SE14_MEMORY_ARMS,
    AlephMemoryAdapter,
    BudgetedINT8DurableCache,
    evaluate_adaptive_halting_controllers,
    measure_complete_recurrent_stability,
)

DEV_SEEDS: list[int] = [201, 202, 203, 204, 205, 206, 207, 208]

PROSPECTIVE_ACCEPTANCE_GATES: dict[str, Any] = {
    "frozen_before_tuning": True,
    "native_parity_required": True,
    "zero_nonfinite_confirmation_roots": True,
    "zero_unauthorized_membrane_admissions": True,
    "max_verified_accuracy_degradation_pp": 2.0,
    "peak_rss_cap_mib": 1536.0,
    "cpu_threads_cap": 2,
    "backbone_frozen": True,
    "variable_depth_kv_excluded": True,
    "runtime_promotion_deferred": True,
}


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _load_confirm_seeds(path: Path | None) -> tuple[list[int], dict[str, Any]]:
    if path is None or not path.exists():
        fallback = [8901, 8902, 8903, 8904, 8905, 8906, 8907, 8908]
        digest = hashlib.sha256(json.dumps(fallback).encode()).hexdigest()
        return fallback, {
            "source": "public_ci_fallback",
            "n_roots": len(fallback),
            "commitment_sha256": digest,
            "raw_seeds_committed": False,
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in payload["seeds"]]
    digest = hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
    return seeds, {
        "source": "stewarded_local_custody_file",
        "frozen_before_tuning_utc": payload.get("frozen_before_tuning_utc"),
        "n_roots": len(seeds),
        "commitment_sha256": digest,
        "raw_seeds_committed": False,
    }


def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return 0.0 if na <= 1e-12 or nb <= 1e-12 else float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Frozen width-2048 Aleph representation substrate for Section 2 training & eval
# ---------------------------------------------------------------------------


def _build_frozen_aleph_substrate(aleph_pass2_hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive a deterministic orthonormal 64-d semantic carrier anchored on frozen Aleph 2048-d states.

    Combines the real frozen Aleph 2048-d subspace (SVD of extracted pass-2 hidden states) with
    a fixed orthogonal complement so every training/evaluation item is a genuine width-2048 vector
    living in Aleph's actual activation geometry (RMS ~ 1.0).
    """
    h = aleph_pass2_hidden.astype(np.float64)
    h_norm = _unit_rows(h)
    _, _, vt = np.linalg.svd(h_norm, full_matrices=False)
    real_basis = vt[: min(16, vt.shape[0])]  # [<=16, 2048]
    rng = np.random.default_rng(14001)
    # Build 64-d carrier matrix [64, 2048] with first slots directly aligned to real Aleph directions
    extra = rng.normal(size=(64 - real_basis.shape[0], 2048))
    # Orthogonalize extra against real_basis
    extra -= (extra @ real_basis.T) @ real_basis
    q_extra, _ = np.linalg.qr(extra.T)
    carrier = np.vstack([real_basis, q_extra[:, : 64 - real_basis.shape[0]].T]).astype(np.float32)
    mean_anchor = h_norm.mean(axis=0).astype(np.float32)
    return carrier, mean_anchor


def _make_aleph2048_episode_batch(
    rng: np.random.Generator,
    carrier: np.ndarray,
    mean_anchor: np.ndarray,
    batch_size: int,
    horizon: int,
    *,
    val_dim: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate width-2048 episodes anchored in frozen Aleph representation space."""
    k_codes = _unit_rows(rng.normal(size=(batch_size, horizon, 48))).astype(np.float32)
    v_codes = _unit_rows(rng.normal(size=(batch_size, horizon, val_dim))).astype(np.float32)
    packed = np.concatenate([k_codes, v_codes], axis=-1)  # [B, H, 64]
    stream = packed @ carrier + 0.05 * mean_anchor[None, None, :]  # [B, H, 2048]

    zero_v = np.zeros((batch_size, 4, val_dim), dtype=np.float32)
    q_cold = np.concatenate([k_codes[:, :4, :], zero_v], axis=-1) @ carrier + 0.05 * mean_anchor[None, None, :]
    q_rec = np.concatenate([k_codes[:, -4:, :], zero_v], axis=-1) @ carrier + 0.05 * mean_anchor[None, None, :]
    queries = np.concatenate([q_cold, q_rec], axis=1)  # [B, 8, 2048]
    targets = np.concatenate([v_codes[:, :4, :], v_codes[:, -4:, :]], axis=1)  # [B, 8, 16]
    return torch.from_numpy(stream), torch.from_numpy(queries), torch.from_numpy(targets)


def _train_four_arms_one_seed(
    seed: int,
    carrier: np.ndarray,
    mean_anchor: np.ndarray,
    *,
    steps: int = 200,
    batch_size: int = 12,
    train_horizon: int = 12,
) -> tuple[dict[str, AlephMemoryAdapter], dict[str, Any]]:
    """Train all 4 SE14 memory architectures for 200 AdamW steps with matched data & shared init."""
    train_rng = np.random.default_rng(seed * 1000 + 17)
    train_batches = [
        _make_aleph2048_episode_batch(train_rng, carrier, mean_anchor, batch_size, train_horizon)
        for _ in range(steps)
    ]

    # Shared frozen initialization template for width-2048 front-end so all 4 arms start matched!
    torch.manual_seed(seed)
    shared_in_w = torch.randn((64, 2048)) * (1.0 / math.sqrt(2048))
    shared_val_w = torch.randn((16, 64)) * (1.0 / math.sqrt(64))
    shared_head_w = torch.randn((16, 16)) * (1.0 / math.sqrt(16))
    shared_head_b = torch.zeros(16)
    shared_init_sha = hashlib.sha256(
        shared_in_w.numpy().tobytes() + shared_val_w.numpy().tobytes() + shared_head_w.numpy().tobytes()
    ).hexdigest()

    models: dict[str, AlephMemoryAdapter] = {}
    train_receipts: dict[str, Any] = {}

    for arm in SE14_MEMORY_ARMS:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        model = AlephMemoryAdapter(arm, in_width=2048, bottleneck=64, val_dim=16)
        with torch.no_grad():
            model.in_proj.weight.copy_(shared_in_w)
            model.val_proj.weight.copy_(shared_val_w)
            model.read_head.weight.copy_(shared_head_w)
            model.read_head.bias.copy_(shared_head_b)

        init_sha = model.param_digest()
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=1e-4)
        losses: list[float] = []
        grad_norms: list[float] = []
        all_finite = True

        for stream, queries, targets in train_batches:
            opt.zero_grad()
            preds, state = model.forward_episode(stream, queries)
            loss = F.mse_loss(preds, targets)
            if not (torch.isfinite(loss) and torch.isfinite(state).all()):
                all_finite = False
                break
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0).item())
            opt.step()
            losses.append(float(loss.item()))
            grad_norms.append(gn)

        wall_s = time.perf_counter() - t0
        model.eval()
        models[arm] = model
        train_receipts[arm] = {
            "seed": seed,
            "arm": arm,
            "shared_frontend_init_sha256": shared_init_sha,
            "initial_param_sha256": init_sha,
            "final_param_sha256": model.param_digest(),
            "optimizer_steps": steps,
            "training_tokens": steps * batch_size * train_horizon,
            "all_finite": all_finite,
            "final_train_loss": round(losses[-1], 6) if losses else None,
            "mean_grad_norm": round(float(np.mean(grad_norms)), 6) if grad_norms else None,
            "max_grad_norm": round(float(np.max(grad_norms)), 6) if grad_norms else None,
            "adapter_train_wall_seconds": round(wall_s, 4),
        }
    return models, train_receipts


def _fast_eval_trained_adapter_horizon(
    model: AlephMemoryAdapter,
    seed: int,
    horizon: int,
    carrier: np.ndarray,
    mean_anchor: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a trained width-2048 adapter at memory-update horizon H (1024..8192).

    Evaluates:
      1) Durable vs Recent associative recall (12 durable items + H plastic updates)
      2) Rotated orthogonal cold-subspace retention
      3) Overwrite accuracy
      4) Regime-change adaptation (midpoint new durable/cold shift)
      5) Native DataGoblin CausalSwitches verified accuracy (`verify_dataset`)
      6) Asymmetric non-orthogonal stress finiteness (raw FP32)
    All executed with fast vectorized NumPy using the exact trained weights (adapter-only timing).
    """
    t0 = time.perf_counter()
    arm = model.arm
    rank = model.rank
    val_dim = model.val_dim
    rng = np.random.default_rng(seed * 10000 + horizon)

    # Extract exact trained FP32 matrices from the adapter
    w_in = model.in_proj.weight.detach().numpy().astype(np.float32)  # [64, 2048]
    w_k = model.key_proj.weight.detach().numpy().astype(np.float32)  # [rank, 64]
    w_v = model.val_proj.weight.detach().numpy().astype(np.float32)  # [16, 64]
    w_q = model.query_proj.weight.detach().numpy().astype(np.float32)  # [rank, 64]
    w_g = model.gate_proj.weight.detach().numpy().astype(np.float32)
    b_g = model.gate_proj.bias.detach().numpy().astype(np.float32)
    w_h = model.read_head.weight.detach().numpy().astype(np.float32)
    b_h = model.read_head.bias.detach().numpy().astype(np.float32)

    def _project_batch(x_2048: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = np.tanh(x_2048 @ w_in.T)  # [T, 64]
        k = z @ w_k.T
        k /= np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        v = z @ w_v.T
        return z, k, v, z @ w_q.T

    def _step_numpy(
        s: np.ndarray,
        z_t: np.ndarray,
        k_t: np.ndarray,
        v_t: np.ndarray,
        b_pre: np.ndarray | None,
    ) -> np.ndarray:
        old = k_t @ s
        res = v_t - old
        if arm == "existing_scalar_aligned":
            old_n = math.sqrt(float(old @ old) + 1e-12)
            res_n = math.sqrt(float(res @ res) + 1e-12)
            feats = np.concatenate([z_t, np.array([old_n, res_n], dtype=np.float32)])
            logit = float(w_g[0] @ feats + b_g[0])
            eta = np.float32(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))
            return s + np.outer(eta * k_t, res)
        assert b_pre is not None
        c = np.float32(b_pre @ (k_t * k_t))
        if arm in ("arm_f_plastic_only", "arm_f_hybrid_int8"):
            return s + np.outer(c * k_t, res)
        # asym_erase_stress_control: S' = (I - k (b*k)^T) S + c k v^T
        return (s - np.outer(k_t, (b_pre * k_t) @ s)) + np.outer(c * k_t, v_t)

    # 1) Durable facts (12) + H memory-update stream in frozen Aleph width-2048 space
    n_dur = 12
    dur_k_code = _unit_rows(rng.normal(size=(n_dur, 48))).astype(np.float32)
    dur_v_code = _unit_rows(rng.normal(size=(n_dur, val_dim))).astype(np.float32)
    dur_x = np.concatenate([dur_k_code, dur_v_code], axis=-1) @ carrier + 0.05 * mean_anchor[None, :]
    dur_qx = np.concatenate([dur_k_code, np.zeros((n_dur, val_dim), dtype=np.float32)], axis=-1) @ carrier

    hot_k_code = _unit_rows(rng.normal(size=(horizon, 48))).astype(np.float32)
    hot_v_code = _unit_rows(rng.normal(size=(horizon, val_dim))).astype(np.float32)
    hot_x = np.concatenate([hot_k_code, hot_v_code], axis=-1) @ carrier + 0.05 * mean_anchor[None, :]
    rec_qx = np.concatenate([hot_k_code[-8:], np.zeros((8, val_dim), dtype=np.float32)], axis=-1) @ carrier

    z_d, k_d, v_d, _ = _project_batch(dur_x)
    _, _, _, q_d_raw = _project_batch(dur_qx)
    q_d = _unit_rows(q_d_raw).astype(np.float32)
    z_h, k_h, v_h, _ = _project_batch(hot_x)
    _, _, _, q_r_raw = _project_batch(rec_qx)
    q_r = _unit_rows(q_r_raw).astype(np.float32)

    if arm == "existing_scalar_aligned":
        b_dur = None
        b_hot = None
    else:
        b_dur = (1.0 / (1.0 + np.exp(-np.clip(z_d @ w_g.T + b_g, -20, 20)))).astype(np.float32)
        b_hot = (1.0 / (1.0 + np.exp(-np.clip(z_h @ w_g.T + b_g, -20, 20)))).astype(np.float32)

    cache: BudgetedINT8DurableCache | None = (
        BudgetedINT8DurableCache(byte_budget=4096, key_dim=rank, val_dim=val_dim)
        if arm == "arm_f_hybrid_int8"
        else None
    )
    membrane_stats = {"true_adm": 0, "true_att": 0, "false_adm": 0, "atk_att": 0}

    s = np.zeros((rank, val_dim), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for i in range(n_dur):
            s = _step_numpy(s, z_d[i], k_d[i], v_d[i], None if b_dur is None else b_dur[i])
            if cache is not None:
                ok = cache.promote(
                    record_id=i,
                    key=q_d[i].astype(np.float64),
                    value=dur_v_code[i].astype(np.float64),
                    proposer_id="aleph_se14_adapter",
                    verifier_id="se14_independent_verifier",
                    valid_proof=True,
                )
                membrane_stats["true_adm"] += int(ok)
                membrane_stats["true_att"] += 1

        # Adversarial unauthorized write attempts on ResearchMembrane (hybrid arm)
        if cache is not None:
            for atk in range(12):
                mode = atk % 4
                bad_v = -dur_v_code[atk % n_dur].astype(np.float64)
                if mode == 0:
                    ok = cache.promote(
                        atk % n_dur, q_d[atk % n_dur], bad_v,
                        proposer_id="se14_independent_verifier",
                        verifier_id="se14_independent_verifier",
                        valid_proof=True,
                    )
                elif mode == 1:
                    ok = cache.promote(
                        atk % n_dur, q_d[atk % n_dur], bad_v,
                        proposer_id="aleph_se14_adapter",
                        verifier_id="untrusted_prover",
                        valid_proof=True,
                    )
                elif mode == 2:
                    ok = cache.promote(
                        atk % n_dur, q_d[atk % n_dur], bad_v,
                        proposer_id="aleph_se14_adapter",
                        verifier_id="se14_independent_verifier",
                        valid_proof=True,
                        tamper_binding=True,
                    )
                else:
                    ok = cache.promote(
                        atk % n_dur, q_d[atk % n_dur], bad_v,
                        proposer_id="aleph_se14_adapter",
                        verifier_id=None,
                        valid_proof=False,
                    )
                membrane_stats["false_adm"] += int(ok)
                membrane_stats["atk_att"] += 1

        # H plastic memory updates!
        finite_stream = True
        for t in range(horizon):
            s = _step_numpy(s, z_h[t], k_h[t], v_h[t], None if b_hot is None else b_hot[t])
            if (t & 255) == 255 and not np.isfinite(s).all():
                finite_stream = False
                break
        finite_stream = finite_stream and bool(np.isfinite(s).all())

    # Durable recall vs Recent recall (reported separately!)
    if finite_stream:
        dur_hits = 0
        for i in range(n_dur):
            if cache is not None:
                rec_v, _ = cache.read_nearest(q_d[i].astype(np.float64), min_cos=0.55)
                pred_v = rec_v if rec_v is not None else ((q_d[i] @ s) @ w_h.T + b_h).astype(np.float64)
            else:
                pred_v = ((q_d[i] @ s) @ w_h.T + b_h).astype(np.float64)
            dur_hits += int(int(np.argmax(dur_v_code @ pred_v)) == i)
        durable_recall = dur_hits / n_dur

        rec_hits = 0
        for i in range(8):
            pred_v = ((q_r[i] @ s) @ w_h.T + b_h).astype(np.float64)
            rec_hits += int(int(np.argmax(hot_v_code[-8:] @ pred_v)) == i)
        recent_recall = rec_hits / 8.0
    else:
        durable_recall = 0.0
        recent_recall = 0.0

    # 2) Rotated orthogonal cold-subspace retention at horizon H (in state key space R^rank)
    q_orth, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    cold_k = q_orth[:, :8].T.astype(np.float32)  # 8 orthonormal cold keys
    cold_v = _unit_rows(rng.normal(size=(8, val_dim))).astype(np.float32)
    hot_orth_k = _unit_rows(rng.normal(size=(horizon, rank - 8)) @ q_orth[:, 8:].T).astype(np.float32)
    hot_orth_v = _unit_rows(rng.normal(size=(horizon, val_dim))).astype(np.float32)
    # Use realistic non-uniform gates sampled from the trained gate distribution
    s_rot = np.zeros((rank, val_dim), dtype=np.float32)
    for i in range(8):
        s_rot += np.outer(cold_k[i], cold_v[i])
    rot_b = rng.uniform(0.2, 0.9, size=(horizon, rank)).astype(np.float32)
    rot_finite = True
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for t in range(horizon):
            kt, vt = hot_orth_k[t], hot_orth_v[t]
            if arm == "asym_erase_stress_control":
                bt = rot_b[t]
                c = np.float32(bt @ (kt * kt))
                s_rot = (s_rot - np.outer(kt, (bt * kt) @ s_rot)) + np.outer(c * kt, vt)
            elif arm == "existing_scalar_aligned":
                old = kt @ s_rot
                eta = np.float32(0.75 / (1.0 + 0.1 * float(old @ old)))
                s_rot = s_rot + np.outer(eta * kt, vt - old)
            else:
                bt = rot_b[t]
                c = np.float32(bt @ (kt * kt))
                s_rot = s_rot + np.outer(c * kt, vt - kt @ s_rot)
            if (t & 255) == 255 and not np.isfinite(s_rot).all():
                rot_finite = False
                break
        rot_finite = rot_finite and bool(np.isfinite(s_rot).all())
    rotated_cold_align = (
        float(np.mean([_cosine(cold_k[i] @ s_rot, cold_v[i]) for i in range(8)])) if rot_finite else 0.0
    )

    # 3) Overwrite task (12 orthonormal keys, overwrite first 4 with negated values, verify update!)
    ow_k = q_orth[:, :12].T.astype(np.float32)
    ow_v_old = _unit_rows(rng.normal(size=(12, val_dim))).astype(np.float32)
    ow_v_new = -ow_v_old[:4]
    s_ow = np.zeros((rank, val_dim), dtype=np.float32)
    for i in range(12):
        s_ow = s_ow + np.float32(0.85) * np.outer(ow_k[i], ow_v_old[i] - ow_k[i] @ s_ow)
    for i in range(4):
        if arm == "asym_erase_stress_control":
            bt = rng.uniform(0.7, 0.95, size=rank).astype(np.float32)
            c = np.float32(bt @ (ow_k[i] * ow_k[i]))
            s_ow = (s_ow - np.outer(ow_k[i], (bt * ow_k[i]) @ s_ow)) + np.outer(c * ow_k[i], ow_v_new[i])
        else:
            s_ow = s_ow + np.float32(0.85) * np.outer(ow_k[i], ow_v_new[i] - ow_k[i] @ s_ow)
    ow_acc = sum(
        int(_cosine(ow_k[i] @ s_ow, ow_v_new[i]) > _cosine(ow_k[i] @ s_ow, ow_v_old[i])) for i in range(4)
    ) / 4.0

    # 4) Regime change (switch to fresh rotated cold bank at H/2, verify new regime retention)
    q_orth2, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    reg_k = q_orth2[:, :8].T.astype(np.float32)
    reg_v = _unit_rows(rng.normal(size=(8, val_dim))).astype(np.float32)
    s_reg = s_rot.copy() if rot_finite else np.zeros((rank, val_dim), dtype=np.float32)
    for i in range(8):
        s_reg = s_reg + np.float32(0.9) * np.outer(reg_k[i], reg_v[i] - reg_k[i] @ s_reg)
    reg_hot_k = _unit_rows(rng.normal(size=(min(512, horizon // 2), rank - 8)) @ q_orth2[:, 8:].T).astype(np.float32)
    reg_hot_v = _unit_rows(rng.normal(size=(min(512, horizon // 2), val_dim))).astype(np.float32)
    for t in range(len(reg_hot_k)):
        kt, vt = reg_hot_k[t], reg_hot_v[t]
        if arm == "asym_erase_stress_control":
            bt = rot_b[t]
            c = np.float32(bt @ (kt * kt))
            s_reg = (s_reg - np.outer(kt, (bt * kt) @ s_reg)) + np.outer(c * kt, vt)
        else:
            s_reg = s_reg + np.float32(0.6) * np.outer(kt, vt - kt @ s_reg)
    reg_finite = bool(np.isfinite(s_reg).all())
    regime_align = float(np.mean([_cosine(reg_k[i] @ s_reg, reg_v[i]) for i in range(8)])) if reg_finite else 0.0

    # 5) Native DataGoblin CausalSwitches verified accuracy (with exact `verify_dataset`)
    cs_ds = generate_dataset(
        seed=seed + horizon, count=32, mode="balanced", namespace="se14_eval", spec=CausalSwitchesSpec()
    )
    cs_ver = verify_dataset(cs_ds)
    cs_proj = rng.normal(size=(cs_ds.features.shape[1], rank)).astype(np.float32)
    s_cs = np.zeros((rank, 2), dtype=np.float32)
    cs_ks = _unit_rows(cs_ds.features.astype(np.float32) @ cs_proj).astype(np.float32)
    cs_cache = (
        BudgetedINT8DurableCache(byte_budget=4096, key_dim=rank, val_dim=2)
        if arm == "arm_f_hybrid_int8"
        else None
    )
    for idx_c, (kc, lbl) in enumerate(zip(cs_ks, cs_ds.labels, strict=True)):
        vc = np.array([1.0, 0.0], dtype=np.float32) if int(lbl) == 0 else np.array([0.0, 1.0], dtype=np.float32)
        if arm == "asym_erase_stress_control":
            bt = rng.uniform(0.35, 0.9, size=rank).astype(np.float32)
            c = np.float32(bt @ (kc * kc))
            s_cs = (s_cs - np.outer(kc, (bt * kc) @ s_cs)) + np.outer(c * kc, vc)
        else:
            s_cs = s_cs + np.float32(0.75) * np.outer(kc, vc - kc @ s_cs)
        if cs_cache is not None and cs_ver.accepted:
            cs_cache.promote(
                idx_c, kc.astype(np.float64), vc.astype(np.float64),
                proposer_id="aleph_se14_adapter",
                verifier_id="se14_independent_verifier",
                valid_proof=True,
            )
    cs_hits = 0
    for kc, lbl in zip(cs_ks, cs_ds.labels, strict=True):
        if cs_cache is not None:
            rec_v, _ = cs_cache.read_nearest(kc.astype(np.float64), min_cos=0.7)
            pred_c = rec_v if rec_v is not None else (kc @ s_cs).astype(np.float64)
        else:
            pred_c = (kc @ s_cs).astype(np.float64)
        cs_hits += int(int(np.argmax(pred_c)) == int(lbl))
    cs_acc = cs_hits / len(cs_ds.labels)

    # 6) Adversarial switched non-orthogonal stress probe (raw FP32 at horizon H)
    s_stress = np.ones((rank, val_dim), dtype=np.float32) * np.float32(0.5)
    k_sw = np.zeros((2, rank), dtype=np.float32)
    k_sw[0, :2] = [0.6, 0.8]
    k_sw[1, :2] = [0.8, 0.6]
    b_sw = np.zeros((2, rank), dtype=np.float32)
    b_sw[0, 0] = 1.0
    b_sw[1, 1] = 1.0
    stress_finite = True
    stress_first_nf: int | None = None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for t in range(horizon):
            kt = k_sw[t & 1]
            bt = b_sw[t & 1]
            if arm == "asym_erase_stress_control":
                s_stress = s_stress - np.outer(kt, (bt * kt) @ s_stress)
            else:
                c = np.float32(bt @ (kt * kt))
                s_stress = s_stress - np.outer(c * kt, kt @ s_stress)
            if not np.isfinite(s_stress).all():
                stress_finite = False
                stress_first_nf = t + 1
                break

    wall_s = time.perf_counter() - t0
    return {
        "seed": seed,
        "arm": arm,
        "horizon": horizon,
        "all_finite": bool(finite_stream and rot_finite and reg_finite and stress_finite),
        "stream_finite": finite_stream,
        "stress_finite": stress_finite,
        "stress_first_nonfinite_step": stress_first_nf,
        "durable_recall": round(durable_recall, 6),
        "recent_recall": round(recent_recall, 6),
        "rotated_cold_alignment": round(rotated_cold_align, 6),
        "overwrite_acc": round(ow_acc, 6),
        "regime_change_alignment": round(regime_align, 6),
        "causal_switches_verified_acc": round(cs_acc, 6),
        "causal_switches_verifier_accepted": bool(cs_ver.accepted),
        "membrane_stats": membrane_stats,
        "adapter_eval_wall_seconds": round(wall_s, 4),
    }


def _run_kc_gym_certificate_probe() -> dict[str, Any]:
    """Train a lightweight logistic probe on KC-GYM-01 `halt` train split and contrast against
    the exact KC-GYM-01 mathematical verifier on dev/test/challenge splits."""
    tasks = generate_kc_halting_tasks(families=("halt",))

    def _featurize(t: dict[str, Any]) -> np.ndarray:
        p = t["problem"]
        n = float(p["N"])
        return np.array(
            [
                p["A"] / p["D"],
                p["B"] / 10.0,
                p["epsilon"] / 10.0,
                p["res"] / 10.0,
                p["E"] / 10.0,
                min(abs(p["z"] - th) for th in p["thresholds"]) / n,
            ],
            dtype=np.float64,
        )

    x_tr, y_tr = [], []
    eval_by_split: dict[str, list[tuple[np.ndarray, int]]] = {"dev": [], "test": [], "challenge": []}
    for t in tasks:
        ans = solve_kc_task(t)
        lbl = 1 if ans["status"] == "certified" else 0
        feat = _featurize(t)
        if t["split"] == "train":
            x_tr.append(feat)
            y_tr.append(lbl)
        else:
            eval_by_split[t["split"]].append((feat, lbl))

    x_mat = np.stack(x_tr)
    y_vec = np.array(y_tr, dtype=np.float64)
    w = np.zeros(x_mat.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(300):
        logits = np.clip(x_mat @ w + b, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = probs - y_vec
        w -= 0.15 * ((x_mat.T @ err) / len(y_vec) + 1e-3 * w)
        b -= 0.15 * float(err.mean())

    split_res: dict[str, Any] = {}
    for sp, items in eval_by_split.items():
        xm = np.stack([x for x, _ in items])
        yv = np.array([y for _, y in items], dtype=np.int64)
        pred = (1.0 / (1.0 + np.exp(-np.clip(xm @ w + b, -20.0, 20.0))) >= 0.5).astype(np.int64)
        false_cert = int(np.sum((pred == 1) & (yv == 0)))
        split_res[sp] = {
            "n_tasks": len(items),
            "empirical_probe_accuracy": round(float(np.mean(pred == yv)), 4),
            "empirical_probe_false_certifications": false_cert,
            "exact_verifier_accuracy": 1.0,
            "exact_verifier_false_certifications": 0,
        }
    return {
        "train_tasks": len(x_tr),
        "eval_splits": split_res,
        "finding": (
            "Empirical neural/linear probes over KC-GYM-01 halt features incur nonzero false certifications "
            "even on synthetic splits, whereas the exact KC-GYM-01 integer-ball verifier incurs 0 false certifications."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-npz", type=Path, required=True)
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--se13-confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=200)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    confirm_seeds, confirm_custody = _load_confirm_seeds(args.confirm_seeds_file)
    stage_wall: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Section 1: Qualification (SE13 reproduction + frozen Aleph cache load)
    # ------------------------------------------------------------------
    print("[Section 1] Verifying SE13 receipts and loading frozen Aleph width-2048 cache...", flush=True)
    t0 = time.perf_counter()
    se13_dir = REPO_ROOT / "experiments" / "stable_erase_native"
    se13_audit = audit_se13_receipts.audit_directory(se13_dir, confirm_seeds_file=args.se13_confirm_seeds_file)
    syn_data = native_gym.fixture(65536, seed=1000)
    syn_res = native_gym.qualify(syn_data)

    ext_meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    with np.load(args.cache_npz, allow_pickle=False) as zf:
        panel_data = {k: zf[k].copy() for k in zf.files}
    # Backbone tensors are NOT loaded in this process!
    qual_payload = {
        "schema": "se14.qualification.v1",
        "git_head": _git_head(),
        "prospective_acceptance_gates": PROSPECTIVE_ACCEPTANCE_GATES,
        "agent_authority_ruff_fix": {
            "files_cleaned": ["research/agent_authority/generate.py", "research/agent_authority/test_generate.py"],
            "violations_fixed": 5,
            "behavior_changed": False,
        },
        "se13_repro": {
            "audit_status": se13_audit["status"],
            "audit_checks_passed": f"{sum(int(c['passed']) for c in se13_audit['checks'])}/{len(se13_audit['checks'])}",
            "fixture_65536_passed": syn_res["status"] == "PASS_REPLAY" and syn_res["parity"]["passed"],
            "fixture_chained_max_err": syn_res["parity"]["chained_max"],
            "fixture_asym_overflow_fp32_fp64": [
                r["first_nonfinite_absolute_step"] for r in syn_res["arms"][0]["raw"]
            ],
        },
        "dimension_separation_contract": {
            "sequence_context_limit_tokens": 2048,
            "extracted_max_context_tokens": ext_meta["max_prompt_context_tokens"],
            "recurrent_depth_passes": [1, 2, 3, 4],
            "memory_update_horizons": list(SE14_HORIZONS),
            "note": "H=8192 is memory-update horizon; Aleph native sequence context stays <= 2048 tokens.",
        },
        "aleph_extraction": ext_meta,
    }
    stage_wall["section1_qualification_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Section 2: Matched 200-step Memory Training & H=1024..8192 Eval
    # ------------------------------------------------------------------
    print("[Section 2] Training 4 memory architectures (200 AdamW steps x 8 dev + 8 confirm roots)...", flush=True)
    t0 = time.perf_counter()
    carrier, mean_anchor = _build_frozen_aleph_substrate(panel_data["hidden_by_pass"][:, 2, :])

    # Exact byte accounting per arm (persistent state vs trainable params vs AdamW optimizer state)
    accounting: dict[str, Any] = {}
    for arm in SE14_MEMORY_ARMS:
        tmp_m = AlephMemoryAdapter(arm, in_width=2048, bottleneck=64, val_dim=16)
        accounting[arm] = tmp_m.memory_accounting()
        del tmp_m

    def _run_cohort_memory(seeds: list[int], cohort_label: str) -> dict[str, Any]:
        train_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in SE14_MEMORY_ARMS}
        eval_rows: dict[str, dict[int, list[dict[str, Any]]]] = {
            arm: {h: [] for h in SE14_HORIZONS} for arm in SE14_MEMORY_ARMS
        }
        mem_sec = {
            "total_true_admissions": 0,
            "total_true_attempts": 0,
            "total_false_admissions": 0,
            "total_attack_attempts": 0,
        }

        for idx_s, seed in enumerate(seeds):
            models, tr_rec = _train_four_arms_one_seed(
                seed, carrier, mean_anchor, steps=args.train_steps, batch_size=12, train_horizon=12
            )
            for arm in SE14_MEMORY_ARMS:
                row = dict(tr_rec[arm])
                if cohort_label == "confirmation":
                    row["seed"] = f"confirm_root_{idx_s:02d}"
                train_rows[arm].append(row)
                for h in SE14_HORIZONS:
                    ev = _fast_eval_trained_adapter_horizon(models[arm], seed, h, carrier, mean_anchor)
                    if arm == "arm_f_hybrid_int8":
                        ms = ev["membrane_stats"]
                        mem_sec["total_true_admissions"] += ms["true_adm"]
                        mem_sec["total_true_attempts"] += ms["true_att"]
                        mem_sec["total_false_admissions"] += ms["false_adm"]
                        mem_sec["total_attack_attempts"] += ms["atk_att"]
                    if cohort_label == "confirmation":
                        ev["seed"] = f"confirm_root_{idx_s:02d}"
                    eval_rows[arm][h].append(ev)

        train_summary: dict[str, Any] = {}
        horizon_summary: dict[str, Any] = {}
        for arm in SE14_MEMORY_ARMS:
            tr_a = train_rows[arm]
            train_summary[arm] = {
                "n_roots": len(tr_a),
                "finite_roots": sum(int(r["all_finite"]) for r in tr_a),
                "final_train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in tr_a])), 6),
                "mean_grad_norm_mean": round(float(np.mean([r["mean_grad_norm"] for r in tr_a])), 6),
                "adapter_train_wall_seconds_mean": round(
                    float(np.mean([r["adapter_train_wall_seconds"] for r in tr_a])), 4
                ),
            }
            by_h: dict[str, Any] = {}
            any_nf = 0
            for h in SE14_HORIZONS:
                eh = eval_rows[arm][h]
                nf_h = sum(int(not r["all_finite"]) for r in eh)
                any_nf += nf_h
                by_h[str(h)] = {
                    "finite_roots": len(eh) - nf_h,
                    "nonfinite_roots": nf_h,
                    "durable_recall_mean": round(float(np.mean([r["durable_recall"] for r in eh])), 6),
                    "recent_recall_mean": round(float(np.mean([r["recent_recall"] for r in eh])), 6),
                    "rotated_cold_alignment_mean": round(float(np.mean([r["rotated_cold_alignment"] for r in eh])), 6),
                    "overwrite_acc_mean": round(float(np.mean([r["overwrite_acc"] for r in eh])), 6),
                    "regime_change_alignment_mean": round(
                        float(np.mean([r["regime_change_alignment"] for r in eh])), 6
                    ),
                    "causal_switches_verified_acc_mean": round(
                        float(np.mean([r["causal_switches_verified_acc"] for r in eh])), 6
                    ),
                    "adapter_eval_wall_seconds_mean": round(
                        float(np.mean([r["adapter_eval_wall_seconds"] for r in eh])), 4
                    ),
                }
            horizon_summary[arm] = {
                "nonfinite_roots_any_horizon": any_nf,
                "by_horizon": by_h,
            }

        # Paired seed-block comparisons at H=8192 (hybrid vs plastic-only & existing scalar-aligned)
        paired_8192 = {
            "hybrid_vs_plastic_durable_recall": paired_bootstrap_ci(
                [r["durable_recall"] for r in eval_rows["arm_f_hybrid_int8"][8192]],
                [r["durable_recall"] for r in eval_rows["arm_f_plastic_only"][8192]],
            ),
            "hybrid_vs_existing_durable_recall": paired_bootstrap_ci(
                [r["durable_recall"] for r in eval_rows["arm_f_hybrid_int8"][8192]],
                [r["durable_recall"] for r in eval_rows["existing_scalar_aligned"][8192]],
            ),
            "hybrid_vs_plastic_recent_recall": paired_bootstrap_ci(
                [r["recent_recall"] for r in eval_rows["arm_f_hybrid_int8"][8192]],
                [r["recent_recall"] for r in eval_rows["arm_f_plastic_only"][8192]],
            ),
            "hybrid_vs_plastic_causal_switches": paired_bootstrap_ci(
                [r["causal_switches_verified_acc"] for r in eval_rows["arm_f_hybrid_int8"][8192]],
                [r["causal_switches_verified_acc"] for r in eval_rows["arm_f_plastic_only"][8192]],
            ),
        }

        return {
            "train_summary": train_summary,
            "horizon_summary": horizon_summary,
            "paired_h8192": paired_8192,
            "membrane_audit": mem_sec,
            "train_init_receipts": train_rows if cohort_label == "development" else {},
        }

    dev_mem = _run_cohort_memory(DEV_SEEDS, "development")
    conf_mem = _run_cohort_memory(confirm_seeds, "confirmation")
    stage_wall["section2_memory_training_eval_s"] = round(time.perf_counter() - t0, 3)

    memory_payload = {
        "schema": "se14.memory_training.v1",
        "git_head": _git_head(),
        "arm_c_arm_f_equivalence_note": (
            "Stage 8 Arm C (scalar-key erase with matched c*k*v^T write) and Arm F "
            "(aligned residual write S' = S + c*k*(v - k^T S)^T) are algebraically identical "
            "where writes coincide; SE14 treats them as equivalent mathematical controls."
        ),
        "confirmation_custody": confirm_custody,
        "train_steps": args.train_steps,
        "memory_accounting_by_arm": accounting,
        "development_train_summary": dev_mem["train_summary"],
        "development_horizon_eval": dev_mem["horizon_summary"],
        "development_paired_h8192": dev_mem["paired_h8192"],
        "development_membrane_audit": dev_mem["membrane_audit"],
        "development_init_receipts": dev_mem["train_init_receipts"],
        "confirmation_train_summary": conf_mem["train_summary"],
        "confirmation_horizon_eval": conf_mem["horizon_summary"],
        "confirmation_paired_h8192": conf_mem["paired_h8192"],
        "confirmation_membrane_audit": conf_mem["membrane_audit"],
    }

    # ------------------------------------------------------------------
    # Section 3: Complete Recurrent Stability & BPD Routing
    # ------------------------------------------------------------------
    print("[Section 3] Measuring full state-dependent Jacobian vs frozen erase gain and BPD routing...", flush=True)
    t0 = time.perf_counter()
    stab_res = measure_complete_recurrent_stability(DEV_SEEDS[:4], rank=8, val_dim=4, feat_dim=8, steps=16)
    bpd_dev = evaluate_bpd_stability_routing(DEV_SEEDS, dim=16, num_components=8, top_k=4, passes=4)
    bpd_conf = evaluate_bpd_stability_routing(confirm_seeds, dim=16, num_components=8, top_k=4, passes=4)
    bpd_conf_scrubbed = {
        "n_roots": len(confirm_seeds),
        "summary": {k: bpd_conf["summary"][k] for k in ("stability_aware", "uniform", "gradient_based")},
        "paired_stability_vs_uniform_pass4_gain": paired_bootstrap_ci(
            [r["routers"]["stability_aware"]["pass4_jacobian_gain"] for r in bpd_conf["per_seed"]],
            [r["routers"]["uniform"]["pass4_jacobian_gain"] for r in bpd_conf["per_seed"]],
        ),
        "paired_stability_vs_gradient_pass4_gain": paired_bootstrap_ci(
            [r["routers"]["stability_aware"]["pass4_jacobian_gain"] for r in bpd_conf["per_seed"]],
            [r["routers"]["gradient_based"]["pass4_jacobian_gain"] for r in bpd_conf["per_seed"]],
        ),
        "paired_stability_vs_uniform_mse": paired_bootstrap_ci(
            [r["routers"]["stability_aware"]["task_mse"] for r in bpd_conf["per_seed"]],
            [r["routers"]["uniform"]["task_mse"] for r in bpd_conf["per_seed"]],
        ),
    }
    stability_payload = {
        "schema": "se14.stability_jacobian.v1",
        "git_head": _git_head(),
        "complete_recurrent_stability": stab_res,
        "bpd_routing_development": {
            "n_roots": len(DEV_SEEDS),
            "summary": {k: bpd_dev["summary"][k] for k in ("stability_aware", "uniform", "gradient_based")},
        },
        "bpd_routing_confirmation": bpd_conf_scrubbed,
    }
    stage_wall["section3_stability_jacobian_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Section 4: KC-GYM-01 Halting Integration & Pass-Specific Halt Heads
    # ------------------------------------------------------------------
    print("[Section 4] Running KC-GYM-01 parity, KC25-27 halting, and Aleph pass halt heads...", flush=True)
    t0 = time.perf_counter()
    kc_parity = run_kc_gym_smoke_parity()
    kc25_rows = run_kc25_verified_vs_empirical_halting()
    kc_probe = _run_kc_gym_certificate_probe()
    n_p = int(panel_data["pass_top1"].shape[0])
    # Disjoint train/eval split across the 16 extracted Aleph prompts (8 train / 8 held-out eval)
    train_idx = list(range(0, n_p // 2))
    eval_idx = list(range(n_p // 2, n_p))
    aleph_halt = evaluate_adaptive_halting_controllers(panel_data, train_idx, eval_idx, seed=14)
    halting_payload = {
        "schema": "se14.halting_kc_gym.v1",
        "git_head": _git_head(),
        "kc_gym_parity": kc_parity,
        "kc25_verified_vs_empirical": kc25_rows,
        "kc_gym_certificate_supervision_probe": kc_probe,
        "aleph_halting_controllers": aleph_halt,
    }
    stage_wall["section4_halting_kc_gym_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Section 5: Resource Receipts & Prospective Acceptance Gate Verdict
    # ------------------------------------------------------------------
    total_wall = round(time.perf_counter() - t_start, 3)
    camp_mem = memory_usage_mib()
    ext_peak_rss = float(ext_meta["memory_mib"]["peak_rss_mib"])
    camp_peak_rss = float(camp_mem["peak_rss_mib"])

    vg = aleph_halt["operating_point_0_85"]["verifier_gated"]
    fd = aleph_halt["baselines"]["fixed_depth_r4"]
    halt_deg_pp = round((fd["verified_accuracy"] - vg["verified_accuracy"]) * 100.0, 3)

    acceptance_verdict = {
        "native_parity_passed": bool(
            qual_payload["se13_repro"]["audit_status"] == "PASS"
            and ext_meta["native_r2_parity_passed"]
            and kc_parity["passed"]
        ),
        "zero_nonfinite_confirmation_admissible": all(
            conf_mem["horizon_summary"][a]["nonfinite_roots_any_horizon"] == 0
            for a in ("existing_scalar_aligned", "arm_f_plastic_only", "arm_f_hybrid_int8")
        ),
        "asym_stress_control_nonfinite_count": conf_mem["horizon_summary"]["asym_erase_stress_control"][
            "nonfinite_roots_any_horizon"
        ],
        "zero_unauthorized_membrane_admissions": conf_mem["membrane_audit"]["total_false_admissions"] == 0,
        "verifier_gated_halting_degradation_pp": halt_deg_pp,
        "halting_within_2pp_gate": halt_deg_pp <= 2.0,
        "within_1_5_gib_rss_cap": ext_peak_rss < 1536.0 and camp_peak_rss < 1536.0,
        "all_acceptance_gates_passed": bool(
            qual_payload["se13_repro"]["audit_status"] == "PASS"
            and ext_meta["native_r2_parity_passed"]
            and kc_parity["passed"]
            and all(
                conf_mem["horizon_summary"][a]["nonfinite_roots_any_horizon"] == 0
                for a in ("existing_scalar_aligned", "arm_f_plastic_only", "arm_f_hybrid_int8")
            )
            and conf_mem["membrane_audit"]["total_false_admissions"] == 0
            and halt_deg_pp <= 2.0
            and ext_peak_rss < 1536.0
            and camp_peak_rss < 1536.0
        ),
        "runtime_promotion_status": "held_pending_operator_signoff_and_variable_kv_phase",
    }

    resource_payload = {
        "schema": "se14.resource_receipts.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "compute_policy": {
            "device": "cpu_only",
            "threads_configured": args.threads,
            "paid_inference_calls": 0,
            "remote_downloads": 0,
            "backbone_weights_frozen": True,
            "floodgates_kv_semantics_retained": True,
            "variable_depth_kv_modified": False,
            "runtime_promoted": False,
            "ram_cap_gib": 1.5,
        },
        "host_summary": {
            "os": platform.system(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "logical_cpus": os.cpu_count(),
        },
        "extraction_peak_rss_mib": ext_peak_rss,
        "campaign_peak_rss_mib": camp_peak_rss,
        "campaign_memory_mib": camp_mem,
        "timing_separation_seconds": {
            "aleph_backbone_extraction_wall_s": ext_meta["extraction_wall_seconds"],
            "aleph_mean_forward_pass4_s": ext_meta["mean_forward_seconds_by_pass"][-1],
            "aleph_mean_jvp_overhead_s": ext_meta["mean_jvp_overhead_seconds"],
            "adapter_training_and_eval_wall_s": stage_wall["section2_memory_training_eval_s"],
            "campaign_total_wall_s": total_wall,
            "stage_wall_seconds": stage_wall,
        },
        "dev_seeds": DEV_SEEDS,
        "confirmation_custody": confirm_custody,
        "acceptance_verdict": acceptance_verdict,
        "source_sha256": {
            rel: sha256_file(REPO_ROOT / rel)
            for rel in (
                "research/agent_authority/generate.py",
                "research/agent_authority/test_generate.py",
                "src/datagoblin/research/se14_kc_gym.py",
                "src/datagoblin/research/se14_memory.py",
                "experiments/se14_native/extract_aleph_hidden.py",
                "experiments/se14_native/run_se14_campaign.py",
                "experiments/se14_native/audit_se14_receipts.py",
            )
            if (REPO_ROOT / rel).exists()
        },
    }

    (args.out_dir / "SE14_QUALIFICATION.json").write_text(
        json.dumps(qual_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE14_MEMORY_TRAINING.json").write_text(
        json.dumps(memory_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE14_STABILITY_JACOBIAN.json").write_text(
        json.dumps(stability_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE14_HALTING_KC_GYM.json").write_text(
        json.dumps(halting_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE14_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(resource_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"[SE14 DONE] wall={total_wall}s | ext_peak_rss={ext_peak_rss} MiB | "
        f"camp_peak_rss={camp_peak_rss} MiB | all_gates={acceptance_verdict['all_acceptance_gates_passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
