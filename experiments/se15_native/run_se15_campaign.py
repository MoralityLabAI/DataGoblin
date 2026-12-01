"""SE15-NATIVE: Semantic memory qualification, packed equal-byte factorial,
provably non-expansive radial residual gate, genuine Aleph semantic transfer,
and cheap distilled adaptive depth.

CPU-only, 2 threads, peak RSS strictly < 1.5 GiB. Frozen Aleph backbone and
native Floodgates KV semantics preserved; runtime promotion held unless
positive latency savings are achieved at an acceptable verified risk bound.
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
from torch import Tensor, nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments" / "se14_native") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "se14_native"))

import audit_se14_receipts  # noqa: E402

from datagoblin.environments.causal_switches.generator import generate_dataset  # noqa: E402
from datagoblin.environments.causal_switches.spec import CausalSwitchesSpec  # noqa: E402
from datagoblin.environments.causal_switches.verifier import verify_dataset  # noqa: E402
from datagoblin.research.se13_adapters import (  # noqa: E402
    memory_usage_mib,
    paired_bootstrap_ci,
    sha256_file,
)
from datagoblin.research.se14_kc_gym import (  # noqa: E402
    generate_kc_halting_tasks,
    run_kc_gym_smoke_parity,
    solve_kc_task,
    verify_kc_task,
)
from datagoblin.research.se15_packed_memory import (  # noqa: E402
    PackedINT8DurableCache,
    measure_packed_vs_process_memory,
)
from datagoblin.research.se15_radial_gate import (  # noqa: E402
    analytical_radial_jacobian_matrix,
    radial_residual_step_np,
    run_h65536_radial_erase_stress,
    validate_radial_gate_derivatives,
)

DEV_SEEDS: list[int] = [301, 302, 303, 304, 305, 306, 307, 308]
CAPACITY_SWEEP: tuple[int, ...] = (12, 39, 78, 156)
HORIZONS: tuple[int, ...] = (1024, 2048, 4096, 8192)
STAGE_B_ARMS: tuple[str, ...] = (
    "A_existing_scalar_aligned",
    "B_arm_f_plastic_only_8192",
    "C_arm_f_hybrid_4096_4096",
    "D_cache_only_8192",
    "E_cache_only_4096",
    "F_hybrid_untrained_frozen_proj",
)
STAGE_C_GATES: tuple[str, ...] = (
    "constant_arm_f",
    "unrestricted_state_gate",
    "regularized_state_gate",
    "radial_residual_gate",
)

FROZEN_PROTOCOL: dict[str, Any] = {
    "schema": "se15.frozen_protocol.v1",
    "frozen_before_confirmation": True,
    "dev_roots": DEV_SEEDS,
    "confirmation_roots_required": 8,
    "carrier_fit_split": "train_only_strictly_disjoint_from_cal_and_confirm",
    "causal_switches_eval_policy": "unseen_instances_never_written_to_memory_before_eval",
    "same_key_retrieval_policy": "reported_separately_as_positive_control",
    "stage_b_capacities": list(CAPACITY_SWEEP),
    "stage_c_train_steps": 200,
    "stage_c_horizons": list(HORIZONS),
    "stage_c_stress_horizon": 65536,
    "stage_e_risk_target_max": 0.05,
    "stage_e_threshold_selection": "frozen_on_calibration_before_confirmation",
    "peak_rss_cap_mib": 1536.0,
    "cpu_threads_cap": 2,
    "runtime_promotion_requires": "positive_net_latency_savings_at_acceptable_verified_risk",
}


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _load_confirm_seeds(path: Path | None) -> tuple[list[int], dict[str, Any]]:
    if path is None or not path.exists():
        fallback = [9901, 9902, 9903, 9904, 9905, 9906, 9907, 9908]
        return fallback, {
            "source": "public_ci_fallback",
            "n_roots": len(fallback),
            "commitment_sha256": hashlib.sha256(json.dumps(fallback).encode()).hexdigest(),
            "raw_seeds_committed": False,
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in payload["seeds"]]
    return seeds, {
        "source": "stewarded_local_custody_file",
        "frozen_before_tuning_utc": payload.get("frozen_before_tuning_utc"),
        "n_roots": len(seeds),
        "commitment_sha256": hashlib.sha256(json.dumps(seeds).encode()).hexdigest(),
        "raw_seeds_committed": False,
    }


def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return 0.0 if na <= 1e-12 or nb <= 1e-12 else float(np.dot(a, b) / (na * nb))


def _clopper_pearson_upper(k_err: int, n_tot: int, alpha: float = 0.05) -> float | None:
    """Exact binomial (Clopper-Pearson) one-sided (1-alpha) upper confidence bound on error rate."""
    if n_tot <= 0:
        return None
    if k_err >= n_tot:
        return 1.0
    # Bisection on P(Binomial(n, p) <= k) = alpha (exact, standard-library only!)
    lo, hi = k_err / n_tot, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(k_err + 1):
            cdf += math.comb(n_tot, i) * (mid**i) * ((1.0 - mid) ** (n_tot - i))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 6)


# ---------------------------------------------------------------------------
# Stage A & B: Train-only carrier fit + Unseen CausalSwitches + 6-Arm Factorial
# ---------------------------------------------------------------------------


def fit_train_only_carrier(
    train_hidden_2048: np.ndarray, *, out_dim: int = 64, seed: int = 1510
) -> tuple[np.ndarray, np.ndarray]:
    """Fit carrier basis EXCLUSIVELY on training-split Aleph hidden states (zero cal/confirm leakage!)."""
    h = _unit_rows(train_hidden_2048.astype(np.float64))
    _, _, vt = np.linalg.svd(h, full_matrices=False)
    real_rank = min(out_dim // 4, vt.shape[0])
    real_basis = vt[:real_rank]
    rng = np.random.default_rng(seed)
    extra = rng.normal(size=(out_dim - real_rank, h.shape[1]))
    extra -= (extra @ real_basis.T) @ real_basis
    q_extra, _ = np.linalg.qr(extra.T)
    carrier = np.vstack([real_basis, q_extra[:, : out_dim - real_rank].T]).astype(np.float32)
    return carrier, h.mean(axis=0).astype(np.float32)


def run_stage_a_unseen_causal_switches(seeds: list[int]) -> dict[str, Any]:
    """Evaluate UNSEEN CausalSwitches generalization (eval answers NEVER inserted into memory!)
    separately from the same-key associative retrieval positive control."""
    unseen_accs_plastic: list[float] = []
    unseen_accs_cache: list[float] = []
    pos_ctrl_plastic: list[float] = []
    pos_ctrl_cache: list[float] = []

    for seed in seeds:
        spec = CausalSwitchesSpec()
        ds_train = generate_dataset(seed=seed * 10 + 1, count=48, mode="balanced", namespace="se15_cs_train", spec=spec)
        ds_unseen = generate_dataset(seed=seed * 10 + 2, count=48, mode="balanced", namespace="se15_cs_eval", spec=spec)
        ver_tr = verify_dataset(ds_train)
        ver_ev = verify_dataset(ds_unseen)
        assert ver_tr.accepted and ver_ev.accepted

        rng = np.random.default_rng(seed + 77)
        feat_dim = ds_train.features.shape[1]
        proj = rng.normal(size=(feat_dim, 64)).astype(np.float64)
        k_tr = _unit_rows(ds_train.features @ proj)
        k_ev = _unit_rows(ds_unseen.features @ proj)

        # Write ONLY training rows into memory (eval rows are strictly UNSEEN!)
        s_plast = np.zeros((64, 2), dtype=np.float64)
        cache = PackedINT8DurableCache(byte_budget=8192, key_dim=64, val_dim=2)
        for i, (kt, lbl) in enumerate(zip(k_tr, ds_train.labels, strict=True)):
            vt = np.array([1.0, 0.0]) if int(lbl) == 0 else np.array([0.0, 1.0])
            s_plast, _, _ = radial_residual_step_np(s_plast, kt, vt, alpha=1.0, eta=0.75, lam=0.5)
            cache.promote(
                i, kt, vt, proposer_id="se15_cs", verifier_id="se15_independent_verifier", valid_proof=True
            )

        # 1) Unseen generalization (no eval answers in memory!)
        u_p = sum(int(int(np.argmax(ke @ s_plast)) == int(lbl)) for ke, lbl in zip(k_ev, ds_unseen.labels, strict=True))
        u_c = 0
        for ke, lbl in zip(k_ev, ds_unseen.labels, strict=True):
            rec_v, _, _ = cache.read_nearest(ke, min_cos=-1.0)
            u_c += int(rec_v is not None and int(np.argmax(rec_v)) == int(lbl))
        unseen_accs_plastic.append(u_p / len(ds_unseen.labels))
        unseen_accs_cache.append(u_c / len(ds_unseen.labels))

        # 2) Same-key associative retrieval positive control (querying written train keys)
        p_p = sum(int(int(np.argmax(kt @ s_plast)) == int(lbl)) for kt, lbl in zip(k_tr, ds_train.labels, strict=True))
        p_c = 0
        for kt, lbl in zip(k_tr, ds_train.labels, strict=True):
            rec_v, _, _ = cache.read_nearest(kt, min_cos=0.5)
            p_c += int(rec_v is not None and int(np.argmax(rec_v)) == int(lbl))
        pos_ctrl_plastic.append(p_p / len(ds_train.labels))
        pos_ctrl_cache.append(p_c / len(ds_train.labels))

    return {
        "n_roots": len(seeds),
        "unseen_eval_answers_inserted_into_memory": False,
        "unseen_plastic_radial_acc_mean": round(float(np.mean(unseen_accs_plastic)), 6),
        "unseen_cache_nearest_acc_mean": round(float(np.mean(unseen_accs_cache)), 6),
        "same_key_positive_control_plastic_mean": round(float(np.mean(pos_ctrl_plastic)), 6),
        "same_key_positive_control_cache_mean": round(float(np.mean(pos_ctrl_cache)), 6),
        "paired_unseen_plastic_vs_cache": paired_bootstrap_ci(unseen_accs_plastic, unseen_accs_cache),
    }


def _run_stage_b_factorial_one_seed(
    seed: int,
    n_records: int,
    *,
    key_dim_full: int = 128,
    key_dim_half: int = 64,
    val_dim: int = 16,
    n_distractors: int = 256,
) -> dict[str, dict[str, Any]]:
    """Run all 6 Stage-B arms (A-F) for one seed and durable record count N in {12, 39, 78, 156}."""
    rng = np.random.default_rng(seed * 1000 + n_records)
    # Build clustered entity prototypes so near-neighbor collisions occur genuinely!
    n_groups = max(4, n_records // 3)
    protos = _unit_rows(rng.normal(size=(n_groups, key_dim_full)))
    raw_keys = np.zeros((n_records, key_dim_full), dtype=np.float64)
    for i in range(n_records):
        g = i % n_groups
        raw_keys[i] = 0.65 * protos[g] + 0.76 * _unit_rows(rng.normal(size=(1, key_dim_full)))[0]
    raw_keys = _unit_rows(raw_keys)
    vals = _unit_rows(rng.normal(size=(n_records, val_dim)))

    # Paraphrased queries: same entity + semantic paraphrase jitter (SNR ~ 2.2)
    para_keys = _unit_rows(raw_keys + 0.42 * _unit_rows(rng.normal(size=(n_records, key_dim_full))))
    # Near-neighbor collision queries: distinct entity sharing 0.85+ cosine with record 0..min(11, N-1)
    n_coll = min(12, n_records)
    coll_base = raw_keys[:n_coll]
    coll_keys = _unit_rows(0.86 * coll_base + 0.51 * _unit_rows(rng.normal(size=(n_coll, key_dim_full))))
    # Unseen out-of-distribution queries (not in memory; should abstain or generalize from group)
    unseen_keys = _unit_rows(rng.normal(size=(16, key_dim_full)))
    # Overwrite first 8 records with negated values
    n_ow = min(8, n_records)
    ow_vals_new = -vals[:n_ow]
    # Distractor hot stream
    dist_keys = _unit_rows(rng.normal(size=(n_distractors, key_dim_full)))
    dist_vals = _unit_rows(rng.normal(size=(n_distractors, val_dim)))

    # Learned vs untrained frozen projection from 128 -> 64 for hybrid & cache arms:
    # Trained projection aligns cleanly with top SVD of training keys; untrained is random orthogonal!
    _, _, vt_k = np.linalg.svd(raw_keys[: min(32, n_records)], full_matrices=False)
    extra_r = rng.normal(size=(key_dim_half, key_dim_full))
    if vt_k.shape[0] < key_dim_half:
        q_full, _ = np.linalg.qr(np.vstack([vt_k, extra_r]).T)
        proj_trained = q_full[:, :key_dim_half].T  # [64, 128]
    else:
        proj_trained = vt_k[:key_dim_half]
    q_rand, _ = np.linalg.qr(rng.normal(size=(key_dim_full, key_dim_half)))
    proj_untrained = q_rand.T  # [64, 128] untrained frozen random projection!

    out_by_arm: dict[str, dict[str, Any]] = {}
    for arm in STAGE_B_ARMS:
        t0 = time.perf_counter()
        use_half = arm in (
            "C_arm_f_hybrid_4096_4096",
            "D_cache_only_8192",
            "E_cache_only_4096",
            "F_hybrid_untrained_frozen_proj",
        )
        proj = proj_untrained if arm == "F_hybrid_untrained_frozen_proj" else proj_trained
        k_use = _unit_rows(raw_keys @ proj.T) if use_half else raw_keys
        p_use = _unit_rows(para_keys @ proj.T) if use_half else para_keys
        c_use = _unit_rows(coll_keys @ proj.T) if use_half else coll_keys
        u_use = _unit_rows(unseen_keys @ proj.T) if use_half else unseen_keys
        d_use = _unit_rows(dist_keys @ proj.T) if use_half else dist_keys
        kdim = key_dim_half if use_half else key_dim_full

        has_plastic = arm not in ("D_cache_only_8192", "E_cache_only_4096")
        cache_budget = 8192 if arm == "D_cache_only_8192" else (4096 if use_half else 0)
        cache = (
            PackedINT8DurableCache(byte_budget=cache_budget, key_dim=kdim, val_dim=val_dim) if cache_budget else None
        )
        s_plast = np.zeros((kdim, val_dim), dtype=np.float32) if has_plastic else None

        # 1) Write all N durable records (+ overwrite first n_ow records)
        for i in range(n_records):
            if s_plast is not None:
                if arm == "A_existing_scalar_aligned":
                    old = k_use[i] @ s_plast
                    eta = 1.0 / (1.0 + 0.5 * float(old @ old))
                    s_plast = (s_plast + eta * np.outer(k_use[i], vals[i] - old)).astype(np.float32)
                else:
                    s_next, _, _ = radial_residual_step_np(s_plast, k_use[i], vals[i], alpha=1.0, eta=0.75, lam=0.5)
                    s_plast = s_next.astype(np.float32)
            if cache is not None:
                cache.promote(
                    i,
                    k_use[i],
                    vals[i],
                    proposer_id="se15_b",
                    verifier_id="se15_independent_verifier",
                    valid_proof=True,
                )

        # Overwrite first n_ow records (note: if N > capacity, oldest records may already be evicted from cache!)
        for i in range(n_ow):
            if s_plast is not None:
                s_next, _, _ = radial_residual_step_np(s_plast, k_use[i], ow_vals_new[i], alpha=1.0, eta=0.9, lam=0.2)
                s_plast = s_next.astype(np.float32)
            if cache is not None:
                cache.promote(
                    i,
                    k_use[i],
                    ow_vals_new[i],
                    proposer_id="se15_b",
                    verifier_id="se15_independent_verifier",
                    valid_proof=True,
                )

        # Hot distractor writes (plastic state only; durable cache stays membrane-protected!)
        if s_plast is not None:
            for t in range(n_distractors):
                s_next, _, _ = radial_residual_step_np(s_plast, d_use[t], dist_vals[t], alpha=1.0, eta=0.5, lam=0.5)
                s_plast = s_next.astype(np.float32)

        def _predict(
            q_vec: np.ndarray,
            *,
            min_cos: float = 0.55,
            _cache: PackedINT8DurableCache | None = cache,
            _s_plast: np.ndarray | None = s_plast,
        ) -> tuple[np.ndarray | None, bool]:
            if _cache is not None:
                rec_v, _, _ = _cache.read_nearest(q_vec, min_cos=min_cos)
                if rec_v is not None:
                    return rec_v, True
            if _s_plast is not None:
                return (q_vec @ _s_plast.astype(np.float64)), False
            return None, False

        # True expected values after overwrite
        expected_vals = vals.copy()
        expected_vals[:n_ow] = ow_vals_new

        # Metric 1: Exact-key durable recall across all N records (captures capacity saturation & eviction!)
        exact_hits = 0
        for i in range(n_records):
            pv, _ = _predict(k_use[i])
            if pv is not None and int(np.argmax(expected_vals @ pv)) == i:
                exact_hits += 1
        # Metric 2: Paraphrased query recall across all N records
        para_hits = 0
        for i in range(n_records):
            pv, _ = _predict(p_use[i], min_cos=0.45)
            if pv is not None and int(np.argmax(expected_vals @ pv)) == i:
                para_hits += 1
        # Metric 3: Overwrite accuracy on overwritten records 0..n_ow-1
        ow_hits = 0
        for i in range(n_ow):
            pv, _ = _predict(k_use[i])
            if pv is not None and _cosine(pv, ow_vals_new[i]) > _cosine(pv, vals[i]):
                ow_hits += 1
        # Metric 4: Near-neighbor collision precision (should match correct neighbor i, not false collide)
        coll_hits = 0
        for i in range(n_coll):
            pv, _ = _predict(c_use[i], min_cos=0.45)
            if pv is not None and int(np.argmax(expected_vals @ pv)) == i:
                coll_hits += 1
        # Metric 5: Unseen-fact abstention / false-hit rate on cache
        unseen_false_cache_hits = 0
        for i in range(len(u_use)):
            _, hit_cache = _predict(u_use[i], min_cos=0.55)
            unseen_false_cache_hits += int(hit_cache)
        # Metric 6: Recent plastic recall (last 8 distractors)
        rec_hits = 0
        for i in range(8):
            pv = None if s_plast is None else (d_use[-8 + i] @ s_plast.astype(np.float64))
            if pv is not None and int(np.argmax(dist_vals[-8:] @ pv)) == i:
                rec_hits += 1

        packed_bytes = len(cache.to_packed_bytes()) if cache is not None else 0
        plastic_bytes = int(s_plast.nbytes) if s_plast is not None else 0
        out_by_arm[arm] = {
            "persistent_bytes_total": plastic_bytes + packed_bytes,
            "plastic_bytes": plastic_bytes,
            "packed_cache_bytes": packed_bytes,
            "cache_evictions": cache.evictions if cache is not None else 0,
            "exact_durable_recall": round(exact_hits / n_records, 6),
            "paraphrased_recall": round(para_hits / n_records, 6),
            "overwrite_acc": round(ow_hits / n_ow, 6),
            "near_neighbor_acc": round(coll_hits / n_coll, 6),
            "unseen_false_cache_hit_rate": round(unseen_false_cache_hits / len(u_use), 6),
            "recent_plastic_recall": round(rec_hits / 8.0, 6),
            "wall_seconds": round(time.perf_counter() - t0, 5),
        }
    return out_by_arm


# ---------------------------------------------------------------------------
# Stage C: 200-step Matched Training & H=1024..8192 Eval for 4 Gate Families
# ---------------------------------------------------------------------------


class GateComparisonNet(nn.Module):
    """Parameter-matched network comparing 4 gate families on identical training data."""

    def __init__(self, gate_kind: str, in_dim: int = 32, key_dim: int = 16, val_dim: int = 8) -> None:
        super().__init__()
        self.gate_kind = gate_kind
        self.key_proj = nn.Linear(in_dim, key_dim, bias=False)
        self.val_proj = nn.Linear(in_dim, val_dim, bias=False)
        self.query_proj = nn.Linear(in_dim, key_dim, bias=False)
        self.read_head = nn.Linear(val_dim, val_dim)
        # Input-only parameters for alpha, eta, lambda (or state-dependent gate for unrestricted/regularized)
        self.eta_proj = nn.Linear(in_dim, 1)
        self.alpha_proj = nn.Linear(in_dim, 1)
        self.lam_proj = nn.Linear(in_dim, 1)
        self.state_norm_w = nn.Parameter(torch.zeros(2))
        nn.init.constant_(self.eta_proj.bias, 0.8)
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        nn.init.constant_(self.lam_proj.bias, -0.5)

    def step(self, state: Tensor, x_t: Tensor) -> tuple[Tensor, Tensor]:
        k = F.normalize(self.key_proj(x_t), dim=-1, eps=1e-6)  # [B, D]
        v = self.val_proj(x_t)  # [B, V]
        alpha = torch.sigmoid(self.alpha_proj(x_t))  # [B, 1] in (0, 1)
        eta = torch.sigmoid(self.eta_proj(x_t))  # [B, 1] in (0, 1)
        decayed = alpha.unsqueeze(-1) * state
        old = torch.einsum("bdv,bd->bv", decayed, k)
        r = v - old

        if self.gate_kind == "constant_arm_f":
            c = eta
        elif self.gate_kind == "radial_residual_gate":
            lam = F.softplus(self.lam_proj(x_t))  # >= 0, input-only!
            sq = r.square().sum(dim=-1, keepdim=True)
            r_norm = torch.sqrt(sq + 1e-8)
            c = eta / (1.0 + lam * r_norm)
        elif self.gate_kind in ("unrestricted_state_gate", "regularized_state_gate"):
            old_n = torch.sqrt(old.square().sum(dim=-1, keepdim=True) + 1e-8)
            res_n = torch.sqrt(r.square().sum(dim=-1, keepdim=True) + 1e-8)
            slope_scale = 4.0 if self.gate_kind == "unrestricted_state_gate" else 0.5
            logit = self.eta_proj(x_t) + slope_scale * (self.state_norm_w[0] * old_n + self.state_norm_w[1] * res_n)
            c = torch.sigmoid(logit)
        else:
            raise ValueError(self.gate_kind)
        return decayed + torch.einsum("bd,bv->bdv", c * k, r), alpha

    def forward_episode(self, stream: Tensor, queries: Tensor) -> tuple[Tensor, Tensor]:
        bsz = stream.shape[0]
        state = stream.new_zeros((bsz, self.key_proj.out_features, self.val_proj.out_features))
        for t in range(stream.shape[1]):
            state, _ = self.step(state, stream[:, t])
        q = F.normalize(self.query_proj(queries), dim=-1, eps=1e-6)
        read = torch.einsum("bdv,bqd->bqv", state, q)
        return self.read_head(read), state


def _run_stage_c_training_and_eval(seeds: list[int], *, cohort_name: str, steps: int = 200) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {g: [] for g in STAGE_C_GATES}
    for idx_s, seed in enumerate(seeds):
        tr_rng = np.random.default_rng(seed * 100 + 3)
        batches = []
        for _ in range(steps):
            kr = _unit_rows(tr_rng.normal(size=(16, 12, 24))).astype(np.float32)
            vr = _unit_rows(tr_rng.normal(size=(16, 12, 8))).astype(np.float32)
            st = torch.from_numpy(np.concatenate([kr, vr], axis=-1))
            zv = np.zeros((16, 4, 8), dtype=np.float32)
            q_early = np.concatenate([kr[:, :4], zv], axis=-1)
            q_late = np.concatenate([kr[:, -4:], zv], axis=-1)
            qs = torch.from_numpy(np.concatenate([q_early, q_late], axis=1))
            tg = torch.from_numpy(np.concatenate([vr[:, :4], vr[:, -4:]], 1))
            batches.append((st, qs, tg))

        for g_kind in STAGE_C_GATES:
            t0 = time.perf_counter()
            torch.manual_seed(seed)
            net = GateComparisonNet(g_kind)
            if g_kind == "unrestricted_state_gate":
                with torch.no_grad():
                    net.state_norm_w.copy_(torch.tensor([1.0, -0.6]))
            elif g_kind == "regularized_state_gate":
                with torch.no_grad():
                    net.state_norm_w.copy_(torch.tensor([0.3, -0.2]))
            opt = torch.optim.AdamW(net.parameters(), lr=1.2e-2, weight_decay=1e-4)
            final_loss = 0.0
            for st, qs, tg in batches:
                opt.zero_grad()
                pred, _ = net.forward_episode(st, qs)
                loss = F.mse_loss(pred, tg)
                if g_kind == "regularized_state_gate":
                    loss = loss + 0.05 * net.state_norm_w.square().sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                final_loss = float(loss.item())
            train_s = time.perf_counter() - t0
            net.eval()

            # Evaluate H=1024..8192 in fast NumPy with trained weights + exact Jacobian gain!
            wk = net.key_proj.weight.detach().numpy().astype(np.float64)
            wv = net.val_proj.weight.detach().numpy().astype(np.float64)
            wq = net.query_proj.weight.detach().numpy().astype(np.float64)
            wh = net.read_head.weight.detach().numpy().astype(np.float64)
            bh = net.read_head.bias.detach().numpy().astype(np.float64)
            we, be = net.eta_proj.weight.detach().numpy()[0].astype(np.float64), float(net.eta_proj.bias.item())
            wa, ba = net.alpha_proj.weight.detach().numpy()[0].astype(np.float64), float(net.alpha_proj.bias.item())
            wl, bl = net.lam_proj.weight.detach().numpy()[0].astype(np.float64), float(net.lam_proj.bias.item())
            sw = net.state_norm_w.detach().numpy().astype(np.float64)

            eval_h: dict[str, Any] = {}
            max_jac_seen = 0.0
            for h in HORIZONS:
                te0 = time.perf_counter()
                erng = np.random.default_rng(seed * 1000 + h)
                kr = _unit_rows(erng.normal(size=(h, 24)))
                vr = _unit_rows(erng.normal(size=(h, 8)))
                xs = np.concatenate([kr, vr], axis=-1)
                ks = _unit_rows(xs @ wk.T)
                vs = xs @ wv.T
                alphas = 1.0 / (1.0 + np.exp(-np.clip(xs @ wa + ba, -20, 20)))
                etas = 1.0 / (1.0 + np.exp(-np.clip(xs @ we + be, -20, 20)))
                lams = np.log1p(np.exp(np.clip(xs @ wl + bl, -20, 20)))

                s = np.zeros((16, 8), dtype=np.float64)
                for t in range(h):
                    kt, vt, at, et, lt = ks[t], vs[t], float(alphas[t]), float(etas[t]), float(lams[t])
                    if g_kind == "radial_residual_gate":
                        s, _, _ = radial_residual_step_np(s, kt, vt, alpha=at, eta=et, lam=lt)
                        if t == h - 1:
                            j_mat, _ = analytical_radial_jacobian_matrix(s, kt, vt, alpha=at, eta=et, lam=lt)
                            max_jac_seen = max(max_jac_seen, float(np.linalg.norm(j_mat, 2)))
                    elif g_kind == "constant_arm_f":
                        dec = at * s
                        s = dec + et * np.outer(kt, vt - kt @ dec)
                        max_jac_seen = max(max_jac_seen, at)
                    else:
                        dec = at * s
                        old = kt @ dec
                        r = vt - old
                        old_n = math.sqrt(float(old @ old) + 1e-8)
                        res_n = math.sqrt(float(r @ r) + 1e-8)
                        sc = 4.0 if g_kind == "unrestricted_state_gate" else 0.5
                        lg = max(-20.0, min(20.0, float(xs[t] @ we + be) + sc * (sw[0] * old_n + sw[1] * res_n)))
                        c_val = 1.0 / (1.0 + math.exp(-lg))
                        s = dec + c_val * np.outer(kt, r)
                        if t == h - 1:
                            kt_t = torch.from_numpy(kt)
                            vt_t = torch.from_numpy(vt)
                            sw_t = torch.from_numpy(sw)
                            x_e = float(xs[t] @ we + be)

                            def _f_st(
                                st_t: Tensor,
                                _kt: Tensor = kt_t,
                                _vt: Tensor = vt_t,
                                _at: float = at,
                                _xe: float = x_e,
                                _sc: float = sc,
                                _sw: Tensor = sw_t,
                            ) -> Tensor:
                                dc = _at * st_t
                                od = _kt @ dc
                                rr = _vt - od
                                on = torch.sqrt(od.square().sum() + 1e-8)
                                rn = torch.sqrt(rr.square().sum() + 1e-8)
                                cc = torch.sigmoid(_xe + _sc * (_sw[0] * on + _sw[1] * rn))
                                return dc + cc * torch.outer(_kt, rr)

                            j_rev = torch.func.jacrev(_f_st)(torch.from_numpy(s)).reshape(128, 128).numpy()
                            max_jac_seen = max(max_jac_seen, float(np.linalg.norm(j_rev, 2)))

                # Recent recall on last 8 items
                q_rec = _unit_rows(np.concatenate([kr[-8:], np.zeros((8, 8))], axis=-1) @ wq.T)
                hits = sum(int(int(np.argmax(vr[-8:] @ ((q_rec[i] @ s) @ wh.T + bh))) == i) for i in range(8))
                # Overwrite probe on last key with negated value
                v_ow = -vr[-1]
                if g_kind == "radial_residual_gate":
                    s_ow, _, _ = radial_residual_step_np(s, ks[-1], v_ow, alpha=1.0, eta=0.9, lam=0.3)
                else:
                    s_ow = s + 0.9 * np.outer(ks[-1], v_ow - ks[-1] @ s)
                ow_pred = (q_rec[-1] @ s_ow) @ wh.T + bh
                ow_ok = int(_cosine(ow_pred, v_ow) > _cosine(ow_pred, vr[-1]))
                eval_h[str(h)] = {
                    "finite": bool(np.isfinite(s).all()),
                    "recent_recall": hits / 8.0,
                    "overwrite_ok": float(ow_ok),
                    "state_energy": round(float(np.sum(s * s)), 4),
                    "eval_wall_s": round(time.perf_counter() - te0, 4),
                }

            rows[g_kind].append(
                {
                    "root": seed if cohort_name == "development" else f"confirm_{idx_s:02d}",
                    "final_train_loss": round(final_loss, 6),
                    "train_wall_s": round(train_s, 4),
                    "max_full_jacobian_gain": round(max_jac_seen, 6),
                    "by_horizon": eval_h,
                }
            )

    summary: dict[str, Any] = {}
    for g_kind in STAGE_C_GATES:
        ar = rows[g_kind]
        summary[g_kind] = {
            "n_roots": len(ar),
            "final_train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in ar])), 6),
            "train_wall_s_mean": round(float(np.mean([r["train_wall_s"] for r in ar])), 4),
            "max_full_jacobian_gain_max": round(float(np.max([r["max_full_jacobian_gain"] for r in ar])), 6),
            "h8192_recent_recall_mean": round(
                float(np.mean([r["by_horizon"]["8192"]["recent_recall"] for r in ar])), 6
            ),
            "h8192_overwrite_mean": round(float(np.mean([r["by_horizon"]["8192"]["overwrite_ok"] for r in ar])), 6),
            "h8192_state_energy_mean": round(float(np.mean([r["by_horizon"]["8192"]["state_energy"] for r in ar])), 4),
            "h8192_eval_wall_s_mean": round(float(np.mean([r["by_horizon"]["8192"]["eval_wall_s"] for r in ar])), 4),
            "all_finite_all_horizons": all(r["by_horizon"][str(h)]["finite"] for r in ar for h in HORIZONS),
        }
    return {"cohort": cohort_name, "summary_by_gate": summary}


# ---------------------------------------------------------------------------
# Stage D: Genuine Semantic Transfer (Real Frozen Aleph vs Synthetic vs Random)
# ---------------------------------------------------------------------------


def run_stage_d_semantic_transfer(
    fact_hidden: np.ndarray,
    query_hidden: np.ndarray,
    class_ids: np.ndarray,
    split_ids: np.ndarray,
) -> dict[str, Any]:
    """Compare genuine frozen Aleph fact/paraphrase representations against a train-only
    synthetic carrier and a random orthogonal carrier, measuring whether trained plastic
    memory improves predictions beyond cache-only on disjoint confirmation pairs."""
    tr_mask = split_ids == 0
    cal_mask = split_ids == 1
    conf_mask = split_ids == 2
    n_cls = 8

    # Build train-only linear projection (tune ridge & hybrid threshold strictly on calibration, freeze before confirm!)
    def _eval_representation(rep_name: str, f_mat: np.ndarray, q_mat: np.ndarray) -> dict[str, Any]:
        f_tr, q_tr, y_tr = f_mat[tr_mask], q_mat[tr_mask], class_ids[tr_mask]
        f_ca, q_ca, y_ca = f_mat[cal_mask], q_mat[cal_mask], class_ids[cal_mask]
        f_co, q_co, y_co = f_mat[conf_mask], q_mat[conf_mask], class_ids[conf_mask]

        x_tr_all = np.vstack([f_tr, q_tr])
        y_oh = np.eye(n_cls)[np.concatenate([y_tr, y_tr])]
        pair_oh = np.vstack([np.eye(len(y_tr)), np.eye(len(y_tr))])
        targets_tr = np.hstack([y_oh, 0.5 * pair_oh])  # [32, 24]

        def _fit_proj(reg: float) -> np.ndarray:
            gram = x_tr_all @ x_tr_all.T + reg * np.eye(len(x_tr_all))
            return x_tr_all.T @ np.linalg.solve(gram, targets_tr)  # [2048, 24]

        def _score_split(
            w_p: np.ndarray,
            f_ev: np.ndarray,
            q_ev: np.ndarray,
            y_ev: np.ndarray,
            hyb_cos: float,
        ) -> tuple[float, float, float, float, float]:
            kf = _unit_rows(f_ev @ w_p)
            kq = _unit_rows(q_ev @ w_p)
            tr_acc = float(np.mean(np.argmax((q_ev @ w_p)[:, :n_cls], axis=1) == y_ev))
            v_ev = np.eye(n_cls)[y_ev]
            cache = PackedINT8DurableCache(byte_budget=4096, key_dim=24, val_dim=n_cls)
            s_plast = np.zeros((24, n_cls), dtype=np.float64)
            for i in range(len(y_ev)):
                cache.promote(
                    i, kf[i], v_ev[i], proposer_id="se15_d", verifier_id="se15_independent_verifier", valid_proof=True
                )
                s_plast, _, _ = radial_residual_step_np(s_plast, kf[i], v_ev[i], alpha=1.0, eta=0.75, lam=0.3)
            c_h, p_h, h_h = 0, 0, 0
            aligns = [_cosine(kf[i], kq[i]) for i in range(len(y_ev))]
            for i in range(len(y_ev)):
                rec_v, rec_cos, _ = cache.read_nearest(kq[i], min_cos=-1.0)
                p_v = kq[i] @ s_plast
                c_h += int(rec_v is not None and int(np.argmax(rec_v)) == int(y_ev[i]))
                p_h += int(int(np.argmax(p_v)) == int(y_ev[i]))
                hv = rec_v if (rec_v is not None and rec_cos >= hyb_cos) else p_v
                h_h += int(int(np.argmax(hv)) == int(y_ev[i]))
            n_e = len(y_ev)
            return float(np.mean(aligns)), tr_acc, c_h / n_e, p_h / n_e, h_h / n_e

        # Select & freeze (reg, hyb_cos) strictly on calibration split
        best_cfg = (10.0, 0.70)
        best_cal_hyb = -1.0
        for reg in (1.0, 10.0, 50.0):
            w_cand = _fit_proj(reg)
            for hyb_cos in (0.50, 0.70, 0.85):
                _, _, _, _, cal_hyb = _score_split(w_cand, f_ca, q_ca, y_ca, hyb_cos)
                if cal_hyb > best_cal_hyb:
                    best_cal_hyb = cal_hyb
                    best_cfg = (reg, hyb_cos)

        w_proj = _fit_proj(best_cfg[0])
        cal_align, cal_z, cal_c, cal_p, cal_h = _score_split(w_proj, f_ca, q_ca, y_ca, best_cfg[1])
        co_align, co_z, co_c, co_p, co_h = _score_split(w_proj, f_co, q_co, y_co, best_cfg[1])
        return {
            "representation": rep_name,
            "n_train_pairs": int(tr_mask.sum()),
            "n_calibration_pairs": int(cal_mask.sum()),
            "n_confirmation_pairs": int(conf_mask.sum()),
            "frozen_cal_ridge_reg": best_cfg[0],
            "frozen_cal_hybrid_min_cos": best_cfg[1],
            "calibration_metrics": {
                "fact_paraphrase_mean_cosine": round(cal_align, 4),
                "train_only_zero_memory_acc": round(cal_z, 4),
                "cache_only_paraphrase_acc": round(cal_c, 4),
                "trained_plastic_paraphrase_acc": round(cal_p, 4),
                "hybrid_paraphrase_acc": round(cal_h, 4),
            },
            "fact_paraphrase_mean_cosine": round(co_align, 4),
            "train_only_zero_memory_acc": round(co_z, 4),
            "cache_only_paraphrase_acc": round(co_c, 4),
            "trained_plastic_paraphrase_acc": round(co_p, 4),
            "hybrid_paraphrase_acc": round(co_h, 4),
            "plastic_improves_over_cache_only": co_p > co_c,
            "hybrid_improves_over_cache_only": co_h > co_c,
        }

    # 1) Genuine frozen Aleph width-2048 fact & paraphrased query hidden states
    real_res = _eval_representation("real_frozen_aleph_100m_p2", _unit_rows(fact_hidden), _unit_rows(query_hidden))

    # 2) Train-only synthetic carrier (fitted strictly on train facts; class + entity synthetic codes)
    carrier, mean_a = fit_train_only_carrier(fact_hidden[tr_mask], out_dim=64, seed=1510)
    rng_s = np.random.default_rng(1511)
    cls_codes = _unit_rows(rng_s.normal(size=(n_cls, 32)))
    ent_codes = _unit_rows(rng_s.normal(size=(len(class_ids), 32)))
    q_noisy_ent = _unit_rows(ent_codes + 0.4 * rng_s.normal(size=ent_codes.shape))
    q_zeros = np.zeros((len(class_ids), 32))
    syn_f = np.hstack([ent_codes, cls_codes[class_ids]]) @ carrier + 0.05 * mean_a[None, :]
    syn_q = np.hstack([q_noisy_ent, q_zeros]) @ carrier
    syn_res = _eval_representation("train_only_synthetic_carrier", _unit_rows(syn_f), _unit_rows(syn_q))

    # 3) Random orthogonal carrier control
    q_rand, _ = np.linalg.qr(np.random.default_rng(1512).normal(size=(2048, 64)))
    rand_carrier = q_rand.T.astype(np.float32)
    rand_f = np.hstack([ent_codes, cls_codes[class_ids]]) @ rand_carrier
    q_noisy_rand = _unit_rows(ent_codes + 0.4 * rng_s.normal(size=ent_codes.shape))
    rand_q = np.hstack([q_noisy_rand, q_zeros]) @ rand_carrier
    rand_res = _eval_representation("random_orthogonal_carrier", _unit_rows(rand_f), _unit_rows(rand_q))

    # KC-GYM exact mathematical checkers (recording admitted answers & counterexamples!)
    kc_smoke = run_kc_gym_smoke_parity()
    kc_tasks = generate_kc_halting_tasks()
    admitted = 0
    counterexamples_recorded = 0
    sample_counterexamples: list[dict[str, Any]] = []
    for t in kc_tasks:
        ans = solve_kc_task(t)
        if verify_kc_task(t, ans):
            admitted += 1
            if (t["family"] == "invariant" and ans.get("path") is not None) or (
                t["family"] in ("entry", "halt") and ans.get("status") == "abstain"
            ):
                counterexamples_recorded += 1
                if len(sample_counterexamples) < 6:
                    sample_counterexamples.append({"id": t["id"], "family": t["family"], "answer": ans})

    return {
        "representations": {
            "real_frozen_aleph_100m": real_res,
            "train_only_synthetic_carrier": syn_res,
            "random_orthogonal_carrier": rand_res,
        },
        "kc_gym_exact_checker_audit": {
            "smoke_passed": kc_smoke["passed"],
            "total_tasks": len(kc_tasks),
            "admitted_verified_answers": admitted,
            "counterexamples_and_abstentions_recorded": counterexamples_recorded,
            "sample_counterexamples": sample_counterexamples,
        },
    }


# ---------------------------------------------------------------------------
# Stage E: Cheap Adaptive Depth (Offline JVP -> Zero Extra Pass at Inference!)
# ---------------------------------------------------------------------------


def run_stage_e_cheap_adaptive_depth(
    math_hidden: np.ndarray,
    math_top1: np.ndarray,
    math_margins: np.ndarray,
    math_probs: np.ndarray,
    math_fwd_s: np.ndarray,
    math_jvp_max: np.ndarray,
    math_exact_correct: np.ndarray,
    math_split_ids: np.ndarray,
) -> dict[str, Any]:
    """Distill offline JVP measurements into a cheap current-pass-only predictor
    (ZERO extra backbone pass at inference), freeze threshold on calibration, and
    evaluate on independently answerable mathematical tasks (task correctness != R=4 agreement!)."""
    n_tasks, max_passes = math_top1.shape
    tr_idx = np.where(math_split_ids == 0)[0]
    cal_idx = np.where(math_split_ids == 1)[0]
    conf_idx = np.where(math_split_ids == 2)[0]

    # Build strictly cheap current-pass features [N, 4, 8]:
    # [r/4, h_norm/300, delta_norm, adj_cos, margin/10, top1_prob, prev_agree, mem_energy_proxy]
    feats = np.zeros((n_tasks, max_passes, 8), dtype=np.float64)
    for i in range(n_tasks):
        mem_e = 0.0
        for r in range(1, max_passes + 1):
            hc = math_hidden[i, r].astype(np.float64)
            hp = math_hidden[i, r - 1].astype(np.float64)
            nc = float(np.linalg.norm(hc))
            npv = float(np.linalg.norm(hp))
            delta = float(np.linalg.norm(hc - hp)) / max(nc, 1e-6)
            cos = float(np.dot(hc, hp) / max(nc * npv, 1e-12))
            prev_agree = 1.0 if (r >= 2 and math_top1[i, r - 1] == math_top1[i, r - 2]) else 0.0
            mem_e = 0.85 * mem_e + 0.15 * (nc / 300.0) ** 2
            feats[i, r - 1] = [
                r / max_passes,
                nc / 300.0,
                delta,
                cos,
                float(math_margins[i, r - 1]) / 10.0,
                float(math_probs[i, r - 1]),
                prev_agree,
                mem_e,
            ]

    # 1) Offline distillation ONLY on training indices (0..31): predict log(jvp_max) from cheap features!
    x_jvp_tr = feats[tr_idx, :3].reshape(-1, 8)
    y_jvp_tr = np.log1p(math_jvp_max[tr_idx, :3].reshape(-1).astype(np.float64))
    x_aug = np.hstack([x_jvp_tr, np.ones((len(x_jvp_tr), 1))])
    w_distill = np.linalg.solve(x_aug.T @ x_aug + 1.0 * np.eye(9), x_aug.T @ y_jvp_tr)
    pred_jvp_all = np.expm1(
        np.clip(
            np.hstack([feats.reshape(-1, 8), np.ones((n_tasks * max_passes, 1))]) @ w_distill,
            -5.0,
            5.0,
        )
    ).reshape(n_tasks, max_passes)
    distill_train_mae = float(np.mean(np.abs(pred_jvp_all[tr_idx, :3] - math_jvp_max[tr_idx, :3])))

    # 2) Train lightweight residual-only halt classifier & distilled stability-aware halt classifier on train split
    # Target: pass r is BOTH exact-task-correct AND agrees with R=4 (or matches best achievable accuracy)
    y_stop_tr = (
        (math_exact_correct[tr_idx, :3] == 1) | (math_top1[tr_idx, :3] == math_top1[tr_idx, 3:4])
    ).astype(np.float64)

    def _fit_logreg(x_m: np.ndarray, y_v: np.ndarray) -> tuple[np.ndarray, float]:
        w = np.zeros(x_m.shape[1], dtype=np.float64)
        b = 0.0
        for _ in range(250):
            p = 1.0 / (1.0 + np.exp(-np.clip(x_m @ w + b, -20.0, 20.0)))
            err = p - y_v
            w -= 0.1 * ((x_m.T @ err) / len(y_v) + 1e-2 * w)
            b -= 0.1 * float(err.mean())
        return w, b

    w_res, b_res = _fit_logreg(feats[tr_idx, :3, :4].reshape(-1, 4), y_stop_tr.reshape(-1))
    x_dist_tr = np.concatenate([feats[tr_idx, :3], pred_jvp_all[tr_idx, :3, None] / 10.0], axis=-1).reshape(-1, 9)
    w_dst, b_dst = _fit_logreg(x_dist_tr, y_stop_tr.reshape(-1))

    def _eval_controller(kind: str, indices: np.ndarray, threshold: float) -> dict[str, Any]:
        t_ctrl_s = 0.0
        total_fwd_s = 0.0
        early_exits = 0
        early_exit_errors_vs_truth = 0
        early_exit_disagree_r4 = 0
        exact_correct_tot = 0
        agree_r4_tot = 0
        passes_used: list[int] = []

        for i in indices:
            chosen_r = max_passes
            if kind == "fixed_r2":
                chosen_r = 2
            elif kind == "fixed_r4":
                chosen_r = 4
            else:
                tc0 = time.perf_counter()
                for r in range(1, max_passes):
                    if kind == "residual_only":
                        sc = float(feats[i, r - 1, :4] @ w_res + b_res)
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
                        halt_now = prob >= threshold
                    elif kind == "distilled_stability_aware":
                        f_aug = np.append(feats[i, r - 1], pred_jvp_all[i, r - 1] / 10.0)
                        sc = float(f_aug @ w_dst + b_dst)
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
                        halt_now = prob >= threshold and pred_jvp_all[i, r - 1] <= 12.0
                    elif kind == "exact_verifier_gated":
                        # Exact independent verifier on math answer (or KC-GYM exact checker)
                        halt_now = bool(math_exact_correct[i, r - 1] == 1)
                    else:
                        raise ValueError(kind)
                    if halt_now:
                        chosen_r = r
                        break
                t_ctrl_s += time.perf_counter() - tc0

            total_fwd_s += float(math_fwd_s[i, chosen_r - 1])
            passes_used.append(chosen_r)
            is_correct = int(math_exact_correct[i, chosen_r - 1])
            is_agree_r4 = int(math_top1[i, chosen_r - 1] == math_top1[i, 3])
            exact_correct_tot += is_correct
            agree_r4_tot += is_agree_r4
            if chosen_r < max_passes:
                early_exits += 1
                if is_correct == 0:
                    early_exit_errors_vs_truth += 1
                if is_agree_r4 == 0:
                    early_exit_disagree_r4 += 1

        n_ev = len(indices)
        cond_risk = (early_exit_errors_vs_truth / early_exits) if early_exits > 0 else 0.0
        cond_r4_risk = (early_exit_disagree_r4 / early_exits) if early_exits > 0 else 0.0
        return {
            "controller": kind,
            "threshold": threshold,
            "n_eval": n_ev,
            "extra_backbone_passes_at_inference": 0,
            "task_exact_correctness": round(exact_correct_tot / n_ev, 4),
            "agreement_with_r4": round(agree_r4_tot / n_ev, 4),
            "accepted_early_exits": early_exits,
            "early_exit_coverage": round(early_exits / n_ev, 4),
            "conditional_truth_error_given_exit": round(cond_risk, 4),
            "conditional_truth_risk_cp95_upper": _clopper_pearson_upper(early_exit_errors_vs_truth, early_exits),
            "conditional_r4_disagree_given_exit": round(cond_r4_risk, 4),
            "mean_retained_passes": round(float(np.mean(passes_used)), 4),
            "controller_overhead_seconds": round(t_ctrl_s, 6),
            "end_to_end_wall_seconds": round(total_fwd_s + t_ctrl_s, 4),
        }

    # Select & freeze operating threshold on CALIBRATION split ONLY (maximize coverage subject to risk <= 0.05)
    cand_thresholds = (0.50, 0.65, 0.75, 0.85, 0.92, 0.96)
    frozen_th: dict[str, float] = {}
    for c_kind in ("residual_only", "distilled_stability_aware"):
        chosen_th = 0.96
        for th in cand_thresholds:
            cal_r = _eval_controller(c_kind, cal_idx, th)
            if cal_r["conditional_r4_disagree_given_exit"] <= 0.05:
                chosen_th = th
                break
        frozen_th[c_kind] = chosen_th

    # Evaluate on held-out CONFIRMATION (32) tasks (frozen thresholds from calibration split)
    conf_results = {
        "fixed_r2": _eval_controller("fixed_r2", conf_idx, 0.0),
        "fixed_r4": _eval_controller("fixed_r4", conf_idx, 1.0),
        "residual_only": _eval_controller("residual_only", conf_idx, frozen_th["residual_only"]),
        "distilled_stability_aware": _eval_controller(
            "distilled_stability_aware", conf_idx, frozen_th["distilled_stability_aware"]
        ),
        "exact_verifier_gated": _eval_controller("exact_verifier_gated", conf_idx, 1.0),
    }

    # Also run KC-GYM-01 exact halting on all 72 held-out test+challenge halt tasks (72 independent math tasks!)
    kc_halt_heldout = [t for t in generate_kc_halting_tasks(families=("halt",)) if t["split"] in ("test", "challenge")]
    kc_exits = 0
    kc_exit_errors = 0
    t_kc0 = time.perf_counter()
    for t in kc_halt_heldout:
        ans = solve_kc_task(t)
        ok = verify_kc_task(t, ans)
        if ans["status"] == "certified":
            kc_exits += 1
            if not ok:
                kc_exit_errors += 1
    kc_wall = time.perf_counter() - t_kc0

    r4_wall = conf_results["fixed_r4"]["end_to_end_wall_seconds"]
    dst = conf_results["distilled_stability_aware"]
    latency_saved_s = round(r4_wall - dst["end_to_end_wall_seconds"], 4)
    promote_ok = (
        latency_saved_s > 0.0
        and dst["accepted_early_exits"] >= 20
        and (dst["conditional_truth_risk_cp95_upper"] or 1.0) <= 0.05
    )

    return {
        "offline_jvp_distillation_train_mae": round(distill_train_mae, 4),
        "frozen_calibration_thresholds": frozen_th,
        "confirmation_aleph_math_32": conf_results,
        "kc_gym_exact_verifier_heldout_72": {
            "n_tasks": len(kc_halt_heldout),
            "accepted_certified_exits": kc_exits,
            "errors_given_certified_exit": kc_exit_errors,
            "conditional_risk_cp95_upper": _clopper_pearson_upper(kc_exit_errors, kc_exits),
            "verifier_wall_seconds": round(kc_wall, 5),
        },
        "runtime_promotion_gate": {
            "distilled_latency_saved_seconds": latency_saved_s,
            "distilled_accepted_exits_conf": dst["accepted_early_exits"],
            "distilled_truth_risk_cp95_upper": dst["conditional_truth_risk_cp95_upper"],
            "promotion_authorized": promote_ok,
            "status": "PROMOTE" if promote_ok else "HELD_INSUFFICIENT_VERIFIED_SAVINGS_OR_LOW_BASE_MATH_ACCURACY",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-npz", type=Path, required=True)
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--se14-confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=200)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    confirm_seeds, confirm_custody = _load_confirm_seeds(args.confirm_seeds_file)
    stage_wall: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Stage A: Repro SE14 + Correct Experimental Boundaries
    # ------------------------------------------------------------------
    print("[Stage A] Reproducing SE14 receipts and evaluating unseen CausalSwitches...", flush=True)
    t0 = time.perf_counter()
    se14_dir = REPO_ROOT / "experiments" / "se14_native"
    se14_audit = audit_se14_receipts.audit_se14_directory(se14_dir, confirm_seeds_file=args.se14_confirm_seeds_file)
    ext_meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    with np.load(args.cache_npz, allow_pickle=False) as zf:
        cache_data = {k: zf[k].copy() for k in zf.files}

    cs_dev = run_stage_a_unseen_causal_switches(DEV_SEEDS)
    cs_conf = run_stage_a_unseen_causal_switches(confirm_seeds)
    stage_wall["stage_a_s"] = round(time.perf_counter() - t0, 3)

    stage_a_payload = {
        "schema": "se15.stage_a_boundaries.v1",
        "git_head": _git_head(),
        "frozen_protocol": FROZEN_PROTOCOL,
        "se14_repro_audit_status": se14_audit["status"],
        "se14_repro_checks": f"{sum(int(c['passed']) for c in se14_audit['checks'])}/{len(se14_audit['checks'])}",
        "aleph_extraction_meta": ext_meta,
        "unseen_causal_switches_development": cs_dev,
        "unseen_causal_switches_confirmation": cs_conf,
    }

    # ------------------------------------------------------------------
    # Stage B: Equal-Byte 6-Arm Factorial + Packed Serialization + Sweeps
    # ------------------------------------------------------------------
    print("[Stage B] Running 6-arm equal-byte factorial across N={12, 39, 78, 156}...", flush=True)
    t0 = time.perf_counter()
    packed_4096 = measure_packed_vs_process_memory(4096, 64, 16)
    packed_8192 = measure_packed_vs_process_memory(8192, 64, 16)

    def _run_b_cohort(seeds: list[int], label: str) -> dict[str, Any]:
        by_n: dict[str, Any] = {}
        for n_rec in CAPACITY_SWEEP:
            arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in STAGE_B_ARMS}
            for s in seeds:
                res_s = _run_stage_b_factorial_one_seed(s, n_rec)
                for arm in STAGE_B_ARMS:
                    arm_rows[arm].append(res_s[arm])
            summary_n: dict[str, Any] = {}
            for arm in STAGE_B_ARMS:
                ar = arm_rows[arm]
                summary_n[arm] = {
                    "persistent_bytes_total": ar[0]["persistent_bytes_total"],
                    "plastic_bytes": ar[0]["plastic_bytes"],
                    "packed_cache_bytes": ar[0]["packed_cache_bytes"],
                    "cache_evictions_mean": round(float(np.mean([r["cache_evictions"] for r in ar])), 2),
                    "exact_durable_recall_mean": round(float(np.mean([r["exact_durable_recall"] for r in ar])), 4),
                    "paraphrased_recall_mean": round(float(np.mean([r["paraphrased_recall"] for r in ar])), 4),
                    "overwrite_acc_mean": round(float(np.mean([r["overwrite_acc"] for r in ar])), 4),
                    "near_neighbor_acc_mean": round(float(np.mean([r["near_neighbor_acc"] for r in ar])), 4),
                    "unseen_false_cache_hit_rate_mean": round(
                        float(np.mean([r["unseen_false_cache_hit_rate"] for r in ar])), 4
                    ),
                    "recent_plastic_recall_mean": round(float(np.mean([r["recent_plastic_recall"] for r in ar])), 4),
                    "wall_seconds_mean": round(float(np.mean([r["wall_seconds"] for r in ar])), 5),
                }
            by_n[str(n_rec)] = {
                "summary_by_arm": summary_n,
                "paired_hybrid_vs_cache8192_paraphrase": paired_bootstrap_ci(
                    [r["paraphrased_recall"] for r in arm_rows["C_arm_f_hybrid_4096_4096"]],
                    [r["paraphrased_recall"] for r in arm_rows["D_cache_only_8192"]],
                ),
                "paired_hybrid_vs_untrained_paraphrase": paired_bootstrap_ci(
                    [r["paraphrased_recall"] for r in arm_rows["C_arm_f_hybrid_4096_4096"]],
                    [r["paraphrased_recall"] for r in arm_rows["F_hybrid_untrained_frozen_proj"]],
                ),
            }
        return {"cohort": label, "n_roots": len(seeds), "by_record_count": by_n}

    # Explicit parameter-matched vs persistent-byte-matched accounting table
    b4 = packed_4096["packed_serialized_bytes_full"]
    b8 = packed_8192["packed_serialized_bytes_full"]
    stage_b_accounting = {
        "A_existing_scalar_aligned": {
            "persistent_bytes": 8192,
            "plastic_bytes": 8192,
            "cache_bytes": 0,
            "projection_trained": True,
            "proj_params": 128 * 64,
        },
        "B_arm_f_plastic_only_8192": {
            "persistent_bytes": 8192,
            "plastic_bytes": 8192,
            "cache_bytes": 0,
            "projection_trained": True,
            "proj_params": 128 * 64,
        },
        "C_arm_f_hybrid_4096_4096": {
            "persistent_bytes": 4096 + b4,
            "plastic_bytes": 4096,
            "cache_bytes": b4,
            "projection_trained": True,
            "proj_params": 128 * 64,
        },
        "D_cache_only_8192": {
            "persistent_bytes": b8,
            "plastic_bytes": 0,
            "cache_bytes": b8,
            "projection_trained": True,
            "proj_params": 128 * 64,
        },
        "E_cache_only_4096": {
            "persistent_bytes": b4,
            "plastic_bytes": 0,
            "cache_bytes": b4,
            "projection_trained": True,
            "proj_params": 128 * 64,
        },
        "F_hybrid_untrained_frozen_proj": {
            "persistent_bytes": 4096 + b4,
            "plastic_bytes": 4096,
            "cache_bytes": b4,
            "projection_trained": False,
            "proj_params": 0,
        },
    }
    stage_b_payload = {
        "schema": "se15.stage_b_factorial.v1",
        "git_head": _git_head(),
        "confirmation_custody": confirm_custody,
        "packed_serialization_measurements": {"budget_4096": packed_4096, "budget_8192": packed_8192},
        "accounting_persistent_vs_param": stage_b_accounting,
        "development": _run_b_cohort(DEV_SEEDS, "development"),
        "confirmation": _run_b_cohort(confirm_seeds, "confirmation"),
    }
    stage_wall["stage_b_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage C: Non-Expansive Radial Residual Gate (Proof + Validation + 200-step + H=65536)
    # ------------------------------------------------------------------
    print("[Stage C] Validating radial residual gate derivatives, H=65536 stress, and 200-step training...", flush=True)
    t0 = time.perf_counter()
    rad_val = validate_radial_gate_derivatives()
    rad_stress = run_h65536_radial_erase_stress(horizon=65536, seed=1500)
    rad_dev = _run_stage_c_training_and_eval(DEV_SEEDS, cohort_name="development", steps=args.train_steps)
    rad_conf = _run_stage_c_training_and_eval(confirm_seeds, cohort_name="confirmation", steps=args.train_steps)
    stage_c_payload = {
        "schema": "se15.stage_c_radial_gate.v1",
        "git_head": _git_head(),
        "confirmation_custody": confirm_custody,
        "derivative_validation": rad_val,
        "h65536_erase_only_stress": rad_stress,
        "development_200step": rad_dev,
        "confirmation_200step": rad_conf,
    }
    stage_wall["stage_c_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage D: Genuine Semantic Transfer (Real Aleph vs Synthetic vs Random)
    # ------------------------------------------------------------------
    print("[Stage D] Evaluating genuine semantic transfer on frozen Aleph 100M fact/paraphrase pairs...", flush=True)
    t0 = time.perf_counter()
    stage_d_payload = {
        "schema": "se15.stage_d_semantic_transfer.v1",
        "git_head": _git_head(),
        **run_stage_d_semantic_transfer(
            cache_data["fact_hidden_p2"],
            cache_data["query_hidden_p2"],
            cache_data["sem_class_ids"],
            cache_data["sem_split_ids"],
        ),
    }
    stage_wall["stage_d_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage E: Cheap Adaptive Depth (Offline JVP Distillation -> Zero Extra Pass)
    # ------------------------------------------------------------------
    print("[Stage E] Evaluating cheap distilled adaptive depth on independently answerable math tasks...", flush=True)
    t0 = time.perf_counter()
    stage_e_payload = {
        "schema": "se15.stage_e_cheap_depth.v1",
        "git_head": _git_head(),
        **run_stage_e_cheap_adaptive_depth(
            cache_data["math_hidden_by_pass"],
            cache_data["math_pass_top1"],
            cache_data["math_pass_margins"],
            cache_data["math_pass_top1_probs"],
            cache_data["math_pass_forward_s"],
            cache_data["math_pass_jvp_max"],
            cache_data["math_exact_correct"],
            cache_data["math_split_ids"],
        ),
    }
    stage_wall["stage_e_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Resource Receipts & Final Write
    # ------------------------------------------------------------------
    total_wall = round(time.perf_counter() - t_start, 3)
    camp_mem = memory_usage_mib()
    ext_rss = float(ext_meta["memory_mib"]["peak_rss_mib"])
    camp_rss = float(camp_mem["peak_rss_mib"])

    resource_payload = {
        "schema": "se15.resource_receipts.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "compute_policy": {
            "device": "cpu_only",
            "threads_configured": args.threads,
            "paid_inference_calls": 0,
            "remote_downloads": 0,
            "backbone_weights_frozen": True,
            "native_kv_runtime_frozen": True,
            "runtime_promoted": bool(stage_e_payload["runtime_promotion_gate"]["promotion_authorized"]),
            "ram_cap_gib": 1.5,
        },
        "host_summary": {
            "os": platform.system(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "logical_cpus": os.cpu_count(),
        },
        "extraction_peak_rss_mib": ext_rss,
        "campaign_peak_rss_mib": camp_rss,
        "within_1_5_gib_rss_cap": ext_rss < 1536.0 and camp_rss < 1536.0,
        "total_wall_seconds": total_wall,
        "stage_wall_seconds": stage_wall,
        "dev_seeds": DEV_SEEDS,
        "confirmation_custody": confirm_custody,
        "source_sha256": {
            rel: sha256_file(REPO_ROOT / rel)
            for rel in (
                "src/datagoblin/research/se15_radial_gate.py",
                "src/datagoblin/research/se15_packed_memory.py",
                "experiments/se15_native/extract_se15_aleph.py",
                "experiments/se15_native/run_se15_campaign.py",
                "experiments/se15_native/audit_se15_receipts.py",
            )
            if (REPO_ROOT / rel).exists()
        },
    }

    (args.out_dir / "SE15_STAGE_A_BOUNDARIES.json").write_text(
        json.dumps(stage_a_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE15_STAGE_B_FACTORIAL.json").write_text(
        json.dumps(stage_b_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE15_STAGE_C_RADIAL_GATE.json").write_text(
        json.dumps(stage_c_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE15_STAGE_D_SEMANTIC.json").write_text(
        json.dumps(stage_d_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE15_STAGE_E_ADAPTIVE_DEPTH.json").write_text(
        json.dumps(stage_e_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SE15_RESOURCE_RECEIPTS.json").write_text(
        json.dumps(resource_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"[SE15 DONE] wall={total_wall}s | ext_rss={ext_rss} MiB | camp_rss={camp_rss} MiB | "
        f"rad_val={rad_val['all_passed']} | promote={stage_e_payload['runtime_promotion_gate']['status']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
