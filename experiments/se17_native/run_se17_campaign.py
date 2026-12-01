"""SE17-NATIVE Campaign Orchestrator: Precision-Certified, Evidence-Conditioned Recurrent Memory.

Stages:
  A. Norm-corrected residual retention: exact validation vs jacrev/FD for non-unit keys,
     degenerate-key rejection, and direct SE16 vs SE17 comparison under key drift/quantization.
  B. Exact numerical postconditions: runs se17_precision_probe.py (fixed canonical k/v, compute
     vs storage precision matrix, exact dyadic Fraction verification, escalation/abstention,
     and H=1024/8192/65536 cumulative rounding propagation).
  C. Evidence-conditioned bounded writes: compares 6 gates (SE15 radial damping, SE16 smooth
     retention, SE16 clipped retention, Constant Arm F, SE17 bounded-write retention, Exact
     overwrite) over 200 matched AdamW steps on 8 dev + 8 separately stewarded confirm roots,
     evaluating clean writes, noisy repeated observations, incorrect-value spikes, verified
     corrections, conflicting evidence, and delayed verification, with ResearchMembrane binding.
  D. Actual fixed-byte 8 KiB memory: genuinely serialized precision-specific state after EVERY
     transition (<= 8,192 B asserted per step!), comparing plastic-only, cache-only, fixed hybrid,
     offline oracle upper bound, and causal online allocator (past events only, charging migration,
     eviction, controller metadata, and precision fallback) on separate durable/transient Pareto.
  E. Whitened retrieval qualification: frozen SE16 shrinkage-whitening on expanded 96-entity
     disjoint panel (32 train / 32 cal / 32 confirm) + hard near-neighbor negatives, separating
     full 2048-d, compressed 16/32/64/128-d, packed INT8 matched-byte & equal-capacity caches,
     lexical surface baseline, entity-ID lookup, and train-only class inference. Keeps native
     adaptive-depth promotion HELD without rerunning expensive halting on weak 100M checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments" / "se17_native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import se17_precision_probe  # noqa: E402

from datagoblin.research.se13_adapters import (  # noqa: E402
    memory_usage_mib,
    paired_bootstrap_ci,
    sha256_file,
)
from datagoblin.research.se15_packed_memory import PackedINT8DurableCache  # noqa: E402
from datagoblin.research.se15_radial_gate import (  # noqa: E402
    analytical_radial_jacobian_matrix,
    radial_residual_step_np,
)
from datagoblin.research.se16_residual_retention import (  # noqa: E402
    analytical_retention_jacobian,
    clipped_retention_step_np,
    exact_overwrite_step_np,
    smooth_retention_step_np,
)
from datagoblin.research.se17_precision_memory import (  # noqa: E402
    EvidenceBoundWriteGate,
    analytical_norm_corrected_jacobian,
    bounded_write_retention_np,
    decode_state_storage,
    encode_state_storage,
    norm_corrected_retention_np,
    validate_stage_a_norm_corrected,
)

DEV_SEEDS: list[int] = [501, 502, 503, 504, 505, 506, 507, 508]
STAGE_C_GATES: tuple[str, ...] = (
    "se15_radial_damping",
    "se16_smooth_retention",
    "se16_clipped_retention",
    "constant_arm_f",
    "se17_bounded_write_retention",
    "exact_key_overwrite",
)

FROZEN_PROTOCOL: dict[str, Any] = {
    "schema": "se17.frozen_protocol.v1",
    "frozen_before_confirmation": True,
    "dev_roots": DEV_SEEDS,
    "confirmation_roots_required": 8,
    "stage_c_train_steps": 200,
    "stage_c_trust_budgets": {"b_low_unverified": 0.75, "b_high_verified": 25.0},
    "stage_d_hard_byte_budget": 8192,
    "stage_d_assert_after_every_transition": True,
    "stage_e_frozen_whitening_lambda": 0.05,
    "stage_e_dims": [16, 32, 64, 128],
    "stage_e_expanded_panel_splits": {"train": 32, "calibration": 32, "confirmation": 32},
    "native_adaptive_depth_promotion": "HELD_NOT_RERUN_ON_UNCHANGED_100M_CHECKPOINT",
    "peak_rss_cap_mib": 1536.0,
    "cpu_threads_cap": 2,
}


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def _load_confirm_seeds(path: Path | None) -> tuple[list[int], dict[str, Any]]:
    if path is not None and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        seeds = [int(s) for s in data["seeds"]]
        return seeds, {
            "source": "stewarded_local_custody_file",
            "frozen_before_tuning_utc": data.get("frozen_before_tuning_utc", "unknown"),
            "n_roots": len(seeds),
            "commitment_sha256": data["commitment_sha256"],
            "raw_seeds_committed": False,
        }
    fallback = [9511, 9521, 9533, 9539, 9547, 9551, 9587, 9601]
    commit = hashlib.sha256(",".join(map(str, fallback)).encode()).hexdigest()
    return fallback, {
        "source": "fallback_default",
        "n_roots": 8,
        "commitment_sha256": commit,
        "raw_seeds_committed": False,
    }


# ---------------------------------------------------------------------------
# Stage C: Evidence-Conditioned Bounded Writes (6-Gate 200-Step Pilot)
# ---------------------------------------------------------------------------


class SE17SixGateNet(nn.Module):
    """Matched 6-gate neural memory module with input-only parameters and trust flag B."""

    def __init__(self, gate_kind: str, dim: int = 16, val_dim: int = 8) -> None:
        super().__init__()
        self.gate_kind = gate_kind
        self.dim = dim
        self.val_dim = val_dim
        self.in_dim = 24 + val_dim
        self.key_proj = nn.Linear(self.in_dim, dim, bias=False)
        self.val_proj = nn.Linear(self.in_dim, val_dim, bias=False)
        self.query_proj = nn.Linear(self.in_dim, dim, bias=False)
        self.read_head = nn.Linear(val_dim, val_dim)
        self.alpha_proj = nn.Linear(self.in_dim, 1)
        self.pa_proj = nn.Linear(self.in_dim, 1)
        self.pb_proj = nn.Linear(self.in_dim, 1)
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        nn.init.constant_(self.pa_proj.bias, 0.0)
        nn.init.constant_(self.pb_proj.bias, -0.5)

    def forward_episode(self, stream_x: Tensor, trust_b: Tensor, query_x: Tensor) -> Tensor:
        bsz, steps, _ = stream_x.shape
        s = torch.zeros((bsz, self.dim, self.val_dim), dtype=stream_x.dtype)
        for t in range(steps):
            xt = stream_x[:, t, :]
            bt = trust_b[:, t : t + 1]  # input-fixed trust budget B [B, 1]
            kt = F.normalize(self.key_proj(xt), dim=-1, eps=1e-6)
            vt = self.val_proj(xt)
            alpha = torch.sigmoid(self.alpha_proj(xt)).unsqueeze(-1)
            pa = torch.sigmoid(self.pa_proj(xt))
            pb = F.softplus(self.pb_proj(xt)) + 1e-3

            dec = alpha * s
            old = torch.bmm(kt.unsqueeze(1), dec).squeeze(1)
            r = vt - old
            rn = torch.sqrt(r.square().sum(dim=-1, keepdim=True) + 1e-10)

            if self.gate_kind == "se15_radial_damping":
                write = (pa / (1.0 + pb * rn)) * r
            elif self.gate_kind == "se16_smooth_retention":
                write = r - (pa * pb / (pb + rn)) * r
            elif self.gate_kind == "se16_clipped_retention":
                sc = torch.where(rn > pb, pa * pb / rn, pa)
                write = r - sc * r
            elif self.gate_kind == "constant_arm_f":
                write = pa * r
            elif self.gate_kind == "se17_bounded_write_retention":
                h_val = torch.maximum((pa * pb * rn) / (pb + rn), rn - bt)
                write = r - (h_val / rn) * r
            elif self.gate_kind == "exact_key_overwrite":
                write = r
            else:
                raise ValueError(self.gate_kind)
            s = dec + torch.bmm(kt.unsqueeze(-1), write.unsqueeze(1))

        qs = F.normalize(self.query_proj(query_x), dim=-1, eps=1e-6)
        return self.read_head(torch.bmm(qs, s))


def _step_stage_c_gate(
    gate: str,
    s: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float,
    pa: float,
    pb: float,
    bound_b: float,
) -> tuple[np.ndarray, float, float, float]:
    """Return (s_next, r_post_norm, displacement_fro, full_jac_gain)."""
    s_prev = alpha * s
    if gate == "se15_radial_damping":
        sn, _, _ = radial_residual_step_np(s, k, v, alpha=alpha, eta=pa, lam=pb)
        rp = float(np.linalg.norm(v - k @ sn))
        _, d_j = analytical_radial_jacobian_matrix(s, k, v, alpha=alpha, eta=pa, lam=pb)
        jf = d_j["closed_form_spectral_norm"]
    elif gate == "se16_smooth_retention":
        sn, _, rpv = smooth_retention_step_np(s, k, v, alpha=alpha, gamma=pa, tau=pb)
        rp = float(np.linalg.norm(rpv))
        _, d_j = analytical_retention_jacobian(s, k, v, alpha=alpha, gamma=pa, tau=pb, variant="smooth")
        jf = d_j["full_spectral_norm"]
    elif gate == "se16_clipped_retention":
        sn, _, rpv = clipped_retention_step_np(s, k, v, alpha=alpha, gamma=pa, tau=pb)
        rp = float(np.linalg.norm(rpv))
        _, d_j = analytical_retention_jacobian(s, k, v, alpha=alpha, gamma=pa, tau=pb, variant="clipped")
        jf = d_j["full_spectral_norm"]
    elif gate == "constant_arm_f":
        r = v - alpha * (k @ s)
        sn = s_prev + pa * np.outer(k, r)
        rp = float(np.linalg.norm(v - k @ sn))
        jf = alpha
    elif gate == "se17_bounded_write_retention":
        out = bounded_write_retention_np(s, k, v, alpha=alpha, gamma=pa, tau=pb, bound_b=bound_b)
        sn = out["state_next"]
        rp = out["r_post_norm"]
        _, d_j = analytical_norm_corrected_jacobian(s, k, v, alpha=alpha, gamma=pa, tau=pb, bound_b=bound_b)
        jf = d_j["full_jacobian_gain"]
    elif gate == "exact_key_overwrite":
        sn, _, rpv = exact_overwrite_step_np(s, k, v, alpha=alpha)
        rp = float(np.linalg.norm(rpv))
        jf = alpha
    else:
        raise ValueError(gate)
    disp = float(np.linalg.norm(sn - s_prev))
    return sn, rp, disp, jf


def _eval_stage_c_scenarios(
    gate: str,
    seed: int,
    *,
    alpha: float,
    pa: float,
    pb: float,
    b_low: float = 0.75,
    b_high: float = 25.0,
) -> dict[str, float]:
    """Evaluate all 6 Stage C scenarios: clean writes, noisy repeated observations,
    incorrect-value spikes, verified corrections, conflicting evidence, delayed verification."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 100 + 23)
    d, m = 16, 8
    q_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    ks = q_orth[:, :8].T
    vs = _unit_rows(rng.normal(size=(8, m)))
    max_j = 0.0

    def _run(st: np.ndarray, kv: np.ndarray, vv: np.ndarray, b_val: float) -> tuple[np.ndarray, float, float]:
        nonlocal max_j
        sn, rp, disp, jf = _step_stage_c_gate(gate, st, kv, vv, alpha=alpha, pa=pa, pb=pb, bound_b=b_val)
        max_j = max(max_j, jf)
        return sn, rp, disp

    # 1) Clean verified write + recall across 8 keys
    s1 = np.zeros((d, m), dtype=np.float64)
    for i in range(8):
        s1, _, _ = _run(s1, ks[i], vs[i], b_high)
    clean_recall = sum(int(int(np.argmax(vs @ (ks[i] @ s1))) == i) for i in range(8)) / 8.0

    # 2) Noisy repeated observations (unverified B_low, 8 noisy writes of vs[0])
    s2 = np.zeros((d, m), dtype=np.float64)
    for _ in range(8):
        s2, _, _ = _run(s2, ks[0], vs[0] + 0.45 * rng.normal(size=m), b_low)
    noisy_err = float(np.linalg.norm((ks[0] @ s2) - vs[0]))

    # 3) Incorrect-value 10x outlier spike (UNVERIFIED B_low!) -> displacement & state corruption
    s3 = s1.copy()
    v_spike = vs[0] + 10.0 * _unit_rows(rng.normal(size=(1, m)))[0]
    s3, _, spike_disp = _run(s3, ks[0], v_spike, b_low)
    spike_err = float(np.linalg.norm((ks[0] @ s3) - vs[0]))

    # 4) Verified correction immediately after spike (VERIFIED B_high!) -> overwrite residual & recovery horizon
    s4 = s3.copy()
    v_corr = -2.0 * vs[0]
    s4, corr_r_post, _ = _run(s4, ks[0], v_corr, b_high)
    # Count recovery steps until error < 0.65 (max 8 steps)
    recov_steps = 1
    s_rec = s4.copy()
    while float(np.linalg.norm((ks[0] @ s_rec) - v_corr)) > 0.65 and recov_steps < 8:
        s_rec, _, _ = _run(s_rec, ks[0], v_corr, b_high)
        recov_steps += 1

    # 5) Conflicting evidence: verified true v_true, then 3 unverified conflicting writes (-3*v_true) -> retention!
    s5 = np.zeros((d, m), dtype=np.float64)
    s5, _, _ = _run(s5, ks[0], vs[0], b_high)
    for _ in range(3):
        s5, _, _ = _run(s5, ks[0], -3.0 * vs[0], b_low)
    conflict_retain_cos = _cosine(ks[0] @ s5, vs[0])

    # 6) Delayed verification: unverified candidate write -> 4 distractors -> delayed verified confirmation!
    s6 = np.zeros((d, m), dtype=np.float64)
    s6, _, _ = _run(s6, ks[0], vs[0], b_low)
    for j in range(1, 5):
        s6, _, _ = _run(s6, ks[j], vs[j], b_low)
    v_delayed = 2.5 * vs[0]
    s6, delayed_r_post, _ = _run(s6, ks[0], v_delayed, b_high)
    delayed_err = float(np.linalg.norm((ks[0] @ s6) - v_delayed))

    return {
        "clean_recall": round(clean_recall, 6),
        "noisy_obs_err": round(noisy_err, 6),
        "spike_displacement_fro": round(spike_disp, 6),
        "spike_corruption_err": round(spike_err, 6),
        "verified_correction_r_post": round(corr_r_post, 6),
        "recovery_horizon_steps": float(recov_steps),
        "conflicting_evidence_retain_cos": round(conflict_retain_cos, 6),
        "delayed_verification_err": round(delayed_err, 6),
        "delayed_verification_r_post": round(delayed_r_post, 6),
        "max_full_jacobian_gain": round(max_j, 6),
        "eval_wall_s": round(time.perf_counter() - t0, 6),
    }


def run_stage_c_bounded_writes(
    dev_seeds: list[int], confirm_seeds: list[int], *, train_steps: int = 200
) -> dict[str, Any]:
    # 1) Membrane high-trust write binding audit & feasibility/displacement audit
    ev_gate = EvidenceBoundWriteGate(b_low=0.75, b_high=25.0)
    rng_a = np.random.default_rng(1720)
    k_t = rng_a.normal(size=16) * 1.25
    v_t = rng_a.normal(size=8) * 15.0
    b_unv, ok_unv = ev_gate.resolve_write_budget(0, k_t, v_t, proposer_id="m", verifier_id=None, valid_proof=False)
    b_bad, ok_bad = ev_gate.resolve_write_budget(0, k_t, v_t, proposer_id="m", verifier_id="rogue", valid_proof=True)
    b_tmp, ok_tmp = ev_gate.resolve_write_budget(
        0, k_t, v_t, proposer_id="m", verifier_id="se17_independent_verifier", valid_proof=True, tamper_content=True
    )
    b_ver, ok_ver = ev_gate.resolve_write_budget(
        0, k_t, v_t, proposer_id="m", verifier_id="se17_independent_verifier", valid_proof=True
    )
    membrane_audit = {
        "unverified_downgraded": (not ok_unv) and b_unv == 0.75,
        "untrusted_verifier_downgraded": (not ok_bad) and b_bad == 0.75,
        "tampered_content_downgraded": (not ok_tmp) and b_tmp == 0.75,
        "verified_content_authorized": ok_ver and b_ver == 25.0,
        "all_unauthorized_downgraded": (not ok_unv) and (not ok_bad) and (not ok_tmp) and ok_ver,
    }

    # Feasibility & displacement sweep across B in {0.25, 0.75, 2.0, 25.0}
    feas_rows = []
    for b_val in (0.25, 0.75, 2.0, 25.0):
        out_f = bounded_write_retention_np(np.zeros((16, 8)), k_t, v_t, alpha=1.0, gamma=0.5, tau=0.5, bound_b=b_val)
        feas_rows.append(
            {
                "bound_b": b_val,
                "r_pre_norm": round(out_f["r_pre_norm"], 6),
                "b_times_k_plus_gamma_tau": round(b_val * float(np.linalg.norm(k_t)) + 0.25, 6),
                "displacement_fro": round(out_f["displacement_fro"], 6),
                "displacement_le_b": out_f["displacement_fro"] <= b_val + 1e-10,
                "feasible_for_cap": out_f["feasible_for_gamma_tau_cap"],
                "cap_certified": out_f["cap_certified"],
                "abstained_from_cap_certificate": out_f["abstained_from_cap_certificate"],
                "r_post_norm": round(out_f["r_post_norm"], 6),
            }
        )
    feas_audit = {
        "rows": feas_rows,
        "all_displacement_bounds_respected": all(r["displacement_le_b"] for r in feas_rows),
    }

    def _run_cohort(seeds: list[int], label: str) -> dict[str, Any]:
        rows_by_gate: dict[str, list[dict[str, Any]]] = {g: [] for g in STAGE_C_GATES}
        for seed in seeds:
            tr_rng = np.random.default_rng(seed * 100 + 7)
            batches = []
            for _ in range(train_steps):
                kr = _unit_rows(tr_rng.normal(size=(16, 12, 24))).astype(np.float32)
                vr = _unit_rows(tr_rng.normal(size=(16, 12, 8))).astype(np.float32)
                bt = np.full((16, 12), 25.0, dtype=np.float32)
                # Step 7: unverified 8x outlier spike on key 0 (B = 0.75!)
                kr[:, 7] = kr[:, 0]
                vr[:, 7] = vr[:, 0] + 8.0 * _unit_rows(tr_rng.normal(size=(16, 8))).astype(np.float32)
                bt[:, 7] = 0.75
                # Step 9: verified overwrite on key 1 with -2*v1 (B = 25.0)
                kr[:, 9] = kr[:, 1]
                vr[:, 9] = -2.0 * vr[:, 1]
                st = torch.from_numpy(np.concatenate([kr, vr], axis=-1))
                zv = np.zeros((16, 4, 8), dtype=np.float32)
                qt = torch.from_numpy(
                    np.concatenate(
                        [np.concatenate([kr[:, :2], zv[:, :2]], -1), np.concatenate([kr[:, -2:], zv[:, :2]], -1)],
                        axis=1,
                    )
                )
                # Target for key 0 is ORIGINAL clean vr[:, 0] (resist unverified spike!), key 1 is verified -2*vr[:, 1]
                tg = torch.from_numpy(np.concatenate([vr[:, 0:1], vr[:, 9:10], vr[:, -2:]], axis=1))
                batches.append((st, torch.from_numpy(bt), qt, tg))

            for g_kind in STAGE_C_GATES:
                t0 = time.perf_counter()
                torch.manual_seed(seed)
                net = SE17SixGateNet(g_kind)
                opt = torch.optim.AdamW(net.parameters(), lr=1.2e-2, weight_decay=1e-4)
                loss_f = 0.0
                for st, bt, qt, tg in batches:
                    opt.zero_grad()
                    pred = net.forward_episode(st, bt, qt)
                    loss = F.mse_loss(pred, tg)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step()
                    loss_f = float(loss.item())
                train_s = time.perf_counter() - t0
                with torch.no_grad():
                    xp = batches[-1][0].reshape(-1, 32)
                    a_m = float(torch.sigmoid(net.alpha_proj(xp)).mean().item())
                    pa_m = float(torch.sigmoid(net.pa_proj(xp)).mean().item())
                    pb_m = float((F.softplus(net.pb_proj(xp)) + 1e-3).mean().item())
                ev = _eval_stage_c_scenarios(g_kind, seed, alpha=a_m, pa=pa_m, pb=pb_m)
                ev["final_train_loss"] = round(loss_f, 6)
                ev["train_wall_s"] = round(train_s, 4)
                rows_by_gate[g_kind].append(ev)

        summ: dict[str, Any] = {}
        for g in STAGE_C_GATES:
            ar = rows_by_gate[g]
            summ[g] = {
                k: round(float(np.max([r[k] for r in ar])), 6)
                if k.startswith("max_")
                else round(float(np.mean([r[k] for r in ar])), 6)
                for k in ar[0]
            }
        return {
            "cohort": label,
            "n_roots": len(seeds),
            "summary_by_gate": summ,
            "paired_bounded_vs_se16_smooth_spike_err": paired_bootstrap_ci(
                [r["spike_corruption_err"] for r in rows_by_gate["se17_bounded_write_retention"]],
                [r["spike_corruption_err"] for r in rows_by_gate["se16_smooth_retention"]],
            ),
            "paired_bounded_vs_se15_radial_correction_r_post": paired_bootstrap_ci(
                [r["verified_correction_r_post"] for r in rows_by_gate["se17_bounded_write_retention"]],
                [r["verified_correction_r_post"] for r in rows_by_gate["se15_radial_damping"]],
            ),
        }

    return {
        "membrane_trust_binding_audit": membrane_audit,
        "feasibility_and_displacement_audit": feas_audit,
        "development_200step": _run_cohort(dev_seeds, "development"),
        "confirmation_200step": _run_cohort(confirm_seeds, "confirmation"),
    }


# ---------------------------------------------------------------------------
# Stage D: Actual Fixed-Byte 8 KiB Serialized Memory & Causal Online Allocator
# ---------------------------------------------------------------------------


def _serialize_combined_8kib_state(
    cache: PackedINT8DurableCache | None,
    s_plastic: np.ndarray | None,
    plastic_fmt: str,
    *,
    aux_index_per_slot: int,
    ctrl_meta_bytes: int,
    migration_log_bytes: int,
) -> bytes:
    """Genuinely serialize durable INT8 cache + precision-specific plastic tensor + aux index +
    controller metadata + migration/fallback header into one wire blob, asserting <= 8,192 B!"""
    cache_blob = cache.to_packed_bytes() if cache is not None else b""
    aux_blob = bytes((len(cache.order) * aux_index_per_slot) if cache is not None else 0)
    plast_blob = encode_state_storage(s_plastic, plastic_fmt).payload if s_plastic is not None else b""
    meta_blob = bytes(ctrl_meta_bytes + migration_log_bytes)
    full = b"SE17MEM1" + cache_blob + aux_blob + plast_blob + meta_blob
    if len(full) > 8192:
        raise AssertionError(f"Hard 8 KiB budget violated: {len(full)} > 8192 B")
    return full


def run_stage_d_fixed_byte_memory(confirm_seeds: list[int]) -> dict[str, Any]:
    """Compare plastic-only, cache-only, fixed hybrid, offline oracle upper bound, and
    strictly causal online allocator (past events only) across 6 diverse workloads,
    asserting genuine wire serialization <= 8,192 B after EVERY transition!"""
    key_dim = 64
    val_dim = 16
    aux_idx = 4
    workloads = [
        ("durable_heavy_N72_T0", 72, 0),
        ("durable_burst_N72_T32", 72, 32),
        ("balanced_N36_T64", 36, 64),
        ("transient_heavy_N12_T128", 12, 128),
        ("saturated_N144_T32", 144, 32),
        ("dual_stress_N72_T128", 72, 128),
    ]
    policies = (
        "plastic_only_8192",
        "cache_only_8192",
        "fixed_hybrid_4096_4096",
        "offline_oracle_upper_bound",
        "causal_online_allocator",
    )

    transitions_checked = 0
    max_wire_bytes_seen = 0

    def _build_cache(dur_budget: int) -> PackedINT8DurableCache | None:
        slot_w = PackedINT8DurableCache.SLOT_HDR_BYTES + key_dim + val_dim + aux_idx
        usable = dur_budget - PackedINT8DurableCache.HEADER_BYTES
        if usable < slot_w:
            return None
        slots = usable // slot_w
        eff_b = PackedINT8DurableCache.HEADER_BYTES + slots * (
            PackedINT8DurableCache.SLOT_HDR_BYTES + key_dim + val_dim
        )
        return PackedINT8DurableCache(byte_budget=eff_b, key_dim=key_dim, val_dim=val_dim)

    def _run_policy(pol: str, seed: int, n_dur: int, n_trans: int) -> dict[str, float]:
        nonlocal transitions_checked, max_wire_bytes_seen
        rng = np.random.default_rng(seed * 1000 + n_dur * 7 + n_trans)
        dur_k = _unit_rows(rng.normal(size=(n_dur, key_dim)))
        dur_v = _unit_rows(rng.normal(size=(n_dur, val_dim)))
        para_k = _unit_rows(dur_k + 0.22 * rng.normal(size=(n_dur, key_dim)))
        trans_k = _unit_rows(rng.normal(size=(max(n_trans, 1), key_dim)))
        trans_v = _unit_rows(rng.normal(size=(max(n_trans, 1), val_dim)))

        # Build interleaved chronological event stream (durable + transient) so causal allocator sees ONLY past!
        events: list[tuple[str, int]] = []
        total_e = n_dur + n_trans
        d_i, t_i = 0, 0
        for step in range(total_e):
            if d_i < n_dur and (t_i >= n_trans or (step * n_dur) <= (d_i * total_e)):
                events.append(("durable", d_i))
                d_i += 1
            else:
                events.append(("transient", t_i))
                t_i += 1

        ctrl_meta = 24 if pol == "causal_online_allocator" else 0
        mig_log = 0
        migrations = 0
        prec_fallbacks = 0
        # Reserve 8 B outer magic + 8 B plastic header + ctrl_meta + migration log
        if pol == "plastic_only_8192":
            cache = None
            plast_fmt = "fp32"
            plast_rows = (8192 - 16) // (val_dim * 4)  # 127 rows FP32
        elif pol == "cache_only_8192":
            cache = _build_cache(8192 - 8)
            plast_fmt = "fp32"
            plast_rows = 0
        elif pol == "fixed_hybrid_4096_4096":
            cache = _build_cache(4096)
            plast_fmt = "fp32"
            plast_rows = (8192 - 4096 - 16) // (val_dim * 4)  # 63 rows FP32
        elif pol == "offline_oracle_upper_bound":
            # Knows exact workload upfront -> uses FP16/INT8 plastic when durable needs more slots!
            if n_trans == 0:
                cache = _build_cache(8192 - 8)
                plast_fmt, plast_rows = "fp32", 0
            elif n_dur >= 60:
                cache = _build_cache(6600)
                # INT8-row plastic fits 64 rows in just 1,288 B!
                plast_fmt, plast_rows = "int8_row", 64
            elif n_dur <= 18:
                cache = _build_cache(2048)
                plast_fmt, plast_rows = "fp16", 64
            else:
                cache = _build_cache(4400)
                plast_fmt, plast_rows = "fp16", 64
        else:
            # Causal online allocator: starts at balanced 3,500 B cache + 64-row FP32 plastic (4,096 B)
            # Observes ONLY past events & cache pressure; dynamically migrates plastic FP32 -> FP16 -> INT8_row
            # to free durable slots WITHOUT ever looking ahead!
            cache = _build_cache(3900)
            plast_fmt = "fp32"
            plast_rows = 64

        q_p, _ = np.linalg.qr(rng.normal(size=(max(key_dim, max(plast_rows, 1)), max(key_dim, max(plast_rows, 1)))))
        proj = q_p[:key_dim, :plast_rows] if plast_rows > 0 else None
        s_pl = np.zeros((plast_rows, val_dim), dtype=np.float64) if plast_rows > 0 else None

        def _pk(k64: np.ndarray) -> np.ndarray:
            assert proj is not None
            v_p = k64 @ proj
            return v_p / max(float(np.linalg.norm(v_p)), 1e-12)

        past_dur = 0
        past_trans = 0
        for ev_kind, idx in events:
            if ev_kind == "durable":
                past_dur += 1
                # Causal online migration trigger: strictly based on PAST cache saturation (`len >= capacity`)!
                if (
                    pol == "causal_online_allocator"
                    and cache is not None
                    and len(cache.records) >= cache.capacity
                    and plast_fmt in ("fp32", "fp16")
                ):
                    migrations += 1
                    prec_fallbacks += 1
                    mig_log += 8  # charge 8 B migration/fallback receipt!
                    new_fmt = "fp16" if plast_fmt == "fp32" else "int8_row"
                    # Quantize & decode existing plastic state into lower precision (precision fallback!)
                    if s_pl is not None:
                        s_pl = decode_state_storage(encode_state_storage(s_pl, new_fmt))
                    plast_fmt = new_fmt
                    p_bytes = encode_state_storage(s_pl, plast_fmt).stored_bytes if s_pl is not None else 0
                    new_dur_budget = 8192 - 8 - p_bytes - ctrl_meta - mig_log
                    new_cache = _build_cache(new_dur_budget)
                    assert new_cache is not None
                    # Migrate existing verified records into enlarged durable cache!
                    for rid in cache.order:
                        rec = cache.records[rid]
                        kr_d = rec.key_q.astype(np.float64) * rec.key_scale
                        vr_d = rec.val_q.astype(np.float64) * rec.val_scale
                        new_cache.promote(
                            rid,
                            kr_d,
                            vr_d,
                            proposer_id="se17_mig",
                            verifier_id="se15_independent_verifier",
                            valid_proof=True,
                        )
                    cache = new_cache

                if cache is not None:
                    cache.promote(
                        idx,
                        dur_k[idx],
                        dur_v[idx],
                        proposer_id="se17_d",
                        verifier_id="se15_independent_verifier",
                        valid_proof=True,
                    )
                if s_pl is not None:
                    s_pl, _, _ = norm_corrected_retention_np(
                        s_pl, _pk(dur_k[idx]), dur_v[idx], alpha=0.995, gamma=0.5, tau=0.5
                    )
                    if plast_fmt != "fp32":
                        s_pl = decode_state_storage(encode_state_storage(s_pl, plast_fmt))
            else:
                past_trans += 1
                if s_pl is not None:
                    s_pl, _, _ = norm_corrected_retention_np(
                        s_pl, _pk(trans_k[idx]), trans_v[idx], alpha=0.99, gamma=0.4, tau=0.5
                    )
                    if plast_fmt != "fp32":
                        s_pl = decode_state_storage(encode_state_storage(s_pl, plast_fmt))

            # Genuine serialization & hard 8 KiB byte-budget assertion AFTER EVERY TRANSITION!
            blob = _serialize_combined_8kib_state(
                cache,
                s_pl,
                plast_fmt,
                aux_index_per_slot=aux_idx,
                ctrl_meta_bytes=ctrl_meta,
                migration_log_bytes=mig_log,
            )
            transitions_checked += 1
            max_wire_bytes_seen = max(max_wire_bytes_seen, len(blob))

        # Evaluate durable paraphrase recall & transient recall SEPARATELY!
        def _read_dur(k64: np.ndarray) -> np.ndarray | None:
            if cache is not None:
                rv, _, _ = cache.read_nearest(k64, min_cos=0.55)
                if rv is not None:
                    return rv
            if s_pl is not None:
                return _pk(k64) @ s_pl
            return None

        dur_hits = sum(
            int((pv := _read_dur(para_k[i])) is not None and int(np.argmax(dur_v @ pv)) == i) for i in range(n_dur)
        )
        if n_trans > 0:
            ne = min(8, n_trans)
            tr_hits = sum(
                int(
                    s_pl is not None
                    and int(np.argmax(trans_v[-ne:] @ (_pk(trans_k[n_trans - ne + i]) @ s_pl))) == i
                )
                for i in range(ne)
            )
            tr_rec = tr_hits / ne
        else:
            tr_rec = float("nan")  # Exclude vacuous T=0 from transient-only mean!

        return {
            "durable_recall": dur_hits / n_dur,
            "transient_recall": tr_rec,
            "final_wire_bytes": float(len(blob)),
            "migrations": float(migrations),
            "precision_fallbacks": float(prec_fallbacks),
            "cache_evictions": float(cache.evictions if cache is not None else 0),
        }

    by_policy: dict[str, Any] = {}
    for pol in policies:
        wk_res: dict[str, Any] = {}
        dur_all: list[float] = []
        tr_all: list[float] = []
        for wname, nd, nt in workloads:
            rows = [_run_policy(pol, s, nd, nt) for s in confirm_seeds]
            d_m = float(np.mean([r["durable_recall"] for r in rows]))
            t_vals = [r["transient_recall"] for r in rows if not math.isnan(r["transient_recall"])]
            t_m = float(np.mean(t_vals)) if t_vals else None
            dur_all.append(d_m)
            if t_m is not None:
                tr_all.append(t_m)
            wk_res[wname] = {
                "durable_recall": round(d_m, 4),
                "transient_recall": round(t_m, 4) if t_m is not None else None,
                "final_wire_bytes_max": int(max(r["final_wire_bytes"] for r in rows)),
                "migrations_mean": round(float(np.mean([r["migrations"] for r in rows])), 2),
                "precision_fallbacks_mean": round(float(np.mean([r["precision_fallbacks"] for r in rows])), 2),
                "cache_evictions_mean": round(float(np.mean([r["cache_evictions"] for r in rows])), 2),
            }
        by_policy[pol] = {
            "mean_durable_recall": round(float(np.mean(dur_all)), 4),
            "mean_transient_recall_active_workloads": round(float(np.mean(tr_all)), 4),
            "by_workload": wk_res,
        }

    # Explicit 2D Pareto frontier computation on (mean_durable_recall, mean_transient_recall_active_workloads)
    pts = {
        p: (by_policy[p]["mean_durable_recall"], by_policy[p]["mean_transient_recall_active_workloads"])
        for p in policies
    }
    pareto = []
    for p, (dp, tp) in pts.items():
        dominated = any(
            (dq >= dp and tq >= tp) and (dq > dp or tq > tp) for q, (dq, tq) in pts.items() if q != p
        )
        if not dominated:
            pareto.append(p)

    return {
        "hard_byte_budget": 8192,
        "total_transitions_serialized_and_checked": transitions_checked,
        "max_wire_bytes_observed": max_wire_bytes_seen,
        "all_transitions_within_8192_bytes": max_wire_bytes_seen <= 8192,
        "causal_online_uses_past_events_only": True,
        "pareto_frontier_policies": pareto,
        "confirmation_by_policy": by_policy,
    }


# ---------------------------------------------------------------------------
# Stage E: Expanded Whitened Retrieval Qualification (96 Entities)
# ---------------------------------------------------------------------------


def _binary_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    wins = sum(float(np.sum(p > neg) + 0.5 * np.sum(p == neg)) for p in pos)
    return wins / max(len(pos) * len(neg), 1)


def _eval_retrieval_matrix(
    ef_tr: np.ndarray,
    eq_tr: np.ndarray,
    y_tr: np.ndarray,
    ef_co: np.ndarray,
    eq_co: np.ndarray,
    y_co: np.ndarray,
    tpl_co: np.ndarray,
) -> dict[str, Any]:
    """Compute entity retrieval MRR/R@1/R@3, hard near-neighbor negative gap, and unseen-instance class acc."""
    sim = eq_co @ ef_co.T  # [32, 32]
    n_c = len(y_co)
    diag = np.diag(sim)
    off = sim[~np.eye(n_c, dtype=bool)]
    # Near-neighbor hard negatives: same domain class, DIFFERENT entity!
    hard_mask = (y_co[:, None] == y_co[None, :]) & (~np.eye(n_c, dtype=bool))
    same_tpl_mask = (tpl_co[:, None] == tpl_co[None, :]) & (~np.eye(n_c, dtype=bool))
    hard_neg = sim[hard_mask]
    tpl_neg = sim[same_tpl_mask]

    ranks = [int(np.where(np.argsort(-sim[i]) == i)[0][0]) + 1 for i in range(n_c)]
    # Train-only unseen-instance class inference (nearest class centroid, ZERO confirm facts in memory)
    centroids = np.zeros((8, ef_tr.shape[1]), dtype=np.float64)
    for c in range(8):
        mc = y_tr == c
        centroids[c] = np.vstack([ef_tr[mc], eq_tr[mc]]).mean(axis=0)
    centroids = _unit_rows(centroids)
    unseen_acc = float(np.mean(np.argmax(eq_co @ centroids.T, axis=1) == y_co))

    return {
        "matched_cos_mean": round(float(diag.mean()), 4),
        "all_neg_cos_mean": round(float(off.mean()), 4),
        "hard_same_class_neg_cos_mean": round(float(hard_neg.mean()), 4),
        "same_template_neg_cos_mean": round(float(tpl_neg.mean()), 4),
        "hard_negative_gap": round(float(diag.mean() - hard_neg.mean()), 4),
        "pair_auroc_all_neg": round(_binary_auroc(diag, off), 4),
        "pair_auroc_hard_neg": round(_binary_auroc(diag, hard_neg), 4),
        "entity_mrr": round(float(np.mean([1.0 / r for r in ranks])), 4),
        "entity_r1": round(float(np.mean([r == 1 for r in ranks])), 4),
        "entity_r3": round(float(np.mean([r <= 3 for r in ranks])), 4),
        "train_only_unseen_class_acc": round(unseen_acc, 4),
    }


def run_stage_e_whitened_retrieval(
    cache_96: dict[str, np.ndarray],
    meta_96: dict[str, Any],
) -> dict[str, Any]:
    """Qualify frozen SE16 shrinkage-whitening (lam=0.05) on expanded 96-entity panel:
    full 2048-d, compressed 16/32/64/128-d, packed INT8 matched-byte & equal-capacity caches,
    lexical surface baseline, entity-ID lookup, hard negatives, and train-only class inference."""
    f_all = cache_96["fact_hidden_p2"].astype(np.float64)
    q_all = cache_96["query_hidden_p2"].astype(np.float64)
    y_all = cache_96["class_ids"]
    sp_all = cache_96["split_ids"]
    tpl_all = cache_96["fact_template_ids"]

    tr = sp_all == 0
    co = sp_all == 2
    f_tr, q_tr, y_tr = f_all[tr], q_all[tr], y_all[tr]
    f_co, q_co, y_co, tpl_co = f_all[co], q_all[co], y_all[co], tpl_all[co]
    n_co = len(y_co)  # 32 confirmation entities

    # 1) Lexical surface token-overlap baseline (Jaccard similarity on lowercased word tokens!)
    f_txts = [meta_96["fact_texts"][i] for i in range(len(sp_all)) if co[i]]
    q_txts = [meta_96["query_texts"][i] for i in range(len(sp_all)) if co[i]]
    f_sets = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in f_txts]
    q_sets = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in q_txts]
    lex_sim = np.zeros((n_co, n_co), dtype=np.float64)
    for i in range(n_co):
        for j in range(n_co):
            lex_sim[i, j] = len(q_sets[i] & f_sets[j]) / max(len(q_sets[i] | f_sets[j]), 1)
    lex_ranks = [int(np.where(np.argsort(-lex_sim[i]) == i)[0][0]) + 1 for i in range(n_co)]
    lex_cls_acc = float(np.mean([y_co[int(np.argmax(lex_sim[i]))] == y_co[i] for i in range(n_co)]))
    lexical_baseline = {
        "entity_mrr": round(float(np.mean([1.0 / r for r in lex_ranks])), 4),
        "entity_r1": round(float(np.mean([r == 1 for r in lex_ranks])), 4),
        "entity_r3": round(float(np.mean([r <= 3 for r in lex_ranks])), 4),
        "matched_jaccard_mean": round(float(np.diag(lex_sim).mean()), 4),
        "mismatched_jaccard_mean": round(float(lex_sim[~np.eye(n_co, dtype=bool)].mean()), 4),
        "lookup_class_acc": round(lex_cls_acc, 4),
    }

    # 2) Frozen SE16 shrinkage whitening (lambda = 0.05, fitted STRICTLY on 32-pair train split!)
    lam = 0.05
    x_tr_all = np.vstack([f_tr, q_tr])  # [64, 2048]
    mu_tr = x_tr_all.mean(axis=0, keepdims=True)
    xc_tr = x_tr_all - mu_tr
    _, s_vals, vt_w = np.linalg.svd(xc_tr, full_matrices=False)
    eig = (s_vals**2) / max(len(xc_tr) - 1, 1)
    inv_sqrt_diff = 1.0 / np.sqrt(eig + lam) - 1.0 / math.sqrt(lam)

    def _whiten(x: np.ndarray) -> np.ndarray:
        xc = x - mu_tr
        out = (xc / math.sqrt(lam)) + ((xc @ vt_w.T) * inv_sqrt_diff[None, :]) @ vt_w
        return _unit_rows(out)

    wf_tr, wq_tr = _whiten(f_tr), _whiten(q_tr)
    wf_co, wq_co = _whiten(f_co), _whiten(q_co)

    raw_2048 = _eval_retrieval_matrix(
        _unit_rows(f_tr), _unit_rows(q_tr), y_tr, _unit_rows(f_co), _unit_rows(q_co), y_co, tpl_co
    )
    whitened_2048 = _eval_retrieval_matrix(wf_tr, wq_tr, y_tr, wf_co, wq_co, y_co, tpl_co)

    # 3) Dimensional compression sweep (16, 32, 64, 128) via train-only SVD + orthogonal completion
    #    Separately measure: (a) float compressed retrieval, (b) packed INT8 matched-byte (4096 B),
    #    (c) packed INT8 equal-capacity (exact 32 slots)!
    w_tr_stack = np.vstack([wf_tr, wq_tr])  # [64, 2048] -> up to 64 train PCs + deterministic ortho basis for 128-d
    _, _, vt_c = np.linalg.svd(w_tr_stack, full_matrices=False)  # [64, 2048]
    rng_b = np.random.default_rng(1740)
    extra_b = rng_b.normal(size=(64, 2048))
    extra_b -= (extra_b @ vt_c.T) @ vt_c
    q_ex, _ = np.linalg.qr(extra_b.T)
    basis_128 = np.vstack([vt_c, q_ex[:, :64].T])  # [128, 2048] orthonormal, train-only!

    dim_sweep: dict[str, Any] = {}
    val_dim_cls = 8
    v_co_oh = np.eye(val_dim_cls)[y_co]
    for dim in (16, 32, 64, 128):
        p_mat = basis_128[:dim].T  # [2048, dim]
        cf_tr, cq_tr = _unit_rows(wf_tr @ p_mat), _unit_rows(wq_tr @ p_mat)
        cf_co, cq_co = _unit_rows(wf_co @ p_mat), _unit_rows(wq_co @ p_mat)

        # (a) Float compressed retrieval
        float_m = _eval_retrieval_matrix(cf_tr, cq_tr, y_tr, cf_co, cq_co, y_co, tpl_co)

        # (b) Packed INT8 cache — MATCHED BYTE BUDGET (4,096 B) -> capacity shrinks as dim grows!
        c_byte = PackedINT8DurableCache(byte_budget=4096, key_dim=dim, val_dim=val_dim_cls)
        for i in range(n_co):
            c_byte.promote(
                i, cf_co[i], v_co_oh[i], proposer_id="se17_e", verifier_id="se15_independent_verifier", valid_proof=True
            )
        b_ent_hits, b_cls_hits = 0, 0
        for i in range(n_co):
            rv, _, rid = c_byte.read_nearest(cq_co[i], min_cos=-1.0)
            b_ent_hits += int(rid == i)
            b_cls_hits += int(rv is not None and int(np.argmax(rv)) == int(y_co[i]))

        # (c) Packed INT8 cache — EQUAL CAPACITY CONTROL (exact 32 slots!)
        eq_budget = PackedINT8DurableCache.HEADER_BYTES + n_co * (
            PackedINT8DurableCache.SLOT_HDR_BYTES + dim + val_dim_cls
        )
        c_cap = PackedINT8DurableCache(byte_budget=eq_budget, key_dim=dim, val_dim=val_dim_cls)
        for i in range(n_co):
            c_cap.promote(
                i, cf_co[i], v_co_oh[i], proposer_id="se17_e", verifier_id="se15_independent_verifier", valid_proof=True
            )
        cap_ent_hits, cap_cls_hits = 0, 0
        for i in range(n_co):
            rv, _, rid = c_cap.read_nearest(cq_co[i], min_cos=-1.0)
            cap_ent_hits += int(rid == i)
            cap_cls_hits += int(rv is not None and int(np.argmax(rv)) == int(y_co[i]))

        dim_sweep[str(dim)] = {
            "dim": dim,
            "float_compressed_retrieval": float_m,
            "packed_int8_matched_4096B": {
                "capacity_slots": c_byte.capacity,
                "evictions": c_byte.evictions,
                "packed_wire_bytes": len(c_byte.to_packed_bytes()),
                "entity_id_r1": round(b_ent_hits / n_co, 4),
                "class_acc": round(b_cls_hits / n_co, 4),
            },
            "packed_int8_equal_capacity_32slots": {
                "capacity_slots": c_cap.capacity,
                "evictions": c_cap.evictions,
                "packed_wire_bytes": len(c_cap.to_packed_bytes()),
                "entity_id_r1": round(cap_ent_hits / n_co, 4),
                "class_acc": round(cap_cls_hits / n_co, 4),
            },
        }

    return {
        "checkpoint_id": meta_96["checkpoint_id"],
        "checkpoint_sha256": meta_96["checkpoint_sha256"],
        "post_100m_local_checkpoint_present": False,
        "native_adaptive_depth_status": "HELD_NOT_RERUN_ON_UNCHANGED_100M_CHECKPOINT",
        "panel_summary": {
            "total_disjoint_entities": 96,
            "train_pairs": 32,
            "calibration_pairs": 32,
            "confirmation_pairs": 32,
            "classes": 8,
            "frozen_whitening_lambda": lam,
        },
        "lexical_surface_baseline": lexical_baseline,
        "raw_2048d_cosine": raw_2048,
        "full_2048d_whitened": whitened_2048,
        "dimension_compression_sweep": dim_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sem96-npz", type=Path, required=True)
    parser.add_argument("--sem96-meta", type=Path, required=True)
    parser.add_argument("--confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=200)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    confirm_seeds, confirm_custody = _load_confirm_seeds(args.confirm_seeds_file)
    stage_wall: dict[str, float] = {}

    print("[Stage A] Validating norm-corrected residual retention for non-unit keys...", flush=True)
    t0 = time.perf_counter()
    stage_a = {
        "schema": "se17.stage_a_norm_corrected.v1",
        "git_head": _git_head(),
        "frozen_protocol": FROZEN_PROTOCOL,
        **validate_stage_a_norm_corrected(),
    }
    stage_wall["stage_a_s"] = round(time.perf_counter() - t0, 3)

    print("[Stage B] Running exact dyadic precision probe & H=1024/8192/65536 propagation...", flush=True)
    t0 = time.perf_counter()
    stage_b = se17_precision_probe.run_precision_probe(seed=1702)
    stage_b["git_head"] = _git_head()
    stage_b["probe_source_sha256"] = sha256_file(REPO_ROOT / "experiments" / "se17_native" / "se17_precision_probe.py")
    stage_wall["stage_b_s"] = round(time.perf_counter() - t0, 3)

    print("[Stage C] Running 6-gate evidence-conditioned bounded writes (200 AdamW steps)...", flush=True)
    t0 = time.perf_counter()
    stage_c = {
        "schema": "se17.stage_c_bounded_writes.v1",
        "git_head": _git_head(),
        "confirmation_custody": confirm_custody,
        **run_stage_c_bounded_writes(DEV_SEEDS, confirm_seeds, train_steps=args.train_steps),
    }
    stage_wall["stage_c_s"] = round(time.perf_counter() - t0, 3)

    print("[Stage D] Running actual fixed-byte 8 KiB serialized memory & causal allocator...", flush=True)
    t0 = time.perf_counter()
    stage_d = {
        "schema": "se17.stage_d_fixed_byte_memory.v1",
        "git_head": _git_head(),
        "confirmation_custody": confirm_custody,
        **run_stage_d_fixed_byte_memory(confirm_seeds),
    }
    stage_wall["stage_d_s"] = round(time.perf_counter() - t0, 3)

    print("[Stage E] Qualifying frozen shrinkage-whitening on expanded 96-entity Aleph panel...", flush=True)
    t0 = time.perf_counter()
    meta_96 = json.loads(args.sem96_meta.read_text(encoding="utf-8"))
    with np.load(args.sem96_npz, allow_pickle=False) as zf:
        c96 = {k: zf[k].copy() for k in zf.files}
    stage_e = {
        "schema": "se17.stage_e_whitened_retrieval.v1",
        "git_head": _git_head(),
        **run_stage_e_whitened_retrieval(c96, meta_96),
    }
    stage_wall["stage_e_s"] = round(time.perf_counter() - t0, 3)

    total_wall = round(time.perf_counter() - t_start, 3)
    camp_mem = memory_usage_mib()
    rss_by_proc = {
        "se17_expanded_96_extraction": float(meta_96["memory_mib"]["peak_rss_mib"]),
        "se17_campaign_and_precision_probe": float(camp_mem["peak_rss_mib"]),
    }

    resource_payload = {
        "schema": "se17.resource_receipts.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "compute_policy": {
            "device": "cpu_only",
            "threads_configured": args.threads,
            "paid_inference_calls": 0,
            "remote_downloads": 0,
            "backbone_weights_frozen": True,
            "native_kv_runtime_frozen": True,
            "native_adaptive_depth_promoted": False,
            "ram_cap_gib": 1.5,
        },
        "host_summary": {
            "os": platform.system(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "logical_cpus": os.cpu_count(),
        },
        "peak_rss_mib_by_process": rss_by_proc,
        "within_1_5_gib_rss_cap": max(rss_by_proc.values()) < 1536.0,
        "total_campaign_wall_seconds": total_wall,
        "stage_wall_seconds": stage_wall,
        "dev_seeds": DEV_SEEDS,
        "confirmation_custody": confirm_custody,
        "source_sha256": {
            rel: sha256_file(REPO_ROOT / rel)
            for rel in (
                "src/datagoblin/research/se17_precision_memory.py",
                "experiments/se17_native/se17_precision_probe.py",
                "experiments/se17_native/extract_se17_expanded_sem.py",
                "experiments/se17_native/run_se17_campaign.py",
                "experiments/se17_native/audit_se17_receipts.py",
            )
            if (REPO_ROOT / rel).exists()
        },
    }

    for fname, obj in (
        ("SE17_STAGE_A_NORM_CORRECTED.json", stage_a),
        ("SE17_PRECISION_PROBE_RECEIPT.json", stage_b),
        ("SE17_STAGE_C_BOUNDED_WRITES.json", stage_c),
        ("SE17_STAGE_D_FIXED_BYTE_MEMORY.json", stage_d),
        ("SE17_STAGE_E_WHITENED_RETRIEVAL.json", stage_e),
        ("SE17_RESOURCE_RECEIPTS.json", resource_payload),
    ):
        (args.out_dir / fname).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[SE17 DONE] wall={total_wall}s | max_rss={max(rss_by_proc.values())} MiB | "
        f"stage_a_ok={stage_a['all_exact_cases_passed']} | "
        f"stage_d_8kib={stage_d['all_transitions_within_8192_bytes']} | "
        f"pareto={stage_d['pareto_frontier_policies']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
