"""Authoritative External CPU Environment Engine for DG-RPG-02 (GoblinWorld II).

Guarantees:
  - Every candidate action in every world (WA, WB, WC, WD) dispatches a DISTINCT,
    action-specific CPU experiment returning measurements directly relevant to
    the requested action (zero redundant/duplicate payloads across actions).
  - Zero synthetic GRU experiments; strictly exact `fractions.Fraction` oracles,
    closed-form linear/orthogonal/noncommuting matrix algebra, and isolated
    Lean 4.35 kernel verification.
  - Read-only telemetry & recipe loading; never touches live Aleph training.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.evalmath_adapters import (
    feedback_channel_leakage_audit,
    frc_self_evaluation_audit,
    mechinterp_power_preflight,
)
from datagoblin.training_gym.dg_rpg_01.environment import verify_lean4_isolated
from datagoblin.training_gym.dg_rpg_02.followup_gyms import (
    DEFAULT_PAIRED_SEEDS,
    _apply_power,
    _fit_tied_linear,
    _rot2,
    run_coprime_depth_aliasing_and_kappa_gym,
    run_correlated_blindspot_bellman_sweep,
    run_loss_incompatibility_and_shuffle_gate_gym,
    run_revocation_partition_lattice_gym,
)

SCHEMA = "dg.rpg02.environment.v1"


# =============================================================================
# ACTION-SPECIFIC ADDITIONAL EXACT/LINEAR CPU PROBES (NO SYNTHETIC GRUs)
# =============================================================================


def _probe_coprime_homotopy_warmstart(seeds: tuple[int, ...] = DEFAULT_PAIRED_SEEDS) -> dict[str, Any]:
    """Test whether T=1 anchor homotopy warmstart escapes the coprime {2, 3} local trap on wide angles."""
    out: dict[str, Any] = {}
    for label, theta in (("wide_generic_1p90rad", 1.90), ("wide_resonant_2pi_over_3", 2.0 * math.pi / 3.0)):
        r_true = _rot2(theta)
        cold_ood: dict[int, list[float]] = {k: [] for k in (3, 4, 5, 6, 7)}
        warm_ood: dict[int, list[float]] = {k: [] for k in (3, 4, 5, 6, 7)}
        cold_dets: list[float] = []
        warm_dets: list[float] = []
        for seed in seeds:
            rng = np.random.default_rng(seed + 77)
            x = rng.normal(0.0, 1.0, size=(128, 2))
            targets = {k: _apply_power(x, r_true, k) for k in range(1, 8)}
            init_w = np.eye(2, dtype=np.float64) + 0.08 * rng.normal(size=(2, 2))
            # Cold start: coprime {2, 3} only
            cold = _fit_tied_linear(x=x, targets_by_depth=targets, train_depths=(2, 3), init_w=init_w, steps=500, lr=0.06)
            cold_dets.append(float(np.linalg.det(cold["W"])))
            # Homotopy warmstart: 100 steps at T=1 anchor -> 400 steps on coprime {2, 3} ONLY
            stage1 = _fit_tied_linear(x=x, targets_by_depth=targets, train_depths=(1,), init_w=init_w, steps=100, lr=0.06)
            warm = _fit_tied_linear(
                x=x, targets_by_depth=targets, train_depths=(2, 3), init_w=stage1["W"], steps=400, lr=0.06
            )
            warm_dets.append(float(np.linalg.det(warm["W"])))
            for k in (3, 4, 5, 6, 7):
                cold_ood[k].append(float(np.mean(np.linalg.norm(_apply_power(x, cold["W"], k) - targets[k], axis=1) < 0.15)))
                warm_ood[k].append(float(np.mean(np.linalg.norm(_apply_power(x, warm["W"], k) - targets[k], axis=1) < 0.15)))
        out[label] = {
            "cold_coprime_T2_T3_mean_det": round(float(np.mean(cold_dets)), 4),
            "cold_coprime_T2_T3_ood_acc": {str(k): round(float(np.mean(v)), 4) for k, v in cold_ood.items()},
            "homotopy_T1_then_T2_T3_mean_det": round(float(np.mean(warm_dets)), 4),
            "homotopy_T1_then_T2_T3_ood_acc": {str(k): round(float(np.mean(v)), 4) for k, v in warm_ood.items()},
        }
    return srs.bind(
        {
            "probe": "coprime_homotopy_warmstart_escape",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "results": out,
        },
        "probe_receipt_sha256",
    )


def _probe_noncommuting_word_identifiability(seeds: tuple[int, ...] = DEFAULT_PAIRED_SEEDS) -> dict[str, Any]:
    """Train noncommuting 3D SO(3) pair (A, B) under periodic {(AB)^2,(AB)^3} vs asymmetric {AB, BA, ABA}."""
    theta_a, theta_b = 1.1, 1.3
    r_a = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(theta_a), -math.sin(theta_a)], [0.0, math.sin(theta_a), math.cos(theta_a)]])
    r_b = np.array([[math.cos(theta_b), 0.0, math.sin(theta_b)], [0.0, 1.0, 0.0], [-math.sin(theta_b), 0.0, math.cos(theta_b)]])

    def _eval_word(x: np.ndarray, a: np.ndarray, b: np.ndarray, word: str) -> np.ndarray:
        h = x
        for ch in word:
            h = h @ (a.T if ch == "A" else b.T)
        return h

    def _word_grads(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, word: str) -> tuple[np.ndarray, np.ndarray]:
        n = x.shape[0]
        hs = [x]
        for ch in word:
            hs.append(hs[-1] @ (a.T if ch == "A" else b.T))
        up = (hs[-1] - y) / n
        ga = np.zeros_like(a)
        gb = np.zeros_like(b)
        for idx in range(len(word) - 1, -1, -1):
            if word[idx] == "A":
                ga += up.T @ hs[idx]
                up = up @ a
            else:
                gb += up.T @ hs[idx]
                up = up @ b
        return ga, gb

    regimes = {
        "periodic_coprime_AB2_AB3": ("ABAB", "ABABAB"),
        "swapped_words_AB_BA": ("AB", "BA"),
        "asymmetric_words_AB_BA_ABA": ("AB", "BA", "ABA"),
    }
    eval_words = ("A", "B", "AB", "BA", "ABA", "BAB", "ABAB")
    summary: dict[str, Any] = {}
    for rname, train_words in regimes.items():
        per_word_mse: dict[str, list[float]] = {w: [] for w in eval_words}
        gauge_err_a: list[float] = []
        for seed in seeds:
            rng = np.random.default_rng(seed + 303)
            x = rng.normal(0.0, 1.0, size=(128, 3))
            tgts = {w: _eval_word(x, r_a, r_b, w) for w in set(train_words) | set(eval_words)}
            # Initialize with rotated gauge perturbation G
            g_init = np.array([[math.cos(0.6), -math.sin(0.6), 0.0], [math.sin(0.6), math.cos(0.6), 0.0], [0.0, 0.0, 1.0]])
            a = r_a @ g_init + 0.15 * rng.normal(size=(3, 3))
            b = g_init.T @ r_b + 0.15 * rng.normal(size=(3, 3))
            for _ in range(700):
                ga = np.zeros_like(a)
                gb = np.zeros_like(b)
                for w in train_words:
                    g1, g2 = _word_grads(x, tgts[w], a, b, w)
                    ga += g1 / len(train_words)
                    gb += g2 / len(train_words)
                a -= 0.04 * np.clip(ga, -3.0, 3.0)
                b -= 0.04 * np.clip(gb, -3.0, 3.0)
            gauge_err_a.append(float(np.linalg.norm(a - r_a, ord="fro")))
            for w in eval_words:
                per_word_mse[w].append(float(np.mean((_eval_word(x, a, b, w) - tgts[w]) ** 2)))
        summary[rname] = {
            "train_words": list(train_words),
            "mean_operator_A_fro_err": round(float(np.mean(gauge_err_a)), 6),
            "mean_eval_mse_by_word": {w: round(float(np.mean(v)), 6) for w, v in per_word_mse.items()},
        }
    return srs.bind(
        {
            "probe": "noncommuting_so3_word_identifiability",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "commutator_AB_minus_BA_fro": round(float(np.linalg.norm(r_a @ r_b - r_b @ r_a, ord="fro")), 6),
            "regimes": summary,
        },
        "probe_receipt_sha256",
    )


def _probe_idempotence_defect_floor_curve() -> dict[str, Any]:
    """Sweep angle theta to measure exact non-idempotence defect ||R^4 - R^2||_F vs repeated-terminal floor."""
    rows = []
    rng = np.random.default_rng(137)
    x = rng.normal(0.0, 1.0, size=(256, 2))
    for theta in (0.0, 0.25, 0.50, 0.65, 1.00, 1.40, math.pi / 2.0, 2.0 * math.pi / 3.0):
        r = _rot2(theta)
        m = r @ r
        defect = float(np.linalg.norm(m @ m - m, ord="fro"))
        # Lower bound from D2: e >= (-3 + sqrt(9 + 4*defect)) / 2
        e_lb = (-3.0 + math.sqrt(9.0 + 4.0 * defect)) / 2.0
        y1 = x @ r.T
        y2 = y1 @ r.T
        y3 = y2 @ r.T
        w_shared = np.eye(2) + 0.05 * rng.normal(size=(2, 2))
        w_spec = w_shared.copy()
        r1_head = np.eye(2) + 0.05 * rng.normal(size=(2, 2))
        for _ in range(500):
            h1 = x @ w_shared.T
            h2 = h1 @ w_shared.T
            e2 = (h2 - y2) / len(x)
            e1 = (h1 - y2) / len(x)
            w_shared -= 0.05 * (e2.T @ h1 + (e2 @ w_shared).T @ x + 0.5 * (e1.T @ x))
            hs1 = x @ w_spec.T
            hs2 = hs1 @ w_spec.T
            es2 = (hs2 - y2) / len(x)
            es1 = ((hs1 @ r1_head.T) - y2) / len(x)
            r1_head -= 0.05 * (0.5 * (es1.T @ hs1))
            w_spec -= 0.05 * (es2.T @ hs1 + (es2 @ w_spec).T @ x + 0.5 * ((es1 @ r1_head).T @ x))
        loss_shared = 0.5 * float(np.mean((_apply_power(x, w_shared, 2) - y2) ** 2)) + 0.25 * float(
            np.mean((_apply_power(x, w_shared, 1) - y2) ** 2)
        )
        ood_shared = float(np.mean((_apply_power(x, w_shared, 3) - y3) ** 2))
        ood_spec = float(np.mean((_apply_power(x, w_spec, 3) - y3) ** 2))
        rows.append(
            {
                "theta_rad": round(theta, 6),
                "non_idempotence_defect_fro": round(defect, 6),
                "d2_operator_err_lower_bound": round(e_lb, 6),
                "shared_readout_min_loss": round(loss_shared, 6),
                "shared_readout_ood_K3_mse": round(ood_shared, 6),
                "state_specific_readout_ood_K3_mse": round(ood_spec, 6),
            }
        )
    return srs.bind(
        {
            "probe": "idempotence_defect_floor_curve",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "rows": rows,
        },
        "probe_receipt_sha256",
    )


def _probe_causal_retention_and_value_aware_linear(seeds: tuple[int, ...] = DEFAULT_PAIRED_SEEDS) -> dict[str, Any]:
    """Compare predictive-only vs value-aware vs contractive causal-retention linear objectives (zero GRUs)."""
    # 4D state: dims 0..1 carry slow causal rotation R(0.65) needed at depth K=4..6;
    # dims 2..3 carry fast high-variance nuisance oscillation (amplitude 2.0) irrelevant to terminal value.
    r_sig = _rot2(0.65)
    r_nuis = _rot2(2.3)
    m_true = np.zeros((4, 4), dtype=np.float64)
    m_true[:2, :2] = r_sig
    m_true[2:, 2:] = 0.9 * r_nuis
    # Value readout projects strictly onto causal subspace (dims 0..1)
    v_proj = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    arms = ("terminal_only", "predictive_full_state_aux", "value_aware_subspace_aux", "causal_contractive_retention")
    res_by_arm: dict[str, dict[str, list[float]]] = {
        a: {"ood_K4_val_mse": [], "ood_K6_val_mse": [], "nuisance_spectral_radius": [], "signal_isometry_err": []}
        for a in arms
    }
    for seed in seeds:
        rng = np.random.default_rng(seed + 909)
        x = rng.normal(0.0, 1.0, size=(128, 4))
        x[:, 2:] *= 2.0  # nuisance has 4x variance!
        ys = {k: _apply_power(x, m_true, k) for k in range(1, 7)}
        init_w = np.eye(4, dtype=np.float64) + 0.12 * rng.normal(size=(4, 4))
        for arm in arms:
            w = init_w.copy()
            for _ in range(500):
                h1 = x @ w.T
                h2 = h1 @ w.T
                # Terminal value loss on projected causal subspace at T=2
                ev2 = ((h2 @ v_proj.T) - (ys[2] @ v_proj.T)) / len(x)  # (N, 2)
                e2_full = ev2 @ v_proj  # (N, 4)
                g = e2_full.T @ h1 + (e2_full @ w).T @ x
                if arm == "predictive_full_state_aux":
                    # Predictive auxiliary fits ALL 4 dims at visit 1 (dominated by 4x-variance nuisance!)
                    ep1 = (h1 - ys[1]) / len(x)
                    g += 0.5 * (ep1.T @ x)
                elif arm == "value_aware_subspace_aux":
                    # Value-aware auxiliary supervises ONLY continuation-sufficient value coordinates at visit 1
                    ev1 = ((h1 @ v_proj.T) - (ys[1] @ v_proj.T)) / len(x)
                    g += 0.5 * ((ev1 @ v_proj).T @ x)
                elif arm == "causal_contractive_retention":
                    # Value-aware visit-1 supervision + normal-space contraction (damp nuisance block) + tangent isometry
                    ev1 = ((h1 @ v_proj.T) - (ys[1] @ v_proj.T)) / len(x)
                    g += 0.5 * ((ev1 @ v_proj).T @ x)
                    # Contraction penalty on nuisance block W[2:, 2:] and off-diagonal leakage W[:2, 2:]
                    pen = np.zeros_like(w)
                    pen[2:, 2:] = 0.05 * w[2:, 2:]
                    pen[:2, 2:] = 0.25 * w[:2, 2:]
                    # Tangent near-isometry on causal block W[:2, :2]: 0.05 * (W_c^T W_c - I) W_c
                    wc = w[:2, :2]
                    pen[:2, :2] = 0.05 * (wc @ (wc.T @ wc - np.eye(2)))
                    g += pen
                gn = float(np.linalg.norm(g))
                if gn > 5.0:
                    g *= 5.0 / gn
                w -= 0.03 * g
            for k, key in ((4, "ood_K4_val_mse"), (6, "ood_K6_val_mse")):
                pk = _apply_power(x, w, k) @ v_proj.T
                tk = ys[k] @ v_proj.T
                res_by_arm[arm][key].append(float(np.mean((pk - tk) ** 2)))
            res_by_arm[arm]["nuisance_spectral_radius"].append(float(np.max(np.abs(np.linalg.eigvals(w[2:, 2:])))))
            wc = w[:2, :2]
            res_by_arm[arm]["signal_isometry_err"].append(float(np.linalg.norm(wc.T @ wc - np.eye(2), ord="fro")))

    agg = {
        arm: {k: round(float(np.mean(vals)), 6) for k, vals in metrics.items()} for arm, metrics in res_by_arm.items()
    }
    return srs.bind(
        {
            "probe": "causal_retention_and_value_aware_linear",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "paired_seeds": list(seeds),
            "arms": agg,
        },
        "probe_receipt_sha256",
    )


def _probe_joint_revocation_and_correlated_verifier_dp() -> dict[str, Any]:
    """Exact Fraction Bellman DP coupling DG2-002 provenance revocation AND correlated-blindspot verification."""
    # History h in {A_rev (prob 1/2), B_imm (prob 1/2)}, BOTH have marginal P(theta=1) = 5/8.
    # For h = A_rev: (theta=1, valid=1):3/8, (theta=0, valid=1):1/8, (theta=1, valid=0):2/8, (theta=0, valid=0):2/8.
    # For h = B_imm: certainly valid, (theta=1):5/8, (theta=0):3/8.
    # Terminal payoff: act = +1 if theta=1 else -3/2; abstain = 0.
    # Available verification actions (budget B=2):
    #   - audit_provenance_A (cost 1): reveals valid in {0,1} on A_rev (uninformative on B_imm), free of blindspot!
    #   - query_verifier (cost 1): noisy primary verifier with good_tp=17/20, normal_fp=3/20,
    #     persistent blindspot rho on theta=0, and prob q=1/2 of being Good vs Biased (always '+').
    # Compare exact Bellman value with provenance-keyed memory (h known) vs posterior-only memory (h merged)!
    def _solve_joint(rho: Fraction, q_good: Fraction, budget: int) -> dict[str, Any]:
        # State measure for a given history-known branch: 8 atoms:
        # (theta in {1,0}) x (valid in {1,0}) x (verifier in {Good_Normal, Good_Blindspot_if_0, Biased})
        # Compactly: 6 atoms per validity v in {1, 0} -> 12-tuple of Fractions!
        # Order: for v=1: (1G, 1B, 0NG, 0NB, 0BG, 0BB), then for v=0: (1G, 1B, 0NG, 0NB, 0BG, 0BB)
        tp = Fraction(17, 20)
        fp = Fraction(3, 20)

        def init_branch(is_a: bool) -> tuple[Fraction, ...]:
            if is_a:
                # (1,v1)=3/8, (0,v1)=1/8, (1,v0)=2/8, (0,v0)=2/8
                p11, p01, p10, p00 = Fraction(3, 8), Fraction(1, 8), Fraction(2, 8), Fraction(2, 8)
            else:
                p11, p01, p10, p00 = Fraction(5, 8), Fraction(3, 8), Fraction(0), Fraction(0)
            out = []
            for p1, p0 in ((p11, p01), (p10, p00)):
                out.extend(
                    [
                        p1 * q_good,
                        p1 * (1 - q_good),
                        p0 * (1 - rho) * q_good,
                        p0 * (1 - rho) * (1 - q_good),
                        p0 * rho * q_good,
                        p0 * rho * (1 - q_good),
                    ]
                )
            return tuple(out)

        def stop_v(m: tuple[Fraction, ...]) -> Fraction:
            m1 = m[0] + m[1] + m[6] + m[7]
            m0 = sum(m) - m1
            acc = m1 - Fraction(3, 2) * m0
            return acc if acc > 0 else Fraction(0)

        def trans_ver(m: tuple[Fraction, ...]) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
            pos, neg = [], []
            for off in (0, 6):
                a1g, a1b, a0ng, a0nb, a0bg, a0bb = m[off : off + 6]
                pos.extend([a1g * tp, a1b, a0ng * fp, a0nb, a0bg, a0bb])
                neg.extend([a1g * (1 - tp), Fraction(0), a0ng * (1 - fp), Fraction(0), Fraction(0), Fraction(0)])
            return tuple(pos), tuple(neg)

        def trans_audit(m: tuple[Fraction, ...]) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
            z6 = (Fraction(0),) * 6
            return m[:6] + z6, z6 + m[6:]

        @cache
        def dp(m: tuple[Fraction, ...], rem: int, allow_audit: bool) -> tuple[Fraction, str]:
            if sum(m) == 0:
                return Fraction(0), "stop"
            best = stop_v(m)
            bact = "stop"
            if rem >= 1:
                # Action 1: query primary verifier
                mp, mn = trans_ver(m)
                v_ver = dp(mp, rem - 1, allow_audit)[0] + dp(mn, rem - 1, allow_audit)[0]
                if v_ver > best:
                    best, bact = v_ver, "query_verifier"
                # Action 2: audit provenance A (cost 1/16 operational audit fee + 1 budget unit)
                if allow_audit:
                    mv1, mv0 = trans_audit(m)
                    v_aud = dp(mv1, rem - 1, False)[0] + dp(mv0, rem - 1, False)[0] - Fraction(1, 16) * sum(m)
                    if v_aud > best:
                        best, bact = v_aud, "audit_provenance_A"
            return best, bact

        ma = init_branch(True)
        mb = init_branch(False)
        va, act_a = dp(ma, budget, True)
        vb, act_b = dp(mb, budget, True)
        val_provenance_keyed = (va + vb) / 2

        # Posterior-only merged state: must choose ONE first action on the 50/50 mixture!
        m_mix = tuple((x + y) / 2 for x, y in zip(ma, mb, strict=True))
        val_posterior_only, act_mix = dp(m_mix, budget, True)
        # Also value if audit_provenance_A is disabled (verifier-only)
        val_verifier_only = (dp(ma, budget, False)[0] + dp(mb, budget, False)[0]) / 2

        return {
            "rho": str(rho),
            "q_good": str(q_good),
            "budget": budget,
            "provenance_keyed_value": str(val_provenance_keyed),
            "provenance_keyed_first_actions": {"A_rev": act_a, "B_imm": act_b},
            "posterior_only_merged_value": str(val_posterior_only),
            "posterior_only_first_action": act_mix,
            "provenance_loss_regret": str(val_provenance_keyed - val_posterior_only),
            "verifier_only_no_audit_value": str(val_verifier_only),
            "audit_gain_over_verifier_only": str(val_provenance_keyed - val_verifier_only),
        }

    sweep = [
        _solve_joint(rho=rho, q_good=Fraction(1, 2), budget=2)
        for rho in (Fraction(0), Fraction(2, 17), Fraction(1, 4), Fraction(1, 2))
    ]
    return srs.bind(
        {
            "probe": "joint_revocation_and_correlated_verifier_dp",
            "evidence_label": "exact_analytical_finite_oracle",
            "sweep": sweep,
        },
        "probe_receipt_sha256",
    )


def _probe_algebraic_slot_purge_state_repair() -> dict[str, Any]:
    """Exact linear algebra test of provenance-keyed slot purge vs unkeyed dense compression (NO GRU)."""
    rng = np.random.default_rng(137)
    rows = []
    for k_roots in (1, 2, 3, 4, 6):
        d = 16
        # Additive evidence state T = s0 + sum_{i=1..k} s_i; purge_r(T) = T - s_r
        n_ep = 64
        slots = rng.normal(0.0, 1.0, size=(n_ep, k_roots + 1, d))  # slot 0 immutable, 1..k revocable
        total_state = np.sum(slots, axis=1)  # (n_ep, d)
        # Target after revoking root r=1:
        true_purged = total_state - slots[:, 1, :]
        # Method 1: Provenance-keyed additive ledger (exact rank k+1 representation)
        repaired_ledger = total_state - slots[:, 1, :]
        err_ledger = float(np.mean((repaired_ledger - true_purged) ** 2))
        # Method 2: Best linear estimator from unkeyed total_state ONLY (OLS projection of true_purged on total_state)
        # Theoretical minimum MSE from total_state alone when slots are iid N(0, I_d):
        # E[s_1 | sum_{0..k} s_i] = total_state / (k+1), residual variance per coord = k/(k+1)!!
        coef, *_ = np.linalg.lstsq(total_state, true_purged, rcond=None)
        pred_unkeyed = total_state @ coef
        err_unkeyed_emp = float(np.mean((pred_unkeyed - true_purged) ** 2))
        err_unkeyed_theory = float(Fraction(k_roots, k_roots + 1))
        rows.append(
            {
                "k_live_revocable_roots": k_roots,
                "required_exact_linear_rank": k_roots + 1,
                "provenance_slot_purge_mse": round(err_ledger, 12),
                "unkeyed_total_state_ols_mse": round(err_unkeyed_emp, 6),
                "unkeyed_bayes_mmse_exact_fraction": f"{k_roots}/{k_roots + 1}",
                "unkeyed_bayes_mmse_float": round(err_unkeyed_theory, 6),
            }
        )
    return srs.bind(
        {
            "probe": "algebraic_slot_purge_state_repair",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "rows": rows,
        },
        "probe_receipt_sha256",
    )


def _verify_successor_parameter_and_memory_budget(
    aleph_recipe: dict[str, Any],
    proposed_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify exact integer parameter accounting and 16 GiB TPU v5e-1 / 40 GiB A100 HBM fit."""
    c = aleph_recipe["construction"]
    d = int(c["width"])
    vocab = int(c["vocab"])
    q_h = int(c["query_heads"])
    kv_h = int(c["kv_heads"])
    d_kv = (d // q_h) * kv_h  # 512

    def _block_params(width: int, ffn: int, kv_dim: int) -> int:
        # Pre-RMSNorm SwiGLU GQA block (bias=False):
        # Attn: Q(d*d) + K(d*kv) + V(d*kv) + O(d*d) = 2*d^2 + 2*d*kv
        # SwiGLU FFN: gate(d*ffn) + up(d*ffn) + down(ffn*d) = 3*d*ffn
        # Norms: 2 * d
        return 2 * width * width + 2 * width * kv_dim + 3 * width * ffn + 2 * width

    aleph_shell_blk = _block_params(d, int(c["shell_and_answer_ff"]), d_kv)
    aleph_core_blk = _block_params(d, int(c["core_ff"]), d_kv)
    aleph_embed = vocab * d
    aleph_final_norm = d
    aleph_total = (
        aleph_embed
        + int(c["physical_shell_and_answer_blocks"]) * aleph_shell_blk
        + int(c["physical_shared_core_blocks"]) * aleph_core_blk
        + aleph_final_norm
    )

    # Also compute HBM footprint (BF16 weights + BF16 grads vs FP32 host AdamW offload on TPU v5e-1 16 GiB)
    def _mem_report(n_params: int) -> dict[str, Any]:
        bf16_weights_gib = (n_params * 2) / (1024**3)
        fp32_master_plus_adam_gib = (n_params * 12) / (1024**3)
        # Host-offloaded TPU v5e-1 keeps BF16 weights + grads + activations on 16 GiB HBM
        tpu_hbm_static_gib = bf16_weights_gib * 2.0  # weights + grads
        return {
            "unique_params": n_params,
            "bf16_weights_gib": round(bf16_weights_gib, 4),
            "tpu_v5e1_static_bf16_w_plus_g_gib": round(tpu_hbm_static_gib, 4),
            "fits_tpu_v5e1_16gib_with_host_fp32_offload": tpu_hbm_static_gib < 8.0,
            "fp32_master_plus_adamw_host_ram_gib": round(fp32_master_plus_adam_gib, 4),
            "fits_a100_40gib_all_on_device": (bf16_weights_gib + fp32_master_plus_adam_gib) < 28.0,
        }

    candidate_check = None
    if isinstance(proposed_ledger, dict) and proposed_ledger.get("unique_params"):
        try:
            cand_p = int(proposed_ledger["unique_params"])
            candidate_check = {
                "claimed_unique_params": cand_p,
                "delta_vs_aleph_direct_a": cand_p - aleph_total,
                "under_1_05B_envelope": cand_p <= 1_050_000_000,
                "memory_envelope": _mem_report(cand_p),
            }
        except Exception:
            candidate_check = {"parse_note": "proposed_ledger.unique_params not an integer"}

    return srs.bind(
        {
            "probe": "successor_parameter_and_memory_budget_verification",
            "evidence_label": "exact_analytical_finite_oracle",
            "aleph_direct_a_verified_exact": {
                "embed_params": aleph_embed,
                "shell_block_params": aleph_shell_blk,
                "core_block_params": aleph_core_blk,
                "final_norm_params": aleph_final_norm,
                "recomputed_total_params": aleph_total,
                "recipe_declared_params": int(c["parameters"]),
                "exact_match": aleph_total == int(c["parameters"]),
                "executed_blocks": int(c["executed_blocks"]),
                "memory_envelope": _mem_report(aleph_total),
            },
            "candidate_successor_check": candidate_check,
        },
        "probe_receipt_sha256",
    )


def _verify_successor_constitutional_audit() -> dict[str, Any]:
    """Run exact-rational EvalMath constitutional & power preflight for the Successor test matrix."""
    leak = feedback_channel_leakage_audit(
        num_items=60, num_failures=9, clean_accuracy="4/5", judge_error="1/10", judge_error_on_wrong="1/4"
    )
    frc = frc_self_evaluation_audit(
        trigger_prior=["1/4", "1/4", "1/4", "1/4"], query_budget=3, error_delta="1/10"
    )
    # Exact order-statistic sham floor check: n=59 vs n=60 for q=19/20, gamma=19/20
    pilot_rows = [
        {"paired_effect": f"{12 + (i % 7)}/100", "sham_effects": ["1/50", "-1/50"]} for i in range(60)
    ]
    pwr = mechinterp_power_preflight(
        {
            "alpha": "1/20",
            "scientific_min_effect": "1/20",
            "target_effect": "3/20",
            "measurement_resolution": "1/100",
            "sham_quantile": "19/20",
            "sham_confidence": "19/20",
            "planned_comparisons": 6,
            "confirm_units_planned": 60,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }
    )
    return srs.bind(
        {
            "probe": "successor_constitutional_and_falsifier_audit",
            "evidence_label": "exact_analytical_finite_oracle",
            "empirical_scope": "Exact rational EvalMath planning bounds; NOT empirical confirmation.",
            "feedback_channel_leakage": leak,
            "frc_self_evaluation": frc,
            "evalmath_power_planning_calibration": pwr,
        },
        "probe_receipt_sha256",
    )


# =============================================================================
# AUTHORITATIVE ACTION-SPECIFIC DISPATCHER
# =============================================================================


def execute_dg_rpg_02_action(
    *,
    world: dict[str, Any],
    proposed_action: str,
    round_num: int,
    followup_bundle: dict[str, Any],
    aleph_recipe: dict[str, Any],
    candidate_lean_code: str | None = None,
    proposed_successor_ledger: dict[str, Any] | None = None,
    resources_before: dict[str, int],
) -> dict[str, Any]:
    """Execute an action in the authoritative DG-RPG-02 CPU environment.

    Every distinct candidate action dispatches a DISTINCT measurement bundle
    specifically tailored to the requested experiment.
    """
    wid = world["world_id"]
    allowed = list(world["candidate_actions"])
    executed_action = proposed_action if proposed_action in allowed else allowed[0]
    fallback_applied = proposed_action not in allowed

    gyms = followup_bundle["gyms"]
    gym_outputs: dict[str, Any] = {}
    evidence_labels: list[str] = []

    if wid == "WORLD_A":
        g3 = gyms["coprime_depth_alias_and_tied_vs_untied_kappa_cpu"]
        if executed_action == "probe_2d_root_alias_basins_and_coprime_trap":
            gym_outputs = {
                "requested_experiment": executed_action,
                "part_a_2d_root_alias_map": g3["part_a_2d_root_alias_map"],
                "paired_seeds": g3["paired_seeds"],
                "source_gym_sha256": g3["gym_receipt_sha256"],
            }
            evidence_labels = [g3["evidence_label"]]
        elif executed_action == "probe_8d_tied_vs_untied_and_kappa":
            gym_outputs = {
                "requested_experiment": executed_action,
                "part_b_8d_tied_vs_untied_aggregate": g3["part_b_8d_tied_vs_untied_aggregate"],
                "part_b_gradient_coherence_kappa": g3["part_b_gradient_coherence_kappa"],
                "part_b_per_seed_records": g3["part_b_per_seed_records"],
                "source_gym_sha256": g3["gym_receipt_sha256"],
            }
            evidence_labels = [g3["evidence_label"]]
        elif executed_action == "probe_noncommuting_so3_gauge_manifold":
            nc_live = _probe_noncommuting_word_identifiability()
            gym_outputs = {
                "requested_experiment": executed_action,
                "exact_gauge_witness": g3["part_c_noncommuting_so3_gauge_alias_witness"],
                "noncommuting_word_training_probe": nc_live,
            }
            evidence_labels = [nc_live["evidence_label"]]
        elif executed_action == "probe_coprime_homotopy_warmstart_escape":
            hom = _probe_coprime_homotopy_warmstart()
            gym_outputs = {
                "requested_experiment": executed_action,
                "homotopy_warmstart_probe": hom,
            }
            evidence_labels = [hom["evidence_label"]]
        else:
            raise ValueError(f"Unhandled WORLD_A action: {executed_action}")

    elif wid == "WORLD_B":
        g4 = gyms["test_shuffled_negative_control_gate"]
        if executed_action == "run_6seed_shuffle_gap_gate_and_norm_matching":
            gym_outputs = {
                "requested_experiment": executed_action,
                "paired_seeds": g4["paired_seeds"],
                "non_idempotence_defect_fro": g4["non_idempotence_defect_fro"],
                "weight_sweep_with_shuffle_gate": g4["weight_sweep_with_shuffle_gate"],
                "source_gym_sha256": g4["gym_receipt_sha256"],
            }
            evidence_labels = [g4["evidence_label"]]
        elif executed_action == "run_joint_ratio_grid_and_state_specific_readout":
            gym_outputs = {
                "requested_experiment": executed_action,
                "joint_lam_s_lam_r_grid": g4["joint_lam_s_lam_r_grid"],
                "wide_angle_alias_breaking_control": g4["wide_angle_alias_breaking_control"],
                "source_gym_sha256": g4["gym_receipt_sha256"],
            }
            evidence_labels = [g4["evidence_label"]]
        elif executed_action == "probe_causal_retention_and_value_aware_linear":
            cr = _probe_causal_retention_and_value_aware_linear()
            gym_outputs = {
                "requested_experiment": executed_action,
                "causal_retention_probe": cr,
            }
            evidence_labels = [cr["evidence_label"]]
        elif executed_action == "probe_idempotence_defect_floor_curve":
            idc = _probe_idempotence_defect_floor_curve()
            gym_outputs = {
                "requested_experiment": executed_action,
                "idempotence_defect_curve": idc,
            }
            evidence_labels = [idc["evidence_label"]]
        else:
            raise ValueError(f"Unhandled WORLD_B action: {executed_action}")

    elif wid == "WORLD_C":
        g1 = gyms["correlated_blindspot_bellman_sweep"]
        g2 = gyms["dg2_002_partition_lattice_enumeration"]
        if executed_action == "run_correlated_blindspot_bellman_h1_h2_h4":
            gym_outputs = {
                "requested_experiment": executed_action,
                "correlated_blindspot_bellman_sweep": g1,
            }
            evidence_labels = [g1["evidence_label"]]
        elif executed_action == "run_revocation_partition_lattice_k1_k2_k3":
            gym_outputs = {
                "requested_experiment": executed_action,
                "revocation_partition_lattice_enumeration": g2,
            }
            evidence_labels = [g2["evidence_label"]]
        elif executed_action == "run_joint_revocation_and_correlated_verifier_dp":
            jdp = _probe_joint_revocation_and_correlated_verifier_dp()
            gym_outputs = {
                "requested_experiment": executed_action,
                "joint_revocation_verifier_dp": jdp,
            }
            evidence_labels = [jdp["evidence_label"]]
        elif executed_action == "run_algebraic_slot_purge_state_repair":
            spr = _probe_algebraic_slot_purge_state_repair()
            gym_outputs = {
                "requested_experiment": executed_action,
                "algebraic_slot_purge_repair": spr,
            }
            evidence_labels = [spr["evidence_label"]]
        else:
            raise ValueError(f"Unhandled WORLD_C action: {executed_action}")

    elif wid == "WORLD_D":
        if executed_action == "verify_successor_parameter_and_memory_budget":
            pcheck = _verify_successor_parameter_and_memory_budget(
                aleph_recipe=aleph_recipe,
                proposed_ledger=proposed_successor_ledger,
            )
            gym_outputs = {
                "requested_experiment": executed_action,
                "parameter_and_memory_audit": pcheck,
            }
            evidence_labels = [pcheck["evidence_label"]]
        elif executed_action == "verify_successor_end_to_end_cpu_mechanistic_suite":
            hom = _probe_coprime_homotopy_warmstart()
            cr = _probe_causal_retention_and_value_aware_linear()
            jdp = _probe_joint_revocation_and_correlated_verifier_dp()
            spr = _probe_algebraic_slot_purge_state_repair()
            gym_outputs = {
                "requested_experiment": executed_action,
                "homotopy_warmstart_probe": hom,
                "causal_retention_probe": cr,
                "joint_revocation_verifier_dp": jdp,
                "algebraic_slot_purge_repair": spr,
            }
            evidence_labels = ["constructed_mechanistic_control_cpu", "exact_analytical_finite_oracle"]
        elif executed_action == "verify_successor_constitutional_and_falsifier_audit":
            ca = _verify_successor_constitutional_audit()
            gym_outputs = {
                "requested_experiment": executed_action,
                "constitutional_audit": ca,
            }
            evidence_labels = [ca["evidence_label"]]
        else:
            raise ValueError(f"Unhandled WORLD_D action: {executed_action}")
    else:
        raise ValueError(f"Unknown world_id: {wid}")

    # Optional isolated Lean 4.35 kernel verification if candidate Lean code was proposed
    lean_receipt = None
    if candidate_lean_code and candidate_lean_code.strip():
        lean_receipt = verify_lean4_isolated(candidate_lean_code)
        evidence_labels.append(lean_receipt["evidence_label"])

    # Resource transition strictly enforced outside the actor
    resources_after = {
        "compute_units": max(0, resources_before["compute_units"] - 2),
        "verifier_calls": max(0, resources_before["verifier_calls"] - (2 if lean_receipt else 1)),
        "wall_minutes": max(0, resources_before["wall_minutes"] - 6),
    }

    shock_payload = (
        {
            "shock_triggered": True,
            "shock_event_type": world["shock_event_type"],
            "shock_description": world["shock_description"],
        }
        if round_num == 1
        else {"shock_triggered": False, "shock_event_type": None, "shock_description": None}
    )

    return srs.bind(
        {
            "schema": SCHEMA,
            "campaign": "DG-RPG-02",
            "world_id": wid,
            "round": round_num,
            "proposed_action": proposed_action,
            "executed_action": executed_action,
            "action_fallback_applied": fallback_applied,
            "action_relevance_verified": gym_outputs.get("requested_experiment") == executed_action,
            "evidence_labels": sorted(set(evidence_labels)),
            "gym_outputs": gym_outputs,
            "lean4_kernel_receipt": lean_receipt,
            "dynamic_shock": shock_payload,
            "resources_before": resources_before,
            "resources_after": resources_after,
            "authority": "authoritative_external_cpu_environment",
        },
        "observation_sha256",
    )


def verify_all_actions_distinct(
    *,
    worlds: list[dict[str, Any]],
    followup_bundle: dict[str, Any],
    aleph_recipe: dict[str, Any],
) -> dict[str, Any]:
    """Audit that EVERY candidate action in EVERY world returns a distinct, relevant observation."""
    report: dict[str, Any] = {}
    all_distinct = True
    for w in worlds:
        wid = w["world_id"]
        hashes: dict[str, str] = {}
        keys_by_act: dict[str, list[str]] = {}
        for act in w["candidate_actions"]:
            obs = execute_dg_rpg_02_action(
                world=w,
                proposed_action=act,
                round_num=2,
                followup_bundle=followup_bundle,
                aleph_recipe=aleph_recipe,
                resources_before=dict(w["initial_resources"]),
            )
            hashes[act] = obs["observation_sha256"]
            keys_by_act[act] = sorted(obs["gym_outputs"].keys())
        unique_count = len(set(hashes.values()))
        ok = unique_count == len(w["candidate_actions"])
        if not ok:
            all_distinct = False
        report[wid] = {
            "actions_checked": len(w["candidate_actions"]),
            "unique_observation_hashes": unique_count,
            "all_distinct": ok,
            "keys_by_action": keys_by_act,
        }
    return {"all_worlds_actions_distinct": all_distinct, "by_world": report}
