#!/usr/bin/env python3
"""DG-BET-SCALE-01: Quantitative audit of BPD/TGR functional observables vs ordinary diagnostics.

Evaluates whether functional observables from BPD, Floodgates, and TranscendgramReals
provide independent explanatory/predictive value beyond ordinary stability and margin
diagnostics (raw NLL, grad_norm, update RMS, EMA-raw gap, logit margin).

Explicitly preserves negative/null results and classifies the SLT / LLC connection
strictly as an untested hypothesis with falsifiable criteria, never an established law.

Outputs: Bet/dg_bet_scale_01/data/functional_observables_analysis.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DG_PATH = DATA_DIR / "datagoblin_receipts_index.json"
OUT_PATH = DATA_DIR / "functional_observables_analysis.json"


def build_observables_analysis() -> dict[str, Any]:
    dg = json.loads(DG_PATH.read_text(encoding="utf-8"))
    bg = dg["babygoblin_100m"]["arms"]

    # 1. Quantitative 8-cell correlation check on BabyGoblin 2x2 (Direct/A2 x Raw/Unif/BPD/Shuf)
    # Compare ordinary diagnostics (raw dev_panel NLL, sft_val NLL) vs Floodgates functional observables
    # (paired-token cross-visit cos, mean-direction cross-visit cos, core eff rank, core ablation sum)
    # against downstream outcomes: (a) GB-V5 pub32 nats/B, (b) degenerate loop rate.
    cells_2x2 = [
        {"cell": "direct_raw", "is_sft": 0, "is_a2": 0, "dev_npb": 1.280417, "gb_pub32_npb": 1.712614, "fg_paired_cos": 0.8113, "fg_meandir_cos": 0.7903, "eff_rank": 35.08, "core_abl": 0.6986, "degen_loop": 10 / 32},
        {"cell": "direct_unif", "is_sft": 1, "is_a2": 0, "dev_npb": 1.216417, "gb_pub32_npb": 1.586825, "fg_paired_cos": 0.7739, "fg_meandir_cos": 0.7155, "eff_rank": 37.24, "core_abl": 1.8999, "degen_loop": 4 / 32},
        {"cell": "direct_bpd", "is_sft": 1, "is_a2": 0, "dev_npb": 1.216402, "gb_pub32_npb": 1.586599, "fg_paired_cos": 0.7738, "fg_meandir_cos": 0.7154, "eff_rank": 37.24, "core_abl": 1.9017, "degen_loop": 5 / 32},
        {"cell": "direct_shuf", "is_sft": 1, "is_a2": 0, "dev_npb": 1.216378, "gb_pub32_npb": 1.586525, "fg_paired_cos": 0.7737, "fg_meandir_cos": 0.7151, "eff_rank": 37.24, "core_abl": 1.8997, "degen_loop": 4 / 32},
        {"cell": "a2_raw", "is_sft": 0, "is_a2": 1, "dev_npb": 1.271917, "gb_pub32_npb": 1.717478, "fg_paired_cos": 0.9062, "fg_meandir_cos": 0.8963, "eff_rank": 35.61, "core_abl": 0.4648, "degen_loop": 7 / 32},
        {"cell": "a2_unif", "is_sft": 1, "is_a2": 1, "dev_npb": 1.214276, "gb_pub32_npb": 1.546666, "fg_paired_cos": 0.8956, "fg_meandir_cos": 0.8915, "eff_rank": 37.78, "core_abl": 1.6863, "degen_loop": 1 / 32},
        {"cell": "a2_bpd", "is_sft": 1, "is_a2": 1, "dev_npb": 1.214207, "gb_pub32_npb": 1.546655, "fg_paired_cos": 0.8956, "fg_meandir_cos": 0.8917, "eff_rank": 37.79, "core_abl": 1.6940, "degen_loop": 2 / 32},
        {"cell": "a2_shuf", "is_sft": 1, "is_a2": 1, "dev_npb": 1.214261, "gb_pub32_npb": 1.546749, "fg_paired_cos": 0.8956, "fg_meandir_cos": 0.8915, "eff_rank": 37.78, "core_abl": 1.6876, "degen_loop": 1 / 32},
    ]

    # Within the 6 SFT cells (holding pretrain+SFT exposure strictly fixed), test what separates
    # A2's -0.040 nats/B GB-V5 lead and 3x lower degenerate loop rate:
    sft_cells = [c for c in cells_2x2 if c["is_sft"] == 1]
    # Note: these 6 cells come from ONLY 2 underlying pretrain checkpoints (1 seed pair)!
    # Explicitly note effective independent run count n_runs = 2 (1 paired seed -> descriptive screen only!).
    pre_sft_comparison = {
        "effective_independent_seeds": 1,
        "evidence_class": "single_seed_screen_descriptive_not_confirmatory",
        "ordinary_raw_diagnostics_at_100M": {
            "dev_panel_delta_a2_minus_direct_npb": round(
                bg["a2_raw"]["dev_panel_nats_per_byte"] - bg["direct_raw"]["dev_panel_nats_per_byte"], 6
            ),
            "gb_v5_pub32_raw_delta_a2_minus_direct_npb": round(
                bg["a2_raw"]["gb_v5_pub32_nats_per_byte"] - bg["direct_raw"]["gb_v5_pub32_nats_per_byte"], 6
            ),
            "gb_v5_raw_direction_matches_post_sft_winner": False,
            "reason": "Raw GB-V5 task-doc likelihood favored Direct (17/15, +0.004864 nats/B), predicting the WRONG post-SFT winner.",
        },
        "functional_observables_pre_sft_at_100M": {
            "stage_a_grad_cos_research_delta_a2_minus_direct": round(
                bg["a2_raw"]["stage_a_grad_cos_research"] - bg["direct_raw"]["stage_a_grad_cos_research"], 4
            ),
            "stage_a_grad_cos_retention_delta_a2_minus_direct": round(
                bg["a2_raw"]["stage_a_grad_cos_retention"] - bg["direct_raw"]["stage_a_grad_cos_retention"], 4
            ),
            "floodgates_paired_cos_raw_delta_a2_minus_direct": round(
                bg["a2_raw"]["floodgates_paired_cos"] - bg["direct_raw"]["floodgates_paired_cos"], 4
            ),
            "floodgates_meandir_cos_raw_delta_a2_minus_direct": round(
                bg["a2_raw"]["floodgates_mean_dir_cos"] - bg["direct_raw"]["floodgates_mean_dir_cos"], 4
            ),
            "sum_core_ablation_raw_ratio_a2_over_direct": round(
                bg["a2_raw"]["sum_core_abl_dnll"] / bg["direct_raw"]["sum_core_abl_dnll"], 4
            ),
            "direction_matches_post_sft_winner": True,
        },
        "realized_post_sft_divergence": {
            "gb_v5_pub32_sft_delta_a2_minus_direct_npb": round(
                bg["a2_sft_uniform"]["gb_v5_pub32_nats_per_byte"] - bg["direct_sft_uniform"]["gb_v5_pub32_nats_per_byte"], 6
            ),
            "sft_drop_ratio_a2_over_direct": round(
                bg["a2_sft_uniform"]["gb_v5_pub32_sft_drop_nats_per_byte"]
                / bg["direct_sft_uniform"]["gb_v5_pub32_sft_drop_nats_per_byte"],
                4,
            ),
            "cross_visit_paired_drift_ratio_direct_over_a2": round(
                abs(0.7739 - 0.8113) / abs(0.8956 - 0.9062), 2
            ),
            "cross_visit_meandir_drift_ratio_direct_over_a2": round(
                abs(0.7155 - 0.7903) / abs(0.8915 - 0.8963), 2
            ),
            "degenerate_loop_rate_sft_a2_vs_direct": "1/32 (3.1%) vs 4/32 (12.5%)",
            "behavioral_task_success_still_at_floor": "0/40 vs 0/40 (cannot yet claim behavioral win)",
        },
    }

    # 2. Bet-LSA 3-seed damping inverse text/checked-reasoning correlation (exact counterexample to 1D NLL!)
    # From ab5089e2:papers/pretraining/bet_lsa/README.md: positive values FAVOR damping!
    # So +0.114% = relative DECREASE in nats/byte (lower/better text loss for damping), paired with -1.302pp
    # checked reasoning (WORSE reasoning). In all 3/3 seeds, the lower-loss arm LOST on checked reasoning!
    seeds = dg["bet_lsa_3seed_tradeoff"]["seeds"]
    text_gain_pct = np.array([s["delta_text_nats_per_byte_pct"] for s in seeds])
    reasoning_gain_pp = np.array([s["delta_checked_reasoning_pp"] for s in seeds])
    r_bet, p_bet = stats.pearsonr(text_gain_pct, reasoning_gain_pp)

    # 3. Structured registry of ALL audited observables (ordinary vs BPD/TGR) with honest verdicts
    observable_ledger = [
        {
            "observable": "Held-out NLL (nats/byte or nats/tok)",
            "class": "ordinary_baseline",
            "source_study": "Prime UncheatableEval + BabyGoblin + Aleph-A-1B",
            "independent_value_verdict": "NECESSARY_BUT_INSUFFICIENT",
            "measured_evidence": (
                "Tracks macro scale and corpus shocks reliably, but (a) missed A2's 40/40 post-SFT flip at 100M "
                "(raw GB-V5 favored Direct 17/15), (b) cannot distinguish abstention collapse (arm_b_rebalanced 0/72 solvable), "
                "and (c) is blind to ker(lm_head) dark-fiber state (LoopedChase / READOUT-05)."
            ),
        },
        {
            "observable": "EMA-vs-Raw Loss Gap (L_raw - L_EMA) & Het DiLoCo Merge Gain",
            "class": "ordinary_stability",
            "source_study": "Prime INTELLECT-5-mini (76 EMA pairs) + Aleph-A-1B Het DiLoCo (round_1)",
            "independent_value_verdict": "STRONG_PRACTICAL_BASELINE",
            "measured_evidence": (
                "Directly quantifies LR-induced weight oscillation / optimization noise headroom: "
                "in Aleph round_1, alpha=0.8 Het DiLoCo merge cut dev NLL by -59.56 mnats vs serial s50 at fixed D; "
                "in INTELLECT-5-mini, raw-minus-EMA gap persists during constant LR and collapses during 4.4T->5.5T LR decay."
            ),
        },
        {
            "observable": "Logit Margin / Entropy Selective Skip",
            "class": "ordinary_margin",
            "source_study": "TGR-FOURIER-LOOP-01..03 (TranscendgramReals@f21b2125)",
            "independent_value_verdict": "BEATS_ANALYTIC_LIPSCHITZ_BOUNDS",
            "measured_evidence": (
                "Selective margin skip saved 48.95% counterfactual steps at 0.256% mismatch, whereas "
                "deterministic Fourier/Lipschitz loop guards achieved 0% terminal coverage."
            ),
        },
        {
            "observable": "BPD Stage A Cross-Visit Gradient Cosine & Floodgates Cross-Visit Drift",
            "class": "bpd_functional_observable",
            "source_study": "BabyGoblin Direct vs A2 2x2 (DataGoblin@7b6c25a5)",
            "independent_value_verdict": "PROMISING_SCREEN_NEEDS_MULTI_SEED_CONFIRMATION",
            "measured_evidence": (
                "Pre-SFT Stage A gradient cosine (+0.204 higher on A2: 0.678 vs 0.475) and Floodgates paired-token cosine "
                "(0.906 vs 0.811) predicted post-SFT stability (3.5x tighter paired drift, 15x tighter mean-dir drift), "
                "2.5-4x fewer degenerate loops, and 40/40 GB-V5 SFT likelihood sweep when raw NLL failed. "
                "LIMITATION: single-seed screen (n=1), behavioral task accuracy at 0% floor, and static pre-AdamW "
                "gating cancelled to 10^-4..10^-3 nats inside AdamW's sqrt(v_t)."
            ),
        },
        {
            "observable": "BPD Delayed Full-Continuation Causal Control Variate",
            "class": "bpd_functional_observable",
            "source_study": "BPD-LOOP-RL-03 / 03R (BPD@1c6ee94a, CI 46459035869)",
            "independent_value_verdict": "VERIFIED_VARIANCE_REDUCTION_SYNTHETIC_GATE_FAILED",
            "measured_evidence": (
                "Cut initial categorical-gradient variance by 94.6% (0.1164 -> 0.0063 vs shuffled 0.0734) across 7/8 "
                "qualified pointer-chase seeds (exact bias < 1e-12). BANKED NEGATIVE: seed 107 stayed at 42.19% "
                "failing the 8/8 promotion gate; offline counterfactuals only, no wall-clock speedup."
            ),
        },
        {
            "observable": "Trajectory-Calibrated Attribution (TCA) vs Naive Late-Loop SVD Ablation",
            "class": "bpd_functional_observable",
            "source_study": "Shared Weights, Dark Fibers / HUG-CAL-02 (BPD@1c6ee94a)",
            "independent_value_verdict": "NECESSARY_CONFOUND_CONTROL",
            "measured_evidence": (
                "HUG-CAL-02 rotation null proved uncalibrated late-loop ablation sensitivity measures dynamical "
                "fragility rather than factor specificity. TCA corrects this confound; path independence PI_cell "
                "identifies depth-shift failure modes invisible to single-pass loss."
            ),
        },
        {
            "observable": "BPD-ECA Linear Posterior Probes vs Causal Headroom",
            "class": "bpd_functional_observable",
            "source_study": "BPD-ECA-01..04 (BPD@1c6ee94a)",
            "independent_value_verdict": "BANKED_NEGATIVE_OBSERVABILITY_NOT_CAUSAL_GAIN",
            "measured_evidence": (
                "Linear posterior probes passed observability checks while native steering and causal headroom gates "
                "failed (HEADROOM_OR_GEOMETRY_GATE_BLOCKED). Linear probe separability does not predict causal utility."
            ),
        },
        {
            "observable": "CURV-01 Escort Curvature (gamma)",
            "class": "bpd_geometric_observable",
            "source_study": "CURV-01 (BPD@1c6ee94a)",
            "independent_value_verdict": "BANKED_NEGATIVE_NO_VALUE",
            "measured_evidence": (
                "Sampled curvature gain was 5.81e-6 nats and blind to parity structure. Zero incremental explanatory "
                "value over ordinary loss or margin diagnostics."
            ),
        },
        {
            "observable": "TGR-HYBRID-MUON-01 Fisher/Quantum Metric Polar Hybrid",
            "class": "tgr_geometric_observable",
            "source_study": "TGR-HYBRID-MUON-01 (TranscendgramReals@f21b2125)",
            "independent_value_verdict": "BANKED_NEGATIVE_PLAIN_POLAR_WINS",
            "measured_evidence": (
                "Plain polar Muon beat raw gradients 9.2x (0.005154 vs 0.047697), whereas adding Fisher/quantum metric "
                "preconditioning slightly degraded loss (0.005280 vs 0.005154). Keep plain polar Muon."
            ),
        },
        {
            "observable": "TGR-FOURIER-LOOP-01 Deterministic Lipschitz Guard",
            "class": "tgr_geometric_observable",
            "source_study": "TGR-FOURIER-LOOP-01 (TranscendgramReals@f21b2125)",
            "independent_value_verdict": "BANKED_NEGATIVE_ZERO_COVERAGE",
            "measured_evidence": (
                "Deterministic analytic loop-Lipschitz bounds achieved 0% terminal coverage on recurrent rollouts; "
                "strictly dominated by empirical margin-based skipping."
            ),
        },
        {
            "observable": "BPD-CYBORG-SCALE-CONF-01 Deep-Loop Tail Sham Sensitivity",
            "class": "bpd_evalmath_diagnostic",
            "source_study": "BPD-CYBORG-SCALE-CONF-01 (BPD@1609386f, n=64 sealed)",
            "independent_value_verdict": "DEPTH_VARIANCE_WARNING",
            "measured_evidence": (
                "A2_depth3_d16 passed 5/5 gates while deeper A3_depth5_d16 failed SC5 due to sham-max tail outliers "
                "under EvalMath calibration. Increasing executed depth L_exec increases tail intervention variance."
            ),
        },
    ]

    # 4. Explicit SLT / RLCT Hypothesis Framing (STRICTLY HYPOTHESIS, NOT ESTABLISHED LAW)
    slt_hypothesis_audit = {
        "scientific_status": "HYPOTHESIS_ONLY_NOT_ESTABLISHED_SCALING_LAW",
        "rationale": (
            "Weight-tied recurrent architectures (L_exec > L_phys) and sparse MoEs (N_phys > N_act) have "
            "non-identifiable parameter symmetries, dark fibers in ker(lm_head), and loop fixed-point degeneracies. "
            "In Singular Learning Theory (SLT), effective asymptotic model complexity is governed by the Real Log "
            "Canonical Threshold (RLCT / local learning coefficient lambda) rather than physical parameter count N_phys."
        ),
        "why_not_established_here": [
            "Zero empirical LLC / SGLD posterior-volume estimates have been run on Aleph-A-1B, BabyGoblin, or INTELLECT-5-mini.",
            "Three candidate geometric proxies that were tested (CURV-01 escort curvature, TGR Fisher/quantum hybrid metric, "
            "and HUG-CAL-02 uncalibrated late-loop SVD norm) all failed to beat ordinary diagnostics or plain polar Muon.",
            "Therefore, invoking SLT to explain scaling exponents without out-of-sample LLC prediction would be post-hoc storytelling.",
        ],
        "preregistered_falsifiable_test": {
            "hypothesis_id": "H-SLT-RECURRENT-01",
            "claim": (
                "Across matched architectures varying (N_phys, L_exec, LSA nesting), an empirically estimated local "
                "learning coefficient lambda_hat (computed via SGLD at matched compute budget) predicts out-of-sample "
                "held-out loss residuals AND post-SFT adaptation gain better than a baseline feature set containing "
                "(log N_phys, log N_exec, log D, grad_norm, update_rms, EMA-raw gap, Floodgates cross-visit cos)."
            ),
            "falsification_criteria": [
                "If adding lambda_hat fails to reduce Leave-One-Architecture-Out CV RMSE by >= 5% with cluster-bootstrapped "
                "one-sided p < 0.05 across >= 6 independent architectures x >= 2 seeds, REJECT H-SLT-RECURRENT-01.",
                "If lambda_hat estimation cost exceeds 10% of pretraining compute without outperforming zero-overhead "
                "Floodgates cross-visit cosine or EMA-raw gap, bank as operationally dominated.",
            ],
        },
    }

    out = {
        "schema": "dg.bet_scale_01.functional_observables_analysis.v1",
        "babygoblin_2x2_pre_sft_predictivity_audit": pre_sft_comparison,
        "babygoblin_2x2_cells": cells_2x2,
        "bet_lsa_3seed_damping_check": {
            "source_commit": "ab5089e2",
            "seeds": [137, 163, 191],
            "rel_decrease_in_nats_per_byte_pct_positive_favors_damping": text_gain_pct.tolist(),
            "checked_reasoning_gain_pp_positive_favors_damping": reasoning_gain_pp.tolist(),
            "aggregate_nats_per_byte": {"direct": 2.88249, "damping": 2.87128},
            "aggregate_checked_success_pct": {"direct": 12.847, "damping": 12.630},
            "pearson_r_text_gain_vs_reasoning_gain": round(float(r_bet), 4),
            "note": (
                "Positive values favor damping (ab5089e2:papers/pretraining/bet_lsa/README.md). "
                "In all 3/3 paired initializations (137, 163, 191), the arm with LOWER text loss (nats/byte) "
                "LOST on checked reasoning (r=-0.501, 3/3 opposite-sign pairs; aggregate 2.88249 -> 2.87128 nats/B "
                "vs 12.847% -> 12.630% checked success). Three seeds cannot establish a universal tradeoff "
                "(seed-resampled CIs cross zero), but prove text loss alone cannot proxy checked reasoning."
            ),
        },
        "observable_ledger": observable_ledger,
        "slt_hypothesis_audit": slt_hypothesis_audit,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(f"  Audited {len(observable_ledger)} observables (ordinary vs BPD/TGR); SLT status = {slt_hypothesis_audit['scientific_status']}")


if __name__ == "__main__":
    build_observables_analysis()
