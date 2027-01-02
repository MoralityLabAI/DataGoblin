#!/usr/bin/env python3
"""D-ADAPTER-02A Screening Policy, Locality Capacity Gate, & Gated Local Transport Evaluation (Pure NumPy).

Runs cleanly on torch-less hosted CI:
  1. Explicitly retires global 34-layer `D` fitting and formalizes cheap screening
     (`ordinary_adapter_sim` + `equal_rank_pca`, `0` JVPs).
  2. Evaluates per-`(visit, layer)` locality energy curves (`act_shift`, `jvp_full`, `jvp_delta`,
     `causal_logit_cos`, `causal_logit_var_captured`) against the pre-registered capacity gate.
  3. Fits local compact transport maps `D^(p, L)` STRICTLY ONLY at `(visit, layer)` sites where the
     capacity gate passes; if no site passes, emits `CAPACITY_GATE_NOT_MET` with `0` maps fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from research.d_adapter_01.intertwiner import (
    evaluate_intertwiner_heldout_jvp,
    fit_intertwiner_d,
    fit_shuffled_intertwiner_controls,
)
from research.d_adapter_01.scoring_and_gate import (
    paired_bootstrap_spearman_contrast,
    spearman_rho,
    topk_combination_regret,
)

from . import (
    CAPACITY_GATE_CAUSAL_COS_FLOOR,
    CAPACITY_GATE_CAUSAL_VAR_FLOOR,
    CAPACITY_GATE_JVP_FLOOR,
    CAPACITY_GATE_MAX_RANK,
    DADAPTER01_COMMIT,
    DADAPTER01_PR,
    JVP_LOCALITY_RANKS,
)


@dataclass(frozen=True)
class ScreeningPolicyDecision:
    """Explicit machine-readable adapter combination screening policy."""

    global_intertwiner_status: str
    cheap_screen_methods: tuple[str, ...]
    require_locality_capacity_gate_before_transport: bool
    capacity_gate_max_rank: int
    capacity_gate_jvp_floor: float
    capacity_gate_causal_cos_floor: float
    capacity_gate_causal_var_floor: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "d_adapter02.screening_policy.v1",
            "global_intertwiner_status": self.global_intertwiner_status,
            "cheap_screen_methods": list(self.cheap_screen_methods),
            "require_locality_capacity_gate_before_transport": self.require_locality_capacity_gate_before_transport,
            "capacity_gate_max_rank": self.capacity_gate_max_rank,
            "capacity_gate_jvp_floor": self.capacity_gate_jvp_floor,
            "capacity_gate_causal_cos_floor": self.capacity_gate_causal_cos_floor,
            "capacity_gate_causal_var_floor": self.capacity_gate_causal_var_floor,
            "evidence_commit": f"PR #{DADAPTER01_PR} @ {DADAPTER01_COMMIT}",
            "rationale": self.rationale,
        }


def default_screening_policy() -> ScreeningPolicyDecision:
    return ScreeningPolicyDecision(
        global_intertwiner_status="RETIRED",
        cheap_screen_methods=("ordinary_adapter_sim", "equal_rank_pca"),
        require_locality_capacity_gate_before_transport=True,
        capacity_gate_max_rank=CAPACITY_GATE_MAX_RANK,
        capacity_gate_jvp_floor=CAPACITY_GATE_JVP_FLOOR,
        capacity_gate_causal_cos_floor=CAPACITY_GATE_CAUSAL_COS_FLOOR,
        capacity_gate_causal_var_floor=CAPACITY_GATE_CAUSAL_VAR_FLOOR,
        rationale=(
            "Global rank-16 D captured only 5.7% of 34-layer JVP energy and failed to beat "
            "ordinary_adapter_sim / equal_rank_pca or direction-shuffled controls on fresh combinations. "
            "Retire global D; retain ordinary_adapter_sim + equal_rank_pca for cheap screening; "
            "only permit local transport fitting at (visit, layer) sites passing the causal + JVP capacity gate."
        ),
    )


def evaluate_locality_capacity_gate(
    site_curves: dict[str, dict[str, Any]],
    *,
    max_rank: int = CAPACITY_GATE_MAX_RANK,
    jvp_floor: float = CAPACITY_GATE_JVP_FLOOR,
    causal_cos_floor: float = CAPACITY_GATE_CAUSAL_COS_FLOOR,
    causal_var_floor: float = CAPACITY_GATE_CAUSAL_VAR_FLOOR,
) -> dict[str, Any]:
    """Evaluate every `(visit, layer)` site against the strict JVP + causal logit-effect capacity gate."""
    per_site: dict[str, dict[str, Any]] = {}
    passing_sites: list[str] = []

    for site_key, curve in sorted(site_curves.items()):
        jvp_full = curve.get("jvp_full_capture_by_rank", {})
        jvp_delta = curve.get("jvp_delta_capture_by_rank", {})
        causal_cos = curve.get("causal_logit_cos_by_rank", {})
        causal_var = curve.get("causal_logit_var_captured_by_rank", {})
        act_energy = curve.get("act_shift_energy_by_rank", {})

        admissible_ranks = [r for r in JVP_LOCALITY_RANKS if r <= max_rank and str(r) in jvp_delta]
        passed_ranks: list[int] = []
        best_rank_info: dict[str, Any] | None = None

        for r in admissible_ranks:
            rk = str(r)
            jf = float(jvp_full.get(rk, 0.0))
            jd = float(jvp_delta.get(rk, 0.0))
            cc = float(causal_cos.get(rk, 0.0))
            cv = float(causal_var.get(rk, 0.0))
            ae = float(act_energy.get(rk, 0.0))
            jvp_ok = max(jf, jd) >= jvp_floor
            causal_ok = cc >= causal_cos_floor and cv >= causal_var_floor
            if jvp_ok and causal_ok:
                passed_ranks.append(r)
                if best_rank_info is None:
                    best_rank_info = {
                        "selected_rank": r,
                        "jvp_full_capture": round(jf, 6),
                        "jvp_delta_capture": round(jd, 6),
                        "causal_logit_cos": round(cc, 6),
                        "causal_logit_var_captured": round(cv, 6),
                        "act_shift_energy": round(ae, 6),
                    }

        passed = len(passed_ranks) > 0
        if passed:
            passing_sites.append(site_key)

        r_max_k = str(admissible_ranks[-1]) if admissible_ranks else str(max_rank)
        per_site[site_key] = {
            "visit": int(curve["visit"]),
            "layer": int(curve["layer"]),
            "passed_capacity_gate": passed,
            "passing_ranks": passed_ranks,
            "selected_rank_info": best_rank_info,
            "at_max_rank": {
                "rank": int(r_max_k),
                "act_shift_energy": round(float(act_energy.get(r_max_k, 0.0)), 6),
                "jvp_full_capture": round(float(jvp_full.get(r_max_k, 0.0)), 6),
                "jvp_delta_capture": round(float(jvp_delta.get(r_max_k, 0.0)), 6),
                "causal_logit_cos": round(float(causal_cos.get(r_max_k, 0.0)), 6),
                "causal_logit_var_captured": round(float(causal_var.get(r_max_k, 0.0)), 6),
                "causal_delta_logit_norm": round(float(curve.get("mean_full_delta_logit_norm", 0.0)), 6),
            },
        }

    return {
        "schema": "d_adapter02.locality_capacity_gate.v1",
        "thresholds": {
            "max_rank": max_rank,
            "jvp_floor": jvp_floor,
            "causal_cos_floor": causal_cos_floor,
            "causal_var_floor": causal_var_floor,
        },
        "n_sites_total": len(site_curves),
        "n_sites_passed": len(passing_sites),
        "passing_sites": passing_sites,
        "gate_status": "PASSING_SITES_FOUND" if passing_sites else "CAPACITY_GATE_NOT_MET",
        "per_site": per_site,
    }


def evaluate_cheap_screening_combo_score(
    *,
    pair_geometry_da01: dict[str, dict[str, Any]],
    arena_results_da01: dict[str, Any],
    fresh_combinations: list[dict[str, str]],
) -> dict[str, Any]:
    """Evaluate retained cheap screening (`ordinary_adapter_sim` + `equal_rank_pca`, 0 JVPs) on fresh combos."""
    combos_res = arena_results_da01["combinations"]
    singles_res = arena_results_da01["singles"]
    y_pass = np.array([float(combos_res[c["combo_id"]]["verified_pass_rate"]) for c in fresh_combinations])
    y_syn_pass = np.array(
        [
            float(combos_res[c["combo_id"]]["verified_pass_rate"])
            - 0.5
            * (float(singles_res[c["a"]]["verified_pass_rate"]) + float(singles_res[c["b"]]["verified_pass_rate"]))
            for c in fresh_combinations
        ]
    )
    y_nll = np.array([float(combos_res[c["combo_id"]]["gold_nll_gain"]) for c in fresh_combinations])

    def _z(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)

    w_scores = np.array(
        [
            float(pair_geometry_da01[c["combo_id"]]["ordinary_adapter_sim"]["zeroshot_compat_score"])
            for c in fresh_combinations
        ]
    )
    p_scores = np.array(
        [
            float(pair_geometry_da01[c["combo_id"]]["equal_rank_pca"]["zeroshot_compat_score"])
            for c in fresh_combinations
        ]
    )
    # Parameter-free equal-weight standardized cheap screen: 0.5 * z(ordinary_adapter_sim) + 0.5 * z(equal_rank_pca)
    comb_screen = 0.5 * _z(w_scores) + 0.5 * _z(p_scores)

    out: dict[str, Any] = {"schema": "d_adapter02.cheap_screening_benchmark.v1", "n_fresh": len(fresh_combinations)}
    for name, vec in (
        ("ordinary_adapter_sim", w_scores),
        ("equal_rank_pca", p_scores),
        ("cheap_screen_sim_plus_pca", comb_screen),
    ):
        out[name] = {
            "pass_rho": round(spearman_rho(vec, y_pass), 6),
            "synergy_pass_rho": round(spearman_rho(vec, y_syn_pass), 6),
            "nll_gain_rho": round(spearman_rho(vec, y_nll), 6),
            "pass_regret": topk_combination_regret(vec, y_pass),
            "nll_regret": topk_combination_regret(vec, y_nll),
        }
    return out


def fit_and_audit_capacity_gated_local_transport(
    *,
    gate_report: dict[str, Any],
    local_jvp_cal: dict[str, dict[str, np.ndarray]],
    local_jvp_ho: dict[str, dict[str, np.ndarray]],
    fresh_combinations: list[dict[str, str]],
    arena_results_da01: dict[str, Any] | None = None,
    pair_geometry_da01: dict[str, dict[str, Any]] | None = None,
    max_sites_to_fit: int = 4,
    steps_d: int = 120,
) -> dict[str, Any]:
    """Fit local compact transport maps `D^(p, L)` STRICTLY ONLY at sites passing `evaluate_locality_capacity_gate`.

    If zero sites pass, fits ZERO maps and returns `status = SKIPPED_CAPACITY_GATE_NOT_MET`.
    """
    passing = list(gate_report["passing_sites"])
    if not passing:
        return {
            "schema": "d_adapter02.gated_local_transport.v1",
            "status": "SKIPPED_CAPACITY_GATE_NOT_MET",
            "n_sites_fitted": 0,
            "sites_fitted": [],
            "per_site_fidelity": {},
            "fresh_combination_screen_comparison": None,
        }

    # Rank passing sites strictly by causal logit norm * causal variance captured (no held-out arena peeking!)
    ranked_sites = sorted(
        passing,
        key=lambda sk: (
            float(gate_report["per_site"][sk]["at_max_rank"]["causal_delta_logit_norm"])
            * float(gate_report["per_site"][sk]["selected_rank_info"]["causal_logit_var_captured"])
        ),
        reverse=True,
    )[:max_sites_to_fit]

    unique_pairs = sorted({(c["a"], c["b"]) for c in fresh_combinations})
    per_site_fidelity: dict[str, Any] = {}
    pair_local_score: dict[tuple[str, str], list[float]] = {p: [] for p in unique_pairs}
    pair_shuf_score: dict[tuple[str, str], list[float]] = {p: [] for p in unique_pairs}

    for sk in ranked_sites:
        r_sel = int(gate_report["per_site"][sk]["selected_rank_info"]["selected_rank"])
        d_errs, id_errs, sh_errs, d_cos, id_cos, sh_cos = [], [], [], [], [], []
        min_smin, max_cond = 1e9, 0.0
        for pidx, (a, b) in enumerate(unique_pairs):
            Ja_cal = local_jvp_cal[sk][a][:, :r_sel, :r_sel]
            Jb_cal = local_jvp_cal[sk][b][:, :r_sel, :r_sel]
            Ja_ho = local_jvp_ho[sk][a][:, :r_sel, :r_sel]
            Jb_ho = local_jvp_ho[sk][b][:, :r_sel, :r_sel]

            fit_d = fit_intertwiner_d(Ja_cal, Jb_cal, steps=steps_d)
            fit_sh = fit_shuffled_intertwiner_controls(Ja_cal, Jb_cal, seed=5000 + pidx * 13, n_repeats=1)
            min_smin = min(min_smin, float(fit_d["sigma_min"]))
            max_cond = max(max_cond, float(fit_d["cond_number"]))

            ev_d = evaluate_intertwiner_heldout_jvp(fit_d["D"], Ja_ho, Jb_ho)
            ev_id = evaluate_intertwiner_heldout_jvp(np.eye(r_sel, dtype=np.float64), Ja_ho, Jb_ho)
            ev_sh = evaluate_intertwiner_heldout_jvp(fit_sh["shuffled_dir_d"]["D"], Ja_ho, Jb_ho)

            d_errs.append(ev_d["heldout_rel_comm_err"])
            id_errs.append(ev_id["heldout_rel_comm_err"])
            sh_errs.append(ev_sh["heldout_rel_comm_err"])
            d_cos.append(ev_d["heldout_tangent_cosine"])
            id_cos.append(ev_id["heldout_tangent_cosine"])
            sh_cos.append(ev_sh["heldout_tangent_cosine"])

            pair_local_score[(a, b)].append(-float(fit_d["rel_commutativity_err"]))
            pair_shuf_score[(a, b)].append(-float(fit_sh["shuffled_dir_d"]["rel_commutativity_err"]))

        per_site_fidelity[sk] = {
            "selected_rank": r_sel,
            "n_pairs": len(unique_pairs),
            "min_sigma_min": round(min_smin, 6),
            "max_cond": round(max_cond, 6),
            "intertwiner_d_ho_rel_err": round(float(np.mean(d_errs)), 6),
            "intertwiner_d_ho_cos": round(float(np.mean(d_cos)), 6),
            "identity_ho_rel_err": round(float(np.mean(id_errs)), 6),
            "identity_ho_cos": round(float(np.mean(id_cos)), 6),
            "shuffled_dir_d_ho_rel_err": round(float(np.mean(sh_errs)), 6),
            "shuffled_dir_d_ho_cos": round(float(np.mean(sh_cos)), 6),
            "beats_identity_and_shuffled_ho": bool(
                float(np.mean(d_cos)) > float(np.mean(id_cos)) + 1e-4
                and float(np.mean(d_cos)) > float(np.mean(sh_cos)) + 1e-4
            ),
        }

    screen_comp: dict[str, Any] | None = None
    if arena_results_da01 is not None and pair_geometry_da01 is not None:
        combos_res = arena_results_da01["combinations"]
        y_pass = np.array([float(combos_res[c["combo_id"]]["verified_pass_rate"]) for c in fresh_combinations])
        y_nll = np.array([float(combos_res[c["combo_id"]]["gold_nll_gain"]) for c in fresh_combinations])
        v_local = np.array([float(np.mean(pair_local_score[(c["a"], c["b"])])) for c in fresh_combinations])
        v_shuf = np.array([float(np.mean(pair_shuf_score[(c["a"], c["b"])])) for c in fresh_combinations])
        v_sim = np.array(
            [
                float(pair_geometry_da01[c["combo_id"]]["ordinary_adapter_sim"]["zeroshot_compat_score"])
                for c in fresh_combinations
            ]
        )
        v_pca = np.array(
            [
                float(pair_geometry_da01[c["combo_id"]]["equal_rank_pca"]["zeroshot_compat_score"])
                for c in fresh_combinations
            ]
        )
        screen_comp = {
            "local_gated_d_pass_rho": round(spearman_rho(v_local, y_pass), 6),
            "local_gated_d_nll_rho": round(spearman_rho(v_local, y_nll), 6),
            "shuffled_dir_local_d_pass_rho": round(spearman_rho(v_shuf, y_pass), 6),
            "shuffled_dir_local_d_nll_rho": round(spearman_rho(v_shuf, y_nll), 6),
            "ordinary_adapter_sim_pass_rho": round(spearman_rho(v_sim, y_pass), 6),
            "equal_rank_pca_nll_rho": round(spearman_rho(v_pca, y_nll), 6),
            "contrast_local_d_vs_shuffled_nll": paired_bootstrap_spearman_contrast(v_local, v_shuf, y_nll, n_boot=1000),
            "contrast_local_d_vs_sim_pass": paired_bootstrap_spearman_contrast(v_local, v_sim, y_pass, n_boot=1000),
            "contrast_local_d_vs_pca_nll": paired_bootstrap_spearman_contrast(v_local, v_pca, y_nll, n_boot=1000),
        }

    return {
        "schema": "d_adapter02.gated_local_transport.v1",
        "status": "FITTED_AT_GATED_SITES",
        "n_sites_fitted": len(ranked_sites),
        "sites_fitted": ranked_sites,
        "per_site_fidelity": per_site_fidelity,
        "fresh_combination_screen_comparison": screen_comp,
    }
