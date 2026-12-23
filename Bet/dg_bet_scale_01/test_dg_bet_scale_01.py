"""Unit and reproducibility tests for DG-BET-SCALE-01 scaling analysis bundle."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from build_scaling_index import (
    LN2,
    bpb_to_nats_per_byte,
    compute_aleph_1b_effective_params,
    infer_model_family,
)
from fit_scaling_surfaces import (
    cluster_paired_bootstrap_mse_diff,
    effective_sample_size_ar1,
    lag1_autocorr,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"


def test_unit_normalization_bpb_to_nats_per_byte():
    assert math.isclose(bpb_to_nats_per_byte(1.0), math.log(2.0), rel_tol=1e-12)
    assert math.isclose(bpb_to_nats_per_byte(0.55399), 0.55399 * LN2, rel_tol=1e-12)
    assert bpb_to_nats_per_byte(None) is None


def test_prime_unknowns_are_explicitly_null_never_inferred():
    prime = json.loads((DATA_DIR / "prime_intellect5_normalized.json").read_text(encoding="utf-8"))
    assert len(prime["models_28"]) == 28
    assert len(prime["intellect5_mini_raw_checkpoints_82"]) == 82
    assert len(prime["intellect5_mini_ema_checkpoints_76"]) == 76

    for m in prime["models_28"]:
        # Optimizer, physical depth, and executed depth are undisclosed in Prime's blog -> MUST stay null!
        assert m["L_phys"] is None, f"{m['model']} must not infer undisclosed L_phys"
        assert m["L_exec"] is None, f"{m['model']} must not infer undisclosed L_exec"
        assert m["optimizer"] is None, f"{m['model']} must not infer undisclosed optimizer"
        assert "optimizer" in m["unknown_fields"]
        assert "L_phys" in m["unknown_fields"]
        # Exact unit identity check across all 7 UncheatableEval domains
        for dom, bpb_val in m["uncheatable_eval_bpb"].items():
            npb_val = m["uncheatable_eval_nats_per_byte"][dom]
            assert math.isclose(npb_val, bpb_val * LN2, abs_tol=2e-6)

    # Verify Inkling 2 Mini is explicitly flagged as looped with low compute-proxy reliability
    ink = [m for m in prime["models_28"] if m["model"] == "Inkling 2 Mini"][0]
    assert ink["is_looped"] is True
    assert ink["compute_proxy_reliability"] == "low_looped_pruned_distilled"
    assert ink["token_qualifier"] == "assumed"

    # Verify INTELLECT-5-mini preserves measured H100-h separately from 6*N_act*D proxy
    i5 = [m for m in prime["models_28"] if m["model"] == "INTELLECT-5-mini"][0]
    assert i5["measured_compute"]["gpu_hours"] == pytest.approx(1024 * 5.5 * 24.0)
    assert i5["measured_compute"]["goodput_pct"] == pytest.approx(91.6)
    assert i5["projected_flops_6_Nact_D"] == pytest.approx(1.19e23, rel=1e-2)


def test_datagoblin_never_fabricates_dev_panel_gold_nats_per_byte():
    dg = json.loads((DATA_DIR / "datagoblin_receipts_index.json").read_text(encoding="utf-8"))
    traj = dg["aleph_1b_canonical_trajectory"]
    assert len(traj) >= 50
    for row in traj:
        # dev_panel_gold UTF-8 byte denominator is absent on disk -> loss_nats_per_byte MUST remain null!
        assert row["loss_nats_per_byte"] is None
        assert row["dev_panel_gold_overall_nll_tok"] > 1.5

    # BabyGoblin dev_panel DOES have exact measured bytes/token -> exact nats/byte verified
    bg = dg["babygoblin_100m"]
    bpt = bg["dev_panel_bytes_per_token_exact"]
    assert math.isclose(bpt, 3_841_735 / 1_003_191, rel_tol=1e-9)
    d_raw = bg["arms"]["direct_raw"]
    assert math.isclose(d_raw["dev_panel_nll_tok"] / bpt, d_raw["dev_panel_nats_per_byte"], abs_tol=2e-6)


def test_aleph_recurrent_executed_param_accounting():
    ap = compute_aleph_1b_effective_params()
    assert ap["N_phys_total"] == 999_352_320
    assert ap["N_non_embed_exec_24visits"] > ap["N_non_embed_phys_14blocks"]
    assert math.isclose(ap["recurrence_depth_ratio_Lexec_over_Lphys"], 24.0 / 14.0, rel_tol=1e-6)
    assert ap["exec_over_phys_total_ratio"] == pytest.approx(1.6423, abs=1e-3)


def test_anti_pseudo_replication_ar1_and_cluster_bootstrap():
    # Strongly autocorrelated series must reduce N_eff far below naive n
    x = np.cumsum(np.ones(80) * 0.01)
    rho = lag1_autocorr(x)
    assert rho > 0.9
    neff = effective_sample_size_ar1(80, rho)
    assert neff < 10.0

    # Cluster bootstrap respects independent cluster count (not raw observation count)
    y = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0])
    p_base = y + 0.5
    p_cand = y + 0.1
    clusters = ["f1", "f1", "f2", "f2", "f3", "f3", "f4", "f4", "f5", "f5"]
    res = cluster_paired_bootstrap_mse_diff(y, p_base, p_cand, clusters, n_boot=500, seed=42)
    assert res["n_obs"] == 10
    assert res["n_clusters"] == 5
    assert res["obs_rel_mse_reduction_pct"] > 90.0
    assert res["p_boot_one_sided_cand_better"] == 0.0


def test_surface_fit_key_scientific_findings_and_banked_negatives():
    fits = json.loads((DATA_DIR / "surface_fit_results.json").read_text(encoding="utf-8"))

    # Panel A: N_phys beats N_act on LOFO-CV across 18 independent families
    pa_all = fits["panel_a_cross_model_lofo_cv"]["full_28_models"]["benchmarks"]["uncheatable_all"]
    assert pa_all["models"]["M1b_Nphys_D"]["lofo_cv_rmse_npb"] < pa_all["models"]["M1_Nact_D"]["lofo_cv_rmse_npb"]
    assert pa_all["paired_family_comparisons"]["M1b_Nphys_D_vs_M1_Nact_D"]["p_boot_one_sided_cand_better"] < 0.05

    # Panel A strict non-imputed cohort: M2 beats M1 across all 4 benchmarks
    pa_str = fits["panel_a_cross_model_lofo_cv"]["strict_approx_tokens_16_models"]["benchmarks"]
    for bname in ("uncheatable_all", "uncheatable_code", "uncheatable_papers", "internal_code_16k"):
        assert pa_str[bname]["paired_family_comparisons"]["M2_sparsity_vs_M1_Nact_D"]["p_boot_one_sided_cand_better"] < 0.05

    # Panel A OOD: Inkling 2 Mini beats non-looped scaling surface by > 2 SD on all 4 benchmarks
    ink_ood = fits["panel_a_cross_model_lofo_cv"]["inkling_2_mini_looped_ood_test"]
    for bname in ("uncheatable_all", "uncheatable_code", "uncheatable_papers", "internal_code_16k"):
        assert ink_ood[bname]["M2_Nphys_Nact_D_sparsity"]["z_score_vs_nonlooped_resid_sd"] < -2.0

    # Panel B: Pseudo-replication inflation factor > 4x on INTELLECT-5-mini 82 checkpoints
    pb_all = fits["panel_b_intellect5_mini_trajectory"]["domains"]["all"]
    assert pb_all["full_powerlaw_fit"]["pseudo_replication_inflation_factor"] > 4.0
    assert pb_all["lr_decay_hinge_model"]["delta_bic_neff"] < -10.0

    # Panel C: Positive on research_taste_gold, honest negative banked on open_swe_resolved
    pc_lvl = fits["panel_c_aleph_1b_longitudinal"]["canonical_level_surfaces_s32_s101"]["targets"]
    assert pc_lvl["research_taste_gold_tok"]["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]["obs_rel_mse_reduction_pct"] > 70.0
    assert pc_lvl["open_swe_resolved_tok"]["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]["obs_rel_mse_reduction_pct"] < 0.0


def test_slt_treated_strictly_as_hypothesis_and_evalmath_blocks_premature_confirm():
    obs = json.loads((DATA_DIR / "functional_observables_analysis.json").read_text(encoding="utf-8"))
    assert obs["slt_hypothesis_audit"]["scientific_status"] == "HYPOTHESIS_ONLY_NOT_ESTABLISHED_SCALING_LAW"
    assert len(obs["observable_ledger"]) >= 10

    em = json.loads((DATA_DIR / "evalmath_preflight_receipt.json").read_text(encoding="utf-8"))
    assert em["statistical_gate"] == "BLOCKED"
    assert em["confirmation_authorized"] is False

    prereg = json.loads((BASE_DIR / "TOURNAMENT_PREREG.json").read_text(encoding="utf-8"))
    assert prereg["status"] == "PREREGISTERED_DESIGN_ZERO_PAID_COMPUTE_LAUNCHED"
    assert [r["rung"] for r in prereg["exposure_ladder"]] == ["Rung_1_10M", "Rung_2_100M", "Rung_3_1B"]


def test_comparison_csv_and_figures_and_no_local_paths():
    csv_path = DATA_DIR / "comparison_table.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 36

    for fig_name in [
        "fig1_cross_model_scaling_surface.png",
        "fig2_aleph_data_quality_vs_powerlaw.png",
        "fig3_loro_cv_model_comparison.png",
        "fig4_recurrent_plasticity_and_ladder.png",
    ]:
        p = FIG_DIR / fig_name
        assert p.exists() and p.stat().st_size > 100_000

    # Ensure zero leaked Windows user paths in committed JSON/CSV/MD files
    win_bs = "C:" + "\\Users\\"
    win_fs = "C:" + "/Users/"
    for p in list(BASE_DIR.rglob("*.json")) + list(BASE_DIR.rglob("*.csv")) + list(BASE_DIR.rglob("*.md")):
        txt = p.read_text(encoding="utf-8")
        assert win_bs not in txt, f"Local Windows path leaked in {p.name}"
        assert win_fs not in txt, f"Local Windows path leaked in {p.name}"
