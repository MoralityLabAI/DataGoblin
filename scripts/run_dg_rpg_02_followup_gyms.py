"""Execute all four priority CPU follow-up gyms for DG-RPG-02 and save receipt bundle."""

from __future__ import annotations

import json
import time
from pathlib import Path

from datagoblin.training_gym.dg_rpg_02.followup_gyms import run_all_priority_followup_gyms


def main() -> None:
    t0 = time.time()
    res = run_all_priority_followup_gyms()
    dt = time.time() - t0
    out = Path("reports/dg_rpg_02/followup_gyms_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sha = res["followup_bundle_sha256"][:16]
    print(f"Completed all 4 priority CPU gyms in {dt:.2f}s | bundle_sha={sha}")

    g1 = res["gyms"]["correlated_blindspot_bellman_sweep"]
    print("\n=== GYM 1: CORRELATED BLINDSPOT BELLMAN ===")
    print("R3 predictions exact match:", g1["all_r3_predictions_exact_match"])
    print("H1 exact B3 threshold:", g1["h1_exact_b3_reject_branch_threshold"])
    shk = g1["shock_matched_eps1_quarter_comparison"]
    print(
        "Shock eps1=1/4 H1 vs H2:",
        f"H1_2acc={shk['H1_two_accept_fp_likelihood']} (opt={shk['H1_persistent_B3']['optimal_first_action']} {shk['H1_persistent_B3']['optimal_value']})",
        f"| H2_2acc={shk['H2_two_accept_fp_likelihood']} (opt={shk['H2_iid_B3']['optimal_first_action']} {shk['H2_iid_B3']['optimal_value']})",
    )
    print("H4 sample (rho=1/4):")
    for r in g1["h4_second_grader_correlation_sweep"]:
        if r["rho"] == "1/4":
            print(
                f"  gamma={r['gamma_second']}: B2=({r['B2_opt_first']}, {r['B2_opt_val']}) "
                f"B3=({r['B3_opt_first']}, {r['B3_opt_val']}, audit_reg={r['B3_audit_only_regret']})"
            )

    g2 = res["gyms"]["dg2_002_partition_lattice_enumeration"]
    print("\n=== GYM 2: REVOCATION PARTITION LATTICES ===")
    print("XOR 2-root all registered match:", g2["xor_2root_all_registered_match"])
    for r in g2["xor_2root_control_sweep"]:
        print(f"  q={r['q']}: obs={r['observed_exact_min_regret']} match={r['matches_registered_table']}")
    print("Theorem C total violations:", g2["theorem_c_total_violations_across_all_lattices"])
    k3h = g2["k3_threshold_half_lattice"]
    print(
        f"k=3 thresh 1/2: action_floor={k3h['action_floor_min_zero_regret_states']} < "
        f"value_floor={k3h['value_floor_quotient_size']} | marginal_only_regret={k3h['marginal_only_regret']}"
    )
    print("k=3 XOR B_8=4140 min_regret_by_k:", g2["xor_3root_full_b8_lattice"]["min_regret_by_state_count"])

    g3 = res["gyms"]["coprime_depth_alias_and_tied_vs_untied_kappa_cpu"]
    print("\n=== GYM 3: COPRIME DEPTH ALIAS & KAPPA ===")
    for sname, sdata in g3["part_a_2d_root_alias_map"].items():
        print("Stratum:", sname)
        for rname, rdata in sdata["regimes"].items():
            print(
                f"  {rname:20s}: aliases={rdata['alias_index_counts']} "
                f"OOD={rdata['ood_acc_by_K']} kappa={rdata['mean_early_kappa']}"
            )
    print("Part B 8D Tied vs Untied:")
    for arm, d in g3["part_b_8d_tied_vs_untied_aggregate"].items():
        print(f"  {arm:30s}: {d}")
    print("Part B Kappa:", g3["part_b_gradient_coherence_kappa"])
    print("Part C Noncommuting SO(3):", g3["part_c_noncommuting_so3_gauge_alias_witness"])

    g4 = res["gyms"]["test_shuffled_negative_control_gate"]
    print("\n=== GYM 4: LOSS INCOMPATIBILITY & SHUFFLE GATE ===")
    print("Wide angle alias-breaking control:", g4["wide_angle_alias_breaking_control"])
    print("Joint grid (shared vs state-specific OOD acc):")
    for row in g4["joint_lam_s_lam_r_grid"]:
        print(
            f"  s={row['lam_s']:.2f}, r={row['lam_r']:.2f}: "
            f"shared={row['shared_readout_mean_ood_acc']:.4f} vs state_spec={row['state_specific_readout_mean_ood_acc']:.4f}"
        )
    for wrow in g4["weight_sweep_with_shuffle_gate"]:
        compact = {k: (v["mean_ood_acc"], v["shuffle_gap_gate_accept"]) for k, v in wrow["arms"].items()}
        print(f"Weight {wrow['aux_weight']}: {compact}")


if __name__ == "__main__":
    main()
