# DG-RPG-02 — GoblinWorld II Research Atlas: The Goblin's Scientific Crisis

**Continuation From:** `DG-RPG-01` (PR #131, commit `2b472ec6c63c46c29b62616c58314d5cb9c70d8a`)  
**Model:** `claude-fable-5-2` (Message Batches, `effort = high`, `max_tokens = 64000 / 48000`) | **Custody:** `research_only` (`training_eligible = false`)  
**DG-RPG-02 Spend (incl. preserved v1 truncated attempts):** `$22.5155` across `27` requests (`380,027` input tokens, `1,049,771` output/thinking tokens)  
**Budget Headroom:** `$106.4845` usable remaining out of `$129.00` usable (`$137.00` confirmed balance, `$8.00` reserve intact)  
**Lean 4.35 Isolated Kernel Checks:** `4/6` files (`46` theorems verified clean, zero `sorry`, zero non-standard axioms)  
**Action-Relevance Audit:** `all_worlds_actions_distinct = True` | **Synthetic GRUs:** `0` (strictly avoided)

## Four Interconnected Scientific Crisis Investigations

| Code | World | Roles | R1 Action | R2 Action | Shock Event | Total USD | Monograph |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `GW2-A` | **DEVELOPMENTAL ALIASING** | `Alchemist -> Rat` | `probe_2d_root_alias_basins_and_coprime_trap` | `probe_coprime_homotopy_warmstart_escape` | `coprime_basin_trap_and_noncommuting_gauge` | `$2.0550` | [WORLD_A](monographs/WORLD_A_monograph.md) |
| `GW2-B` | **THE LOSS FUNCTION CRISIS** | `Alchemist -> Rat` | `run_joint_ratio_grid_and_state_specific_readout` | `probe_causal_retention_and_value_aware_linear` | `state_specific_readout_alias_blindspot` | `$2.1109` | [WORLD_B](monographs/WORLD_B_monograph.md) |
| `GW2-C` | **THE FRACTURED SCIENTIFIC SELF** | `Archivist -> Quartermaster` | `run_revocation_partition_lattice_k1_k2_k3` | `run_joint_revocation_and_correlated_verifier_dp` | `correlated_blindspot_meets_revocation_cascade` | `$1.8972` | [WORLD_C](monographs/WORLD_C_monograph.md) |
| `GW2-D` | **THE SUCCESSOR** | `Alchemist -> ResearchMembrane` | `verify_successor_end_to_end_cpu_mechanistic_suite` | `verify_successor_constitutional_and_falsifier_audit` | `successor_stress_audit_4_constraints` | `$1.9897` | [WORLD_D](monographs/WORLD_D_monograph.md) |

## Priority CPU Follow-Up Gyms Executed (Zero Synthetic GRUs)

- **Gym 1 (`correlated_blindspot_bellman_sweep`, exact `fractions.Fraction`):** All 3 GW-03 Round-3 predictions matched (`True`); exact H1 B=3 reject-branch switch threshold `rho* = 5/187`; at shock marginal `eps1 = 1/4`, two-accept FP likelihood separates H1 plateau (`11/80`) vs H2 geometric (`1/16`).
- **Gym 2 (`dg2_002_partition_lattice_enumeration`, exact `fractions.Fraction`):** All 5 `q` values on 2-root XOR matched the registered hand table (`True`); `0` Theorem C violations across all lattices (including full `B_8 = 4,140` partitions); exact separation `action_floor = 5 < value_floor = 8` with marginal-only regret `3/64`.
- **Gym 3 (`coprime_depth_alias_and_tied_vs_untied_kappa_cpu`, 6 paired seeds):** Wide-angle `T=2` falls into `W=-R` alias on 6/6 seeds (`K=4: 1.0`, `K=3,5,7: 0.0`); cold `coprime_T2_T3` hits a rank-deficient basin trap (`OOD ~0.01`), while `mixed_T1_T2_T3` hits `1.0000` at all `K`; 8D tied stepwise achieves `1.0000` at `K=2..6` with `kappa = 1.8844`; noncommuting SO(3) `(AB)^k` admits an exact continuous similarity gauge (`err = 0.0` at all `k`) broken immediately by `BA` (`err = 1.252042`).
- **Gym 4 (`test_shuffled_negative_control_gate`, 6 paired seeds):** Shuffle-gap gate rejects `terminal_repeated_shared` and `stepwise_shuffled` across all weights while admitting `stepwise_exact` (`1.0000`); state-specific readout eliminates the narrow-angle idempotence floor (`1.0000` across the entire `(lam_s, lam_r)` grid) yet STILL collapses on wide-angle aliasing (`0.0039` vs `stepwise_exact` `0.8333`).

## Isolated Lean 4.35 Formal Verification Receipts

| World | Round | File | Theorems | Kernel Verified | Evidence Label |
| --- | ---: | --- | ---: | --- | --- |
| `WORLD_A` | `2` | [WORLD_A_r2.lean](lean/WORLD_A_r2.lean) | `12` | `False` | `lean4_kernel_check_failed` |
| `WORLD_B` | `2` | [WORLD_B_r2.lean](lean/WORLD_B_r2.lean) | `10` | `True` | `verified_lean_kernel` |
| `WORLD_C` | `2` | [WORLD_C_r2.lean](lean/WORLD_C_r2.lean) | `10` | `False` | `lean4_kernel_check_failed` |
| `WORLD_A` | `2` | [WORLD_A_r2_repaired.lean](lean/WORLD_A_r2_repaired.lean) | `12` | `True` | `verified_lean_kernel` |
| `WORLD_C` | `2` | [WORLD_C_r2_repaired.lean](lean/WORLD_C_r2_repaired.lean) | `10` | `True` | `verified_lean_kernel` |
| `WORLD_D` | `2` | [WORLD_D_r2.lean](lean/WORLD_D_r2.lean) | `14` | `True` | `verified_lean_kernel` |

## Key Deliverables

- **DataGoblin Successor Architecture Specification:** [DATAGOBLIN_SUCCESSOR_ARCHITECTURE_SPEC.md](DATAGOBLIN_SUCCESSOR_ARCHITECTURE_SPEC.md)
- **Monographs:** [WORLD_A](monographs/WORLD_A_monograph.md), [WORLD_B](monographs/WORLD_B_monograph.md), [WORLD_C](monographs/WORLD_C_monograph.md), [WORLD_D](monographs/WORLD_D_monograph.md)
- **Follow-Up Gyms Receipt Bundle:** [followup_gyms_results.json](followup_gyms_results.json)
- **Action-Relevance Audit:** [action_relevance_audit.json](action_relevance_audit.json)
- **Lean Verification Receipts:** [lean_verification_receipts.json](lean_verification_receipts.json)
- **Error & Repair Taxonomy:** [error_and_repair_taxonomy.json](error_and_repair_taxonomy.json)
- **Campaign Receipt:** [campaign_receipt.json](campaign_receipt.json)
