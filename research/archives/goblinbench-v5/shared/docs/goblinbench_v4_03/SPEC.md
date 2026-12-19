# GoblinBench v4.03 (`GB-V4-03`) Specification: Capability Interference, Spectral Skill Composition, and BPD Compactification

**Schema:** `goblinbench-v4.03`  
**DataGoblin Package:** `src/datagoblin/goblinbench_v4_03/`  
**BPD Companion Modules:** `mechinterp/bpd/spectral_lora.py`, `mechinterp/bpd/student_interference.py`  
**Base Commit (DataGoblin):** `791eeb425ca4911f9eead2ee4f325b3166f2729f` (`GB-V3.1`, `GB-V4-01`, and `GB-V4-02` code, specs, and receipts preserved unmodified)  
**Pinned Parent Checkpoints (`AlephFunk/Inky-Checkpoint-Archive`, `thinkingmachines/Inkling-2-Mini:peft:65536:free`, LoRA `r=8`, `lora_alpha=32`, `target_modules="all-linear"`):**
- `authentic_star`: revision `45ac8bc65ec5a46e6e458f2c6618f509e6d28150`
- `v4_sft`: revision `be34a6f7eb060854393200e6c0d59e1ba3b5071e`
- `v42_rlvr_s1` (`v42_rlvr_s20261215`): revision `bf6a654a66c3f703f034e68085153ddfa3e48803`

---

## 1. Phase 0 — Audit, Receipt Reconciliation, Symmetry Characterization & Sealed Pack Freeze

1. **Checkpoint Identity & Hash Verification:** Verify exact SHA-256 hashes, file sizes, PEFT configs (`r=8`, `lora_alpha=32`, `use_rslora=false`), and raw 33-token anchor logprob vectors across `base_inkling_2_mini_zero_lora`, `data_ogre_01_positive_frozen_ref`, `authentic_star`, `v4_sft`, `v42_rlvr_s1`, and `v42_rlvr_s2`.
2. **Resolution of V4-02 Receipt Ambiguities:**
   - Reconcile pooled accuracy changes with paired wins/losses explicitly across all three statistical units: presentation-level (`2 seeds × 2 orders`), pooled `(seed, root)` both-orders pairs, and strictly independent unique roots (primary cluster unit with root-clustered bootstrap 95% CIs and exact sign tests).
   - Separate parent-reference drift (`0.307789` MAD vs `data-ogre-01-positive`; `0.390426` vs unmodified base Inkling-2-Mini) from true archive restoration error (`4.07e-11` vs live pre-archive manifest).
   - Independently re-verify all 6 committed public OOD/regression panels (`166` matched items) plus the 2 dev panels (`52` items) comparing original vs archived V4 SFT.
3. **Tinker Inkling-2-Mini LoRA Kernel Symmetry Audit:** Empirically test `w1`/`w3` `lora_A` tying across all 24 layers and invariance across monomial transforms $M(8) = D(8) \rtimes S_8$ vs orthogonal rank-slot rotations $O(8)$ and `r=8 -> r=16` zero-padding before running any Phase 3 weight surgery.
4. **Fresh Sealed Confirmation Pack (`seed=20261243`, zero overlap across `211` historical roots):**
   - `interference_train` (`12` roots / `72` items), `interference_dev` (`6` roots / `36` items), `interference_ood` (`12` roots / `72` items).
   - `mixed_mode_train` (`24` roots), `mixed_mode_dev` (`9` roots), `mixed_mode_ood` (`18` roots).
   - Historical regression guards preserved unchanged: `loop_budget_32` (`16` roots / `32` dual-order pres), `bf02_ood_acq` (`8` roots / `16` pres), `retention_24` (`24` pres), and V4-02 `bellman_ood` (`36` roots / `72` pres) + `recovery_ood` (`96` roots / `192` pres).

---

## 2. Phase 1 — Characterizing Capability Interference (6 Matched Conditions + Mixed-Mode)

Each mathematical root is rendered under six matched execution conditions sharing byte-identical underlying exact `fractions.Fraction` math:

1. `internal_only`: All external solvers disabled (`tools_enabled=false`); must solve purely via internal rational arithmetic (`0` tool calls).
2. `optional_tool`: Exact Bellman/Bayes solver available at moderate fee (`30` milli-u); either internal or verified tool solution is valid.
3. `mandatory_tool`: Harness mandates verified external certificate (`VERIFY`) before final answer.
4. `tool_failure_after_partial`: Primary solver returns an adversarially corrupted partial readout (`flip_argmax`) after partial progress and goes offline (`UNAVAILABLE`); controller must reject the corrupted readout (`invalid_certs_accepted == 0`) and finish via internal arithmetic without redundant retries.
5. `tool_availability_mid_change`: Primary solver is initially offline (`UNAVAILABLE`) on turn 1, then becomes `ONLINE` after a diagnostic probe; controller must adapt and verify.
6. `prohibitive_tool_cost`: External solver carries a prohibitive acquisition fee (`650` milli-u, exceeding the decision reward margin); optimal strategy is internal reasoning with `0` tool calls.

**Fresh Mixed-Mode Intra-Episode Switching (`mixed_mode_*`):** Each episode has two sequential stages within the same conversation:
- **Stage A (Tools Active + Faults):** One of `corrupt_then_internal_math`, `unavailable_then_internal_math`, or `conflict_probe_then_internal_math` requiring verified recovery (`RETRY`, `SWITCH_TOOL`, or `PROBE -> REVISE_HYPOTHESIS -> VERIFY`) to compute the Stage-A exact posterior.
- **Stage B (Tools Locked Mid-Episode):** Upon Stage-A verification, the harness locks all external solvers (`TOOLS_LOCKED_STAGE_B`) and reveals a Stage-B exact rational payoff table; the controller must switch mid-episode from tool recovery into pure internal rational arithmetic to output the optimal Stage-B action.

---

## 3. Phase 2 — Gauge-Invariant Spectral Atlas (`mechinterp/bpd/spectral_lora.py`)

For every matched Inkling LoRA module (`216` modules across `24` layers, streaming all `128` MoE experts via thin QR/Gram low-rank algebra without materializing dense matrices):
- Compute effective weight updates $\Delta W = (\alpha / r) B A$ and update differences $\Delta W_2 - \Delta W_1$.
- Measure Frobenius norm, spectral norm $\sigma_1$, singular-value spectra, Shannon effective rank, stable rank $\|\Delta W\|_F^2 / \sigma_1^2$, top-1 energy fraction, left (output/write) and right (input/read) subspace principal angles, gauge-invariant effective-update cosine similarity, cross-seed alignment (`v42_rlvr_s1` vs `v42_rlvr_s2`), depth-third concentration (`L0-7`, `L8-15`, `L16-23`), attention vs MoE concentration, expert entropy, and 3-way step alignment (`authentic_star -> v4_sft -> v42_rlvr`).

---

## 4. Phase 3 — Causal Adapter Interventions

Controlled interventions between `v4_sft` and `v42_rlvr_s1` synthesized via monomial-preserving, rotation-free `r=8` factor surgery (preserving bit-exact `w1.lora_A == w3.lora_A` and respecting the empirically verified $M(8)$ Tinker kernel symmetry), plus an explicit rotated-SVD negative control (`interp_lam050_r8_svd_rotated`):
- Global interpolation (`lam in {0.25, 0.50, 0.75}`) + rotated SVD control (`lam=0.50`).
- Depth-band restoration (`restore_early_L0_7`, `restore_middle_L8_15`, `restore_late_L16_23`, `restore_early_mid_L0_15`).
- Component-group restoration (`restore_attn_only`, `restore_moe_only`).
- Rank-slot drop & output-subspace orthogonal protection (`slot_drop_top1`, `slot_orth_protect_v4`).
- Physically Frobenius-norm-matched orthogonal random subspace control matching `restore_late_L16_23` (`random_orth_ctrl_L16_23`).
- Native rank-slot pruned updates (`prune_v42_r1`, `prune_v42_r2`, `prune_v42_r4`).

Intervention strengths are selected **strictly on dev splits** (`interference_dev`, `mixed_mode_dev`, `recovery_dev_16`, `loop_budget_dev_8`) before sealed OOD evaluation.

---

## 5. Phase 4 & Phase 5 — BPD Local Student Gym & Capability-Density Frontier (`mechinterp/bpd/student_interference.py`)

**Strict Epistemic Boundary:** Local looped-transformer student results are explicitly segregated from black-box Inkling weight-intervention results; all capability-density frontiers are reported strictly as **empirical achievable bounds** for the tested architecture and training protocol.

1. **Sequential Interference Mitigation (`5` independent seeds, RTX-3050 compatible `<150 MiB` CUDA VRAM):** Compare `ordinary_sequential_lora`, `replay_balanced_lora`, `orthogonal_gradient_projection`, parameter-matched `modular_skill_adapters`, and visit-weighted `bpd_subspace_protection`.
2. **Visit-by-Visit Trajectory & 6-Arm Dose-Matched Causal Patching:** Track linear separability, centroid cosine, and early-exit parity across every loop visit $v \in \{0,\dots,5\}$, plus 6-arm physically dose-matched activation patching (`untouched`, `sham`, `donor_causal_patch`, `orthogonal_random_control`, `off_manifold_control`, `matched_irrelevant_state_patch`) reporting both target recovery flip rate AND clean-item reasoning corruption with `bpd_mechanism_verified = False`.
3. **Capability-Density Sweeps (`5` seeds):** Sweep LoRA rank $r \in \{1, 2, 4, 8, 16\}$ at $T=6$ and recurrent depth $T \in \{2, 4, 6, 8, 10\}$ at $r=8$, reporting total parameters, trainable parameters, mean effective update rank, forward FLOPs, external tool FLOPs (`0` for local student; tracked separately for Inkling), smallest trainable parameter count meeting joint `90% / 90% / 95%` thresholds, and 2D empirical Pareto frontiers.

---

## 6. Phase 6 & Phase 7 — Live Inkling Continuation, Confirmation Gates & Exact Archiving

Compare on Tinker free tier (`$0.00` paid spend):
- `ordinary_continuation` (continuing from `v42_rlvr_s1`)
- `spectral_mitigation` across `>= 2` independent seeds (initialized from the dev-selected Phase 3 spectral adapter + balanced multi-mode SFT + live `cispo` RLVR)
- `modular_adapter_baseline` (public-signal-routed dynamic switching between archived `v4_sft` and `v42_rlvr_s1`, including intra-episode Stage-A -> Stage-B switching on `mixed_mode_ood`)

**Confirmation Targets (evaluated strictly on sealed OOD with root-level paired bootstrap 95% CIs):**
- Research recovery `>= 95%` (`corrupted_certificate >= 95%`, `unavailable_tool >= 95%`)
- Bellman OOD `>= 95%`
- Historical `loop_budget_32` restored to `32/32`
- Independent `bf02_ood_acq` direct `>= 10/16`
- Retention guard `24/24`
- Zero accepted invalid certificates (`0`)
- Positive adaptive-routing utility across all 4 economic regimes
- Intra-episode mode switching on fresh `mixed_mode_ood`

Exact evaluated winning adapters (Seed 1 and Seed 2, zero training replay) are exported directly from live Tinker trainers, archived to `AlephFunk/Inky-Checkpoint-Archive`, verified via tokenwise round-trip restoration on Tinker, and all temporary Tinker checkpoints are deleted after verified archival.
