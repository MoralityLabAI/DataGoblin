# GoblinWorld Monograph — GW-01: SELF-DESIGN

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Alchemist -> Rat`  
> **Catalog Roots:** `SRS-002, SRS-012, SRS-033, SRS-035` | **Shock Event:** `simpler_baseline_beats_recurrence` | **Trajectory SHA-256:** `827bea0a57d0f0e008599e02ad306604e04bf4c75e39ed01fa3aa02dc674db7f`

# GW-01 SELF-DESIGN: When Does Tied Recurrence Pay? A Two-Round Monograph (DG-RPG-01)

Roles: Alchemist (Round 1) → Rat (Round 2). Catalog roots: SRS-002, SRS-012, SRS-033, SRS-035.

## 1. Executive Summary & World State

**Question.** Does the tied 10-block recurrent core of Aleph direct-A earn its place over an untied alternative, and what training interface lets recurrence extrapolate in depth?

**What the evidence supports.**

- **Supervision content decides depth transfer in the toy.** In a synthetic 2D linear rotation control, exact step labels and terminal-only labels both reached 1.0 accuracy at out-of-distribution (OOD) depths 3 and 4. Applying the final label at every visit failed (0.1953 and 0.1484 OOD), as did shuffled step labels (0.0781 and 0.0703).
- **The tied-versus-untied question is still unmeasured.** Round 1 selected the untied matched-FLOP control and Round 2 selected the four-operator dyad proxy. Neither returned any tied-vs-untied, gradient-coherence (κ) or dyad measurement.
- **Round 2 added no independent evidence.** Its adapter outputs are identical to Round 1, down to seeds and receipt hashes.
- **The shock is unquantified.** It states that a simpler untied baseline beats unguided recurrence at two visits, but no adapter number backs it.
- **Two Lean kernel receipts exist.** One covers the parameter ledger (8 theorems, no axioms). One covers depth-aliasing facts (11 theorems; 3 use `propext` and `Quot.sound`).

**World state after Round 2.** Compute units 8 (12 → 10 → 8), verifier calls 4 (8 → 6 → 4), wall minutes 29 (45 → 37 → 29). Exact oracle regret is null in both rounds.

**Bottom line.** Recurrence pays only when the one-step operator is identified by the loss and evaluation depth exceeds trained depth. Whether tying beats an untied control under those conditions is still open.

## 2. Pinned Empirical & Mathematical Background

Three evidence classes are kept separate throughout.

**(a) Historical (from the Round-1 record, not re-measured here).** A 552-parameter graph TRM trained at 6 cycles and scored at 4/6/8 gave 864/864 with step labels versus 313/864 for a final-only baseline.

**(b) Parameter ledger.** These are Round-1 derivations; I rechecked the arithmetic by hand.

| Quantity | Value |
|---|---|
| Attention per block | 2·2048² + 2·2048·512 = 10,485,760 |
| block(f) | 10,485,760 + 6144·f + 4096 |
| block(8192) | 60,821,504 |
| block(8960) | 65,540,096 |
| Direct-A total | 100,663,296 + 243,286,016 + 655,400,960 + 2,048 = 999,352,320 |
| Bridge reallocation | 10·6144·(8960 − 8192) = 47,185,920 |
| Executed blocks | 4 + 10·2 = 24 |
| FLOP-matched untied control | 999,352,320 + 655,400,960 = 1,654,753,280 |
| Reread module | 65,536 + 32,768 + 2,048 + 262,144 + 262,144 = 624,640 (headroom 647,680) |
| Total with reread | 999,976,960 |

The parameter-matched untied figure (FFN ≈ 3626, 655,360,000 core parameters) checks by hand, but no receipt theorem name corresponds to it.

**(c) Real telemetry (read-only).** Checkpoint `aleph-direct-a-stage100m-tpu-v5e1-step0383-group_0383_bd4563db4b30`, sha256 `722ea502…7301`.

- Stage-100M is complete: 100,000,000 positions at optimizer step 383, with exact TPU restart parity.
- Step-382 full loss is 4.486495. Step-383 loss is 4.967317 but is labelled partial, so the two are not comparable.
- Lane deltas, step 341 → 383: code_tests +1.0769, educational_reference +0.7337, informal_math +0.0695, scientific_papers −0.3092.
- code_tests NLL went 1.2048 (step 341) → 3.7237 (step 375) → 2.2817 (step 383). The adapter flags this as supporting shard heterogeneity.
- scientific_papers NLL is 5.8223, down from 8.8176, the highest residual among lanes.

The Round-1 text said no step-383 telemetry was available. That is now superseded.

## 3. Competing Hypotheses & Mathematical Derivations

**Hypotheses from Round 1.**

- **H1, operator identification by tying:** tied wins depth-OOD, with κ > 1.
- **H2, supervision not tying:** depth transfer depends on whether the loss identifies the one-step operator.
- **H3, clock leakage:** visit-index inputs let the tied core specialise per visit.
- **H4, source drift:** the residual state overwrites source features; a per-channel reread repairs it.
- **H5, capacity dominance:** the untied arm's extra parameters win at matched FLOPs.

**Gradient coherence (derivation, unverified).** With h_t = F_θ(h_{t−1}), the tied gradient is g = Σ_t g_t, where g_t are the per-visit gradients of cloned copies. Define κ = ‖Σ g_t‖² / Σ ‖g_t‖² ∈ [0, K]. Tying accelerates descent iff κ > 1. This has not been measured.

**Forward error recursion (derivation, unverified).** If one-step error is ≤ ε and the normal Lipschitz constant is L, then e_k ≤ ε·(1 − L^k)/(1 − L). All-depth correctness needs L < 1 and ε < (1 − L)·min(m/2, r), with near-isometry on the code tangent space.

**Alias derivation (new in this revision).** Take the linear toy with target rotation R and a tied operator W trained only on the terminal loss at depth T, so W^T = R^T.

1. For generic R, any real solution commutes with R, so W = R·Rot(2πj/T) for j ∈ {0, …, T−1}. Here j = 0 is the true operator and j ≠ 0 are aliases.
2. At test depth K, W^K = R^K·Rot(2πjK/T). Alias j is detected iff T ∤ jK.
3. All aliases are detected iff gcd(K, T) = 1.

Instances:

| Train depth T | Test depth K | Result |
|---|---|---|
| 2 | 4 | Blind to the sign alias W = −R |
| 2 | 3 | Detects it |
| 3 | 4 | Detects all aliases |
| 3 | 6 | Blind |
| 4 | 6 | Blind on the j = 2 branch, detects j = 1 and j = 3 |

**Corollary (derivation, not kernel-verified).** Training on mixed depths T₁, T₂ with gcd(T₁, T₂) = 1 forces the alias factor to be 1. This is an identifiability argument for variable-depth training that needs no step labels.

**Why repeated-terminal supervision fails (derivation).** It asks W z = R²z and W²z = R²z simultaneously. For generic R this is inconsistent, which predicts failure even in distribution. That matches the observation.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1 (Alchemist).** Action `compare_untied_matched_flop_control`, executed without fallback. The proxy was to maximise information on tying, with P(tied wins depth-OOD) ≈ 0.55. Observation sha256: `8dbd1ce1…cdc3`.

**Round 2 (Rat).** Action `test_four_operator_dyad_proxy`, executed without fallback. Observation sha256: `2cb5e248…61b7`. No shock was triggered.

**Adapter outputs, identical in both rounds.** The adapter is `rlt_stepwise_vs_terminal_supervision_cpu`, with 128 tasks, 2 training visits and auxiliary weight 0.5. Its stated scope is a synthetic 2D linear rotation that verifies gradient directionality only, not a 1B transformer measurement.

| Arm | Depth 3 (seed 137) in-dist / OOD acc | Depth 4 (seed 2026) in-dist / OOD acc |
|---|---|---|
| terminal_only | 1.0 / 1.0 | 1.0 / 1.0 |
| terminal_repeated | 0.4141 / 0.1953 | 0.3594 / 0.1484 |
| stepwise_exact | 1.0 / 1.0 | 1.0 / 1.0 |
| stepwise_shuffled | 0.1172 / 0.0781 | 0.2188 / 0.0703 |

- OOD MSE for terminal_repeated is 0.049492 (depth 3) and 0.089509 (depth 4).
- OOD MSE for stepwise_shuffled is 0.149842 and 0.167365.
- Both exact arms have MSE 0.0.
- Adapter receipts: `6387424a…a222` (depth 3) and `1dd8c242…0eeb` (depth 4). Telemetry receipt: `fe158702…440e`.

**Limits of these observations.**

- The executed actions' names do not match the returned measurements. No untied arm, κ, clock ablation, reread or dyad field exists in either observation.
- Round 2 equals Round 1 exactly and counts as one observation set.
- Stepwise beats *repeated-terminal* supervision, but ties *terminal-only* supervision at 1.0. Step labels were not necessary in this toy.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock (Round 1): `simpler_baseline_beats_recurrence`.** The text says an untied baseline outperforms unguided recurrent depth on a matched-wall-clock 2-visit benchmark, and that repeated-terminal supervision collapses to 12.5% OOD accuracy at K = 4.

**Two provenance caveats.**

- The adapter reports 0.1484 (19/128) at depth 4, not 12.5%. I cite the adapter figure. The direction (collapse) agrees.
- The untied-baseline claim has no numeric output. I treat it as an unquantified environment statement.

**Diagnosis: when recurrence pays.**

- **At trained depth, tying has no structural advantage.** An untied stack has at least the same function class and more unique parameters. Losing there is consistent with H5 and would not falsify recurrence.
- **Tying's benefit is depth reuse beyond training,** and it materialises only if the loss identifies the one-step operator. "Unguided" recurrence, with terminal-repeated or otherwise inconsistent targets, fails even in distribution in the toy.
- **Identification can come from three sources:** exact step labels, terminal labels plus a favourable branch (seen at seed 137, depth 3), or coprime mixed depths (derived, untested).

**Belief revision.**

| Hypothesis | Status after both rounds |
|---|---|
| H2 core (identification matters) | Strengthened at toy scale |
| H2 sub-claim (final-only never extrapolates) | Contradicted in the toy |
| H1 | Unchanged; prior ≈ 0.55 retained because no data bears on it |
| H3, H4 | Unchanged; untested |
| H5 | Slightly raised at trained depth, on shock narrative only |

**Interface redesign.** Never apply the final label at intermediate visits. Train with coprime mixed depths. Evaluate at depths coprime to the training depths.

## 6. Lean 4.35 Formal Verification Status

Only the two receipts provided are cited. I have the theorem names and axiom lists, not the statements, so any reading of what each theorem says is inferred from its name.

**Receipt A: `reports/dg_rpg_01/lean/GW-01_r1.lean` (round 1, `verified_lean_kernel: true`).**

- Theorems: `planning_ledger`, `block_ffn8192`, `block_ffn8960`, `directA_ledger`, `bridge_reallocation`, `executed_blocks`, `untied_flop_matched_params`, `reread_fits_budget`.
- Axioms: none for all eight.
- Inferred coverage: the integer ledger in Section 2.

**Receipt B: `reports/dg_rpg_01/lean/GW-01_r3.lean` (labelled round 3, `verified_lean_kernel: true`).**

- No axioms: `GW01.altSign_add_two`, `GW01.depth4_blind`, `GW01.depth3_detects`, `GW01.T2_K4_blind`, `GW01.T2_K3_detects`, `GW01.T3_K4_detects`, `GW01.T3_K6_blind`, `GW01.T4_K6_blind_on_branch2`.
- Axioms `propext` and `Quot.sound`: `GW01.alias_invisible_even`, `GW01.alias_sign_odd`, `GW01.alias_visible_odd`.
- Inferred coverage: the specific alias instances in Section 3.

**Not kernel-verified.**

- The general gcd criterion and the coprime-mixing corollary.
- The κ identity and the error recursion.
- The parameter-matched FFN ≈ 3626 figure.
- Any empirical claim.

There is no receipt labelled round 2.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**CNGR-A2.** This is advisory. Any use is a new versioned branch and never a mutation of the running Aleph weights.

- **Architecture.** Unchanged from CNGR-A. After each visit, h_{t+1} = u_t + α_t ⊙ (s̃ − u_t), with a per-channel gate, a rank-128 source refinement, and a clock-free core. This adds 624,640 parameters for a total of 999,976,960.
- **Objective.** LM loss + 0.5·L_step + 0.01·L_con. L_step uses exact intermediate labels on procedural data only. L_con is the normal-direction Jacobian hinge at 0.9.
- **Depth schedule.** K ∈ {1, 2, 3} with probabilities {0.25, 0.5, 0.25}. Expected executed blocks stay at 24, and gcd = 1 removes aliases by the Section-3 derivation.
- **Change from v1.** Final-label-at-every-visit is prohibited as a training loss and kept only as a negative control. Evaluation uses coprime depths.

**Matched controls.**

1. Pure-residual tied direct-A.
2. Untied FLOP-matched core, with cyclic and repeat-last reuse.
3. Untied parameter-matched core.
4. Fixed K = 2 terminal-only versus mixed K.
5. Repeated-terminal loss (negative control).
6. Shuffled step labels and shuffled-source reread.
7. Clock-ablated tied core without reread.
8. Constant damping and scalar-gate reread.
9. With and without L_con.

Nothing in the present evidence validates this recipe at scale. Its only empirical support is the toy arm ordering.

## 8. Error & Repair Taxonomy

**E1: action–observation mismatch.**
- Diagnosis: two actions were spent expecting κ, untied and dyad measurements. Both returned the same supervision adapter.
- Repair: confirm adapter routing before committing compute, deduplicate by receipt hash, and tag each hypothesis with the fields that bear on it.

**E2: overgeneralised hypothesis.**
- Diagnosis: "final-only never extrapolates" was carried over from the historical TRM result. The linear toy contradicts it.
- Repair: use the alias-qualified statement, with coprime test depths and multiple seeds.

**E3: provenance and scale.**
- Diagnosis: the shock says 12.5% where the adapter says 0.1484. The untied claim is unquantified. Seed and depth are confounded (137 at depth 3, 2026 at depth 4).
- Repair: adapter numbers are primary, paired seeds across depths are required, and nothing transfers from the 2D toy to the 1B model without an intermediate-scale test.

## 9. Counterexamples, Limitations & Open Questions

**Counterexample to "step labels are necessary".** terminal_only scored 1.0 at depth 3, which is alias-sensitive for T = 2.

**Counterexample to "more loss mass helps".** terminal_repeated has more supervision than terminal_only and does far worse, including in distribution (0.4141 and 0.3594).

**Limitations.**

- One seed per depth and n = 128.
- The accuracy threshold is not specified in the adapter output.
- The task is linear and 2D. The adapter itself disclaims transfer to transformers.
- The telemetry concerns LM loss by lane and is silent on recurrence. Lane rebounds may reflect shard heterogeneity (the adapter's flag) rather than optimisation pathology.
- The alias derivation assumes generic R and commuting solutions. Nonlinear cores may have other degenerate solutions.

**Open questions.**

- Is κ > 1 at any scale?
- Does tied beat untied at OOD depth under identifying supervision?
- Which alias branch does terminal-only training select across initialisations?
- Does the per-channel reread matter (H4), and does clock removal matter (H3)?
- Can one tied core host multiple operators (the dyad question)?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Proposed gym: `coprime_depth_alias_and_tied_vs_untied_kappa_cpu`.**

- **Part A, alias map.** Linear rotation tasks with terminal-only training at T ∈ {2, 3, 4} and mixed {1, 2, 3}. Test at K ∈ {3, 4, 5, 6}. Report the learned alias index j from the rotation angle against the closed-form oracle. Use at least 5 seeds, identical across depths.
  - Prediction from Section 3: failures occur only where T | jK, and none occur under mixed depths.
  - Falsifier: any alias surviving coprime mixing, or failures at gcd(K, T) = 1 with j = 0.
- **Part B, tying.** A small tied core versus a FLOP-matched untied core under stepwise_exact and mixed-depth supervision. Measure κ by cloning in one backward pass, and the OOD accuracy gap with cyclic and repeat-last reuse.
  - H1 falsifier (from Round 1): gap < 5 points at k = 3, 4, or κ ≤ 1.0 across three paired seeds.
- **Cost.** About 2 compute units and under 8 wall minutes, against 8 units, 4 verifier calls and 29 minutes remaining.

**Reproducibility.**

- Existing results: adapter `rlt_stepwise_vs_terminal_supervision_cpu`, schema `dg.srs01.gym_adapters.v2`, n_tasks 128, train_visits 2, aux_weight 0.5, with seed 137 / ood_visits 3 and seed 2026 / ood_visits 4.
- Verify against adapter receipts `6387424a53746985ac47f8020d5af966de2fbc2214b3ecef06d9fb0f343ca222` and `1dd8c242df5190819db2a7b000b25075662b76dfec6d6f4624e5183fade90eeb`.
- Telemetry receipt: `fe1587024c73c307b513ab76ae1e32de1d5bf9b3a9070afcc0df9b6cfe24440e`.
- Observation hashes: Round 1 `8dbd1ce1d2fdf3678c4bef5949d1916a3b0d7140853da3e1a9cd1b97b101cdc3`; Round 2 `2cb5e248880c277a288eb62b1b65a14f4142f76bca7455c7922bd08a0b5c61b7`.
- Lean files: `reports/dg_rpg_01/lean/GW-01_r1.lean` and `reports/dg_rpg_01/lean/GW-01_r3.lean`. Re-check under Lean 4.35 and confirm the axiom lists in Section 6.
- I do not have the harness invocation syntax, so exact commands must come from the environment owner.

All outputs here are advisory, and the ongoing Aleph pretraining is untouched.

---

## Round-3 Deep Continuation Addendum

# DG-RPG-01 · GW-01 SELF-DESIGN · Round-3 Addendum

## 1. Status of evidence

| Item | Label | What it supports |
|---|---|---|
| Round 1: compare_untied_matched_flop_control | CPU control + read-only telemetry | Shock: simpler baseline beats recurrence. No numbers retained in memory. |
| Round 2: rlt depth-3 control (seed 137) | constructed CPU control, advisory | Arm ordering at T=2, K=3 |
| Round 2: rlt depth-4 control (seed 2026) | constructed CPU control, advisory | Arm ordering at T=2, K=4 |
| Round 2: Aleph step-383 telemetry | real read-only telemetry, advisory | Stage-100M complete; lane NLL non-monotone |
| Four-operator dyad proxy | none returned | Untested |
| Lean kernel receipts | none for GW-01 | The Lean file below is unverified |

Observation hashes: Round 1 `8dbd1ce1…b101cdc3`, Round 2 `2cb5e248…7455c7922bd08a0b5c61b7`. Exact oracle regret is null in both rounds.

## 2. Round-2 results

Correct counts out of 128 tasks (in-dist / OOD):

| Arm | K=3, seed 137 | K=4, seed 2026 |
|---|---|---|
| terminal_only | 128 / 128 | 128 / 128 |
| stepwise_exact | 128 / 128 | 128 / 128 |
| terminal_repeated | 53 / 25 | 46 / 19 |
| stepwise_shuffled | 15 / 10 | 28 / 9 |

Reading: exact intermediate supervision did not beat the terminal-only baseline; the two tie. Wrong intermediate targets hurt badly. The claim 'stepwise beats repeated' is true and the claim 'stepwise beats terminal-only' is not supported.

OOD / in-dist MSE ratio against the small-error compounding law (K/T)²:

| Arm | K=3 observed | predicted | K=4 observed | predicted |
|---|---|---|---|---|
| terminal_repeated | 2.18 | 2.25 | 3.79 | 4.00 |
| stepwise_shuffled | 1.93 | 2.25 | 3.12 | 4.00 |

Caveats: one seed per depth, and depth is confounded with seed. In-dist differences between the two runs (53 vs 46; 15 vs 28) estimate the seed noise, which is comparable to the repeated-vs-shuffled gap.

## 3. Theorem RA (root-alias identifiability)

Model assumption: one real 2×2 matrix W per task, applied once per visit; target R^k x with R a rotation by θ; inputs span the plane.

1. **Alias set.** If Tθ is not a multiple of π, terminal-only loss at depth T is zero exactly on the T rotations by θ + 2πj/T.
2. **Detection.** Branch j has depth-K error 4·sin²(πjK/T)·‖x‖². An OOD depth K detects all aliases iff gcd(K, T) = 1.
3. **Stepwise-exact.** Any positive weight on the exact first-step loss makes W = R the unique zero.
4. **Terminal-repeated.** For T=2 the gradient at W = R is 2λ(R − R²)Σ, non-zero unless R = I. The truth is not a stationary point.
5. **Coprime depths.** Terminal targets at depths T₁, T₂ with gcd 1 force W = R.
6. **Basin (sketch).** For T=2, isotropic inputs and identity initialisation, gradient flow reaches R when |θ| < π/2 and −R when |θ| > π/2.

Consequences: with T=2, the K=4 control cannot see the alias W = −R. The K=3 control can, and its perfect terminal-only score means the principal branch was reached on all 128 tasks in that run, which the loss alone does not guarantee.

## 4. Counterexample

θ = 120°, T = 2, W = −R (rotation by −60°). In-dist loss is 0. At K=3 the prediction is −x against the target x, an error of 4‖x‖². At K=4 the error is 0. From identity initialisation this alias is the predicted gradient-flow solution.

## 5. Telemetry reading

- Stage-100M complete at step 383; restart parity exact; about 2.6×10⁵ positions per step on average.
- Step-383 loss 4.967 is a partial step; do not compare it with 4.486 at step 382.
- code_tests NLL (derived from deltas): 9.101 → 1.519 (step 300) → 1.205 (341) → 3.724 (375) → 2.282 (383).
- scientific_papers: 8.818 → 5.822, monotone, highest residual.
- Steps 341 to 383: code_tests +1.08, educational_reference +0.73, informal_math +0.07, scientific_papers −0.31.

Shard heterogeneity is a reasonable explanation and the adapter flags it as supported. In-stream lane NLL cannot rule out real lane interference. A templated or near-duplicate code shard would also explain the 1.2 value; this is a hypothesis.

## 6. Successor recipe (summary)

- Default architecture: untied matched-FLOP baseline. Recurrence is opt-in behind a gate.
- Default loss: terminal-only. Stepwise auxiliary loss only with verified exact intermediate targets. Never repeat the terminal target at intermediate iterations.
- Train on at least two coprime depths; evaluate on OOD depths coprime to all train depths.
- Always run the shuffled control and at least 5 shared seeds.
- Lane decisions only from frozen held-out lane sets on saved checkpoints.

## 7. Round-4 protocol

**E1. Root-alias control (CPU).** Arms: terminal_only T=2; terminal_only T ∈ {2,3}; stepwise_exact; terminal_repeated; stepwise_shuffled. K ∈ {3, 4, 5, 7}. At least 5 seeds shared across depths. Strata: |θ| < π/2 and |θ| > π/2. Initialisation: identity and random.

| Prediction | Expected | If it fails |
|---|---|---|
| P1: T=2 terminal-only, wide angle, identity init | in-dist ≈ 0; K=4 ≈ 0; K=3,5,7 ≈ 4·E‖x‖² | Adapter model is wrong; revise Theorem RA's scope |
| P2: mixed T ∈ {2,3} | ≈ 0 at all K | Coprime-depth proposition does not transfer to the optimiser |
| P3: stepwise_exact | ≈ 0 at all K | Implementation fault |
| P4: terminal_repeated ratio | ≈ (K/T)² | Errors are not in the small-perturbation regime |

**E2. Held-out lane evaluation (read-only).** Score frozen per-lane sets on the checkpoints nearest steps 300, 341, 375, 383. Under 0.2 nats of held-out movement (provisional threshold): heterogeneity. Held-out tracks in-stream: interference.

**E3. Dyad proxy.** Request an output that actually reports the four-operator dyad measurement, or drop the claim.

Budget: 8 compute units, 4 verifier calls, 29 minutes. E1 first; keep 2 compute units and 1 verifier call in reserve.

## 8. Lean artefact

The accompanying file formalises the sign model of the T=2 alias (invisible at even depth, detected at odd depth) and residue checks for T = 2, 3, 4. It has no imports and no sorry. It has not been compiled or kernel-checked; treat it as a submission for verification, not a verified result. The real-matrix statements of Theorem RA are paper proofs only.

## 9. Limitations

- Synthetic 2D linear control; not a transformer measurement.
- Single seed per depth in Round 2.
- Adapter internals inferred, not inspected.
- Round-1 numerical margins not available to this synthesis.
