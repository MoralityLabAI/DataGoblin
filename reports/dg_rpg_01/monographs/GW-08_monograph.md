# GoblinWorld Monograph — GW-08: TINY COMPUTER

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Alchemist -> Quartermaster`  
> **Catalog Roots:** `SRS-008, SRS-037, SRS-084, SRS-086, SRS-088, SRS-029` | **Shock Event:** `compute_budget_halved` | **Trajectory SHA-256:** `61002b84ca014e304ba1378aaf1eca2acd555b21fd506898ef72295d4c15e556`

# GW-08 TINY COMPUTER: Halting, Verification Routing and a Halved Budget

## 1. Executive Summary & World State

- **What was done.** Two actions were run against the authoritative external CPU environment: `solve_halting_budget_allocation_b3` (Round 1, Alchemist) and `audit_frc_minimal_verification_queries` (Round 2, Quartermaster). No fallback was applied in either round.
- **The budget cut is nearly free in the oracle.** The exact Bellman oracle gives optimal value 5603/16000 at budget 3 and 7/20 at budget 2. Halving the budget costs 3/16000 (about 0.0002 in absolute value).
- **The best first move changes.** It is `test_target` at budget 3 and `second_grader_audit` at budget 2.
- **The oracle did not test my halting rule.** The adapter is a verifier-reliability allocation model, not a per-visit halting model. `exact_oracle_regret` is null in both rounds, so no action of mine was scored.
- **Round 2 added no new numbers.** Its gym outputs and receipt hashes are identical to Round 1. It confirmed determinism and cost 2 compute units and 2 verifier calls.
- **Formal status.** One Lean 4.35 kernel receipt exists (Round 1, three theorems on check accounting). Nothing from Round 2 is kernel-verified.
- **Final resources.** Compute units 0, verifier calls 2, wall minutes 14.

| Stage | Compute units | Verifier calls | Wall minutes |
|---|---|---|---|
| Start | 6 | 6 | 30 |
| After Round 1 (shock triggered) | 2 | 4 | 22 |
| After Round 2 | 0 | 2 | 14 |

## 2. Pinned Empirical & Mathematical Background

The Round-1 analysis rested on historical tables that I cite as background, not as new observations. They are constructed CPU controls from SRS-037 (frozen NumPy reservoir, fitted readout, seeds 7/19/91):

- direct depth 4: 28 of 84 solved, 253 checks;
- damping depth 2: 141 checks;
- RLT-fit weights with direct runtime, depth 8: 31 of 84 solved, 461 checks;
- held-out direct: 55 of 168 solved, 510 checks.

SRS-084 reports no native Inkling observation, so nothing here is a claim about native Inkling behaviour.

Evidence labels used below:

| Label | Meaning here |
|---|---|
| `exact_analytical_finite_oracle` | Exact rational Bellman DP over a finite Bayesian model; no empirical claim |
| `constructed_mechanistic_control_cpu` | Synthetic 2D linear rotation control; gradient directionality only |
| `verified_lean_kernel` | Kernel-checked theorem, per receipt |
| Derivation | My own algebra, unverified unless stated |

## 3. Competing Hypotheses & Mathematical Derivations

### 3.1 Hypotheses (all carried forward from Round 1)

| ID | Statement (short) | Status after two rounds |
|---|---|---|
| H1 | Wasted compute is futile visits on never-solved episodes | Arithmetic support only; replay not run |
| H2 | RLT-fit weights have real late-visit hazard | Untested |
| H3 | Clock-normalised residual predicts next-visit hazard (AUC at least 0.70) | Untested |
| H4 | Found-to-finished loss is low-margin readout drift | Untested |
| H5 | Depth 1 or 2 plus deduplication is Pareto-optimal | Untested |

### 3.2 Check-accounting inversion

Assume an episode first verified at visit v costs v checks and an unsolved episode costs the cap D. With a_v the number first verified at visit v and N episodes:

- sum of a_v = solved;
- sum of (D - v) a_v = N·D - checks.

**Direct, D = 4.** 336 - 253 = 83, so 3a1 + 2a2 + a3 = 83 with 28 solved.
- a1 = 28 gives 84, which is too large.
- a1 = 26 leaves 5 to be supplied by two episodes worth at most 2 each, which is impossible.
- The unique solution is (27, 1, 0, 0).
- The 56 unsolved episodes then take 224 of 253 checks (88.5%), and 168 of the 169 post-visit-1 checks.

**RLT-fit, D = 8.** 672 - 461 = 211. Let L be the number first solved at visits 5 to 8.
- 211 ≤ 7(31 - L) + 3L = 217 - 4L, so L ≤ 1.
- A cap of 4 therefore keeps 30 or 31 solves.
- Writing X = 3a1 + 2a2 + a3: L = 0 gives X = 87 (249 checks); L = 1 gives X in {88, 89, 90} (248 to 246 checks).
- The window is [246, 249], against 461 at depth 8.

**Held-out direct.** 672 - 510 = 162 forces a1 in {52, 53, 54}. Only 1 to 3 late solves were bought with 342 extra checks.

### 3.3 Hazard-index rule

Extending task i from visit k to k+1 gains S_i(k)·h_i(k+1) at expected cost S_i(k), so the gain-to-cost ratio is h_i(k+1). The rule is to continue iff h_i(k+1) exceeds the shadow price λ(b).

For a mixture of geometric success rates, μ_k - μ_{k+1} = Var_k(p)/(1 - μ_k) ≥ 0. I re-derived this: μ_{k+1} = (μ_k - E_k[p²])/(1 - μ_k). Hazards are then non-increasing and one-step lookahead matches Bellman.

This rule is a derivation. No oracle output tests it.

### 3.4 RLT clock identity

With η_j = 1/(K - j), the product of (1 - η_i) for i < j telescopes to (K - j)/K. Hence g_j = ||f(y_j) - y_j|| = (K - j)·||y_{j+1} - y_j||. Raw step size is not a convergence signal under this schedule.

### 3.5 Freeze certificate (corrected)

Round 1 gave the wrong radius. Under a ρ-contraction with direct iteration:

- the next state is at distance exactly g_t from y_t;
- all later states lie within g_t(1 + ρ + ρ² + …) = g_t/(1 - ρ) of y_t.

The argmax is therefore frozen if the top-2 margin at y_t exceeds 2·Lr·g_t/(1 - ρ). The Round-1 expression with an extra factor ρ is valid only if the margin is read at y_{t+1}.

### 3.6 Reconstruction of the oracle optimum

The oracle spec is:

| Parameter | Value |
|---|---|
| Prior that the target is true | 2/5 |
| Prior that the primary grader is good | 1/2 |
| Good grader accuracy | 17/20 |
| Biased grader positive rate | 1 |
| Second grader accuracy | 19/20 |
| Gain (true positive) / loss (false positive) | 1 / 1 |
| Costs: test, calibrate, audit | 1, 1, 2 |

I recomputed the policy values by hand. All agree with the oracle.

- **Audit only:** (2/5)(19/20) - (3/5)(1/20) = 7/20.
- **Double test, accept on two positives:** 0.4·0.86125 - 0.6·0.51125 = 151/4000.
- **Calibrate then test:** the calibration reads negative with probability 17/40, which proves the grader is good; the test is then worth 1/4 (matching A_pos). The product is 17/160.
- **Budget-3 optimum (my reconstruction):** test first.
  - Positive: audit and accept on a positive audit. Value 0.33425.
  - Negative: a biased grader never says negative, so the grader is now known to be good. Test twice more and accept on two positives. Value 0.0159375, against 0.01575 for auditing.
  - Total 0.3501875 = 5603/16000, matching the oracle exactly.

The oracle reports only the first action and the value. The continuation above is my inference.

The third budget unit is worth 3/16000 because a failed test doubles as a free calibration.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

### 4.1 Round 1

- **Proxy.** The inversion pointed to futility, so solving the b3 allocation would test the hazard-index rule and fix λ*. I flagged the b3 semantics as uncertain.
- **Action.** `solve_halting_budget_allocation_b3`, executed as proposed.
- **Observation SHA-256.** `2a674365a2871c2d759c4da0aee8917bf008b322481dddfe91b78fa9d13699a2`

### 4.2 Round 2

- **Proxy.** The B = 2 oracle was already in hand, so the stress test was redundant. Verifier calls (4) matched the FRC sharp requirement (4), so I audited FRC.
- **Action.** `audit_frc_minimal_verification_queries`, executed as proposed.
- **Observation SHA-256.** `e64d9afab3750a12117eec9e4953483301b14fd7ac13eb1fffe63d29d4730c09`
- **Outcome.** All four gym outputs and their receipt hashes are identical to Round 1.

### 4.3 Reliability-allocation oracle (identical in both rounds)

| Policy | Value at B = 3 | Regret at B = 3 | Value at B = 2 | Regret at B = 2 |
|---|---|---|---|---|
| Optimal Bayesian Bellman | 5603/16000 | 0 | 7/20 | 0 |
| Greedy myopic VOI | 7/20 | 3/16000 | 7/20 | 0 |
| Second grader only | 7/20 | 3/16000 | 7/20 | 0 |
| Calibrate then test | 9367/80000 | 2331/10000 | 17/160 | 39/160 |
| Always test uncalibrated | 557/8000 | 4489/16000 | 151/4000 | 1249/4000 |
| Stop immediately | 0 | 5603/16000 | 0 | 7/20 |

- Optimal first action: `test_target` at B = 3 (53 cached states); `second_grader_audit` at B = 2 (25 cached states).
- Theorem-1 check at B = 2: A0 = -1/5, A_pos = 1/4, D = 63/1000, q† = 200/263, U_CT = 17/160, U_TT = 151/4000. Calibrate strictly beats double test, and the prediction matches.
- The theorem-1 check is null at B = 3.

### 4.4 FRC minimal verification queries

| Field | Value |
|---|---|
| Applicable | true, no violations |
| Checked conditions | equality-oracle model only; exact rational trigger prior |
| Evidence level | algebraic identity |
| Optimal coverage | 3/4 |
| Sharp coverage threshold | 8/9 |
| Optimal randomized power | 31/40 |
| Exact necessary queries (sharp) | 4 |
| Min-entropy relaxation queries | 2 |
| Fidelity certificate lower bound | 1 |

I do not have the module's definitions, so I report these fields without further interpretation. The one operational reading I draw is a count: 2 verifier calls remain, which equals the relaxation requirement and is below the sharp requirement of 4.

### 4.5 Depth control (seed 137, 128 tasks, train visits 2, OOD visits 3, aux weight 0.5)

| Arm | In-dist MSE | OOD MSE | In-dist acc | OOD acc |
|---|---|---|---|---|
| terminal_only | 0.0 | 0.0 | 1.0 | 1.0 |
| terminal_repeated | 0.02273 | 0.049492 | 0.4141 | 0.1953 |
| stepwise_exact | 0.0 | 0.0 | 1.0 | 1.0 |
| stepwise_shuffled | 0.077771 | 0.149842 | 0.1172 | 0.0781 |

Flags: `stepwise_beats_repeated_on_ood` true; `shuffled_control_fails` true.

Terminal-only supervision ties stepwise-exact here. The control shows repeated-terminal and shuffled targets hurting; it does not show stepwise supervision to be necessary.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock (Round 1).** `compute_budget_halved`: budget cut from B = 3 to B = 2 with max visits capped, plus a stated correct-to-wrong degradation at fixed-depth visit 6 on easy tasks. No shock fired in Round 2.

**Diagnosis.**

- **Budget.** In the oracle, the cut removes only the "test first, then branch" refinement, worth 3/16000. At B = 2 the greedy policy is exactly optimal.
- **Routing.** At B = 2 the best move is to skip the cheap, possibly biased grader and spend both units on the stronger audit. Double testing an uncalibrated grader recovers about 11% of the optimal value (151/4000 against 7/20).
- **Visit-6 degradation.** This is stipulated by the shock text. No gym output measures it. A cap of 2 visits never reaches visit 6, and an absorbing commit after verification removes correct-to-wrong flips for verified answers by construction.
- **Halting.** The Round-1 fit suggested a mean budget of 3 visits was slack for direct-fit weights. The oracle's small marginal value of the third unit is consistent in spirit but comes from a different model, so it is not a confirmation.

**Belief changes.**

1. The verifier is not assumed perfect any more. The oracle gives the primary grader a 1/2 prior of being biased-positive, so "verified exit" needs a reliability step.
2. Repeating the terminal target at every visit is now treated as a risk, given the depth control.
3. The hazard-index rule stays a conjecture.
4. All four adapter outputs are returned in every round regardless of the chosen action, so a second action carries no new information.

**Redesign for B = 2 (advisory).**

- **Routing:** send verification straight to the stronger audit when only 2 units exist.
- **Caching:** keep a rejected-candidate set and an absorbing verified-commit cache.
- **Halting:** hard cap at 2 visits, exit on first verification, futility exit by the corrected freeze certificate.

## 6. Lean 4.35 Formal Verification Status (citing ONLY actual kernel receipts)

One receipt exists.

| Field | Value |
|---|---|
| Round | 1 |
| File | `reports/dg_rpg_01/lean/GW-08_r1.lean` |
| `verified_lean_kernel` | true |
| Theorems | `direct_d4_first_hit_profile`, `rltfit_direct_cap4_loses_at_most_one`, `rltfit_direct_cap4_check_window` |
| Axioms (each theorem) | `propext`, `Quot.sound` |

Scope and limits:

- The receipt lists theorem names, not statements. I match them to Section 3.2 by name.
- The theorems establish arithmetic consequences of the accounting model. They do not establish that the accounting model describes the real rollouts.
- There is no Round-2 receipt.
- Not kernel-verified: the oracle policy reconstruction (3.6), the hazard-index rule (3.3), the monotonicity identity, the RLT clock identity (3.4) and the corrected freeze certificate (3.5).

## 7. Successor Training Recipe & Matched Controls (advisory only)

**HPFH-Tiny v2.** This is advisory; nothing here has been trained or measured.

- **Model.** One tied recurrent block with a linear candidate readout per visit. Direct feedback on reasoning state; interpolation only on the answer state.
- **Supervision.** Stepwise-exact targets where a trajectory target exists; terminal-only otherwise. The Round-1 "terminal target at every readout" term is removed.
- **Hazard head.** Discrete-time survival loss on first-verification times, unsolved episodes right-censored. Features: log g_t, its ratio to the previous visit, top-2 margin, whether the argmax is already rejected, and t/K.
- **Halting.** Continue iff predicted hazard exceeds λ(b), with a hard cap of 2 under B = 2.
- **Commit cache.** A verified answer is frozen and no further visits run.
- **Futility exit.** Corrected freeze certificate plus "argmax already rejected".
- **Verification routing.** With 2 units, audit directly. With 3 units, test first and treat a negative as proof that the grader is unbiased. This is an analogy from the oracle, not a tested transfer.
- **Runtime.** CPU only, one math thread, seeds 7/19/91, under the 768 MiB cap.

**Matched controls.**

1. terminal_only, terminal_repeated, stepwise_exact, stepwise_shuffled supervision.
2. One pass with identical readout fit.
3. Uniform caps 2 and 4 at equal mean visits.
4. Shuffled loop state.
5. Random halting with the same visit histogram.
6. Hazard head on raw step size instead of g_j.
7. Oracle first-hit ceiling.
8. Audit-only against test-then-audit at equal verifier cost.
9. Matched untied depth.

## 8. Error & Repair Taxonomy

| Error class | What went wrong | Repair |
|---|---|---|
| Model mismatch | I expected the b3 adapter to test visit-level halting. It solves grader-reliability allocation. | Use it for verification routing only; test halting in a replay gym. |
| Mathematical error | Freeze radius written as ρ·g_t/(1 - ρ) around y_t. | Radius is g_t/(1 - ρ) around y_t; the ρ form applies at y_{t+1}. |
| Redundant spend | Round 2 reproduced Round-1 outputs at a cost of 2 compute units and 2 verifier calls. | Diff the planned action against stored outputs before spending. |
| Supervision design | Round-1 loss resembled the degraded terminal_repeated arm. | Stepwise-exact or terminal-only targets, gated by the four-arm control. |
| Hidden assumption | Round 1 treated the verifier as perfect. | Add a reliability step, since the oracle models a possibly biased grader. |

## 9. Counterexamples, Limitations & Open Questions

**Counterexamples to my own earlier positions.**

- Greedy is not always optimal: at B = 3 greedy myopic VOI loses 3/16000 to the test-first policy.
- "Calibrate before trusting" is not always the best use of budget: at B = 2 it beats double testing but reaches only 17/160 against 7/20 for the audit.
- Stepwise supervision is not shown to beat terminal-only: they tie at 1.0 in the control.

**Limitations.**

- No regret was scored for either action.
- The oracle is a finite Bayesian model with one fixed spec. It makes no empirical claim.
- The depth control is a 2D linear rotation with one seed. It is not a transformer measurement.
- I infer what `terminal_repeated` does from its name; the adapter source is not visible.
- The Lean theorems depend on an accounting premise that has not been checked per episode.
- The 31-against-28 solve difference is not tested for root clustering (28 roots, 3 seeds).
- The visit-6 degradation is asserted by the shock, not observed.
- FRC field semantics are not available to me beyond their names.

**Open questions.**

1. Does per-episode replay confirm the (27, 1, 0, 0) profile?
2. Does any hazard-priced policy beat uniform cap 2 on held-out roots?
3. How biased is the actual tiny-computer verifier, and does the oracle's 1/2 prior resemble it?
4. Does the contraction assumption behind the freeze certificate hold, and with what ρ?
5. Does the mapping from "budget units" in the oracle to "visits" in the reservoir hold in any quantitative sense?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Proposed gym: `first_hit_replay_cap2_verified_exit`.** It cannot run now, since compute is 0. On a fresh allocation:

1. Load the SHA-pinned SRS-037 rollouts for seeds 7, 19 and 91.
2. Record, per episode, the first verified visit and every argmax change after a correct readout.
3. Compare the per-episode profile with (27, 1, 0, 0) and with the cap-4 window [246, 249].
4. Score uniform cap 1, uniform cap 2, hazard-priced halting and the first-hit ceiling at matched checks.
5. Report verified solves per check with paired intervals clustered over the 28 roots.
6. Replay cached verifier verdicts; make no new verifier calls.

Decision rules, fixed in advance:

- H1 fails if unsolved episodes take under 70% of post-visit-1 checks or the profile differs.
- H5 fails if the hazard-priced policy beats cap 2 by at least 2 solves per 84.

The cost is an estimate of about 1 compute unit; it has not been measured.

**Reproducibility pins.**

| Item | SHA-256 |
|---|---|
| Round-1 observation | `2a674365a2871c2d759c4da0aee8917bf008b322481dddfe91b78fa9d13699a2` |
| Round-2 observation | `e64d9afab3750a12117eec9e4953483301b14fd7ac13eb1fffe63d29d4730c09` |
| B = 3 solver receipt | `ac6fff9be3e02af25785ec791fe2d7cdcdea155a1b87d95414d4a4f2b3d16642` |
| B = 3 adapter receipt | `4694e96d552718afce01f10f86c866a5debbe0f5e9392c72134474a09aa64651` |
| B = 2 solver receipt | `482910991b
