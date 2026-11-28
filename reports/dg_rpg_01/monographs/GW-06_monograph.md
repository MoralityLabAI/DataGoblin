# GoblinWorld Monograph — GW-06: LOSS BLACKSMITH

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Alchemist -> Rat`  
> **Catalog Roots:** `SRS-004, SRS-061, SRS-078, SRS-022` | **Shock Event:** `objective_improves_loss_degrades_causality` | **Trajectory SHA-256:** `4c46c98f5f0be50fc37242c33741a014cfbc93ebc23cd0cfabe73806047250a7`

# GW-06 LOSS BLACKSMITH: Repeated-Terminal Supervision, Negative Controls, and a Value-Aware Counterexample

*DG-RPG-01 monograph. Roles: Alchemist (Round 1) → Rat (Round 2). All empirical results are advisory.*

## 1. Executive Summary & World State

- **Question.** Which auxiliary losses on a tied recurrent cell help depth extrapolation, and which only look good on loss?
- **Formal result.** Two Lean 4.35 theorems, kernel-verified with no axioms, establish that repeated-terminal supervision is unsatisfiable for a clock-free tied cell unless the target map is idempotent.
- **Empirical result.** In a synthetic 2D linear rotation control (seed 137, 128 tasks), repeated-terminal supervision degrades accuracy with dose. Exact stepwise supervision is harmless. Shuffled stepwise labels are catastrophic.
- **Negative result against my own Round-1 prediction.** Terminal-only supervision reached 1.0 OOD accuracy in the toy. The toy therefore does not show that final-only labels fail depth transfer, and cannot rank stepwise above terminal-only.
- **Exact oracle.** Two histories with equal posterior marginals (5/8) have different optimal actions. Any posterior-only policy incurs expected regret of at least 1/32.
- **Round 2 added no new numbers.** Its payload carried the same adapter receipts as Round 1.
- **Shock.** The environment declared an "objective improves loss, degrades causality" event. Its specific figures are not in any adapter output and are treated as premises.
- **Resources.** Compute went 10 → 8 → 6, verifier calls 8 → 6 → 4, wall minutes 40 → 32 → 24.

## 2. Pinned Empirical & Mathematical Background

**Historical (SRS-004, carried from the Round-1 summary, not re-measured here).**
- With final-only labels, answer RLT moved the eight-step holdout from 313/864 to 579/864, mostly from one seed.
- With exact step labels at weight 0.5, all arms reached 864/864.
- The base model is a 552-parameter graph-conditioned TRM.
- No content from SRS-061, SRS-078 or SRS-022 was available to me, so I make no claims from them.

**Setup.** S is the one-step operator, y_t = S^t x_0, T is the training depth, a_t is the answer state and R is the readout.

L = CE(R a_T, y_T) + λ_s Σ_t CE(R a_t, y_t) + λ_r Σ_{t<T} CE(R a_t, y_T) + λ_c · g · L_aux

**Evidence classes used.**
- `verified_lean_kernel`
- `exact_analytical_finite_oracle`
- `constructed_mechanistic_control_cpu`
- Historical
- Derivation or conjecture
- Environment-declared premise

## 3. Competing Hypotheses & Mathematical Derivations

| ID | Hypothesis | Status after two rounds |
|---|---|---|
| H1 | Fixed-point incompatibility of repeated-terminal loss | Existence part kernel-verified. Toy consistent. Threshold, error-bias and clock-leakage predictions untested. |
| H2 | Loss mass alone drives effects | Disfavoured in the toy (the exact and shuffled stepwise arms diverge at equal weight). Not refuted, because gradient norms were unmatched. |
| H3 | Ceiling and seed noise | Partly right: two of four arms sit at ceiling, and there is one seed. |
| H4 | Locality, not idempotence | Not separated from H1. |
| H5 | TTC removes clock | Untested. |

**D1 (idempotence obstruction).**
- Assume a clock-free tied cell a_{t+1} = F(a_t) with exact readout.
- Zero loss at visit 1 gives F = M on inputs. Zero loss at visit 2 gives F∘F = M. Hence M² = M.
- Contrapositive: if M² ≠ M at a reachable input, no zero-loss solution exists.
- This is the content I attribute to the two Lean theorems (§6).
- For the toy (2 training visits, rotation ρ), M = ρ², and the obstruction bites unless ρ² = I.

**D2 (quadratic floor; unverified by kernel).**
- With E1 = Φ − P and E2 = Φ² − P, we have E2 = (P² − P) + P E1 + E1 P + E1².
- So δ = ‖P² − P‖_F ≤ ‖E2‖ + 2‖E1‖ + ‖E1‖², which gives e ≥ (−3 + √(9 + 4δ))/2.
- For a permutation P ≠ I, δ² = 2k with k ≥ 2, so e ≥ (√17 − 3)/2 ≈ 0.5616.
- Then L_r ≥ min(w1, w2) · 0.315.

**D3 (CE floor; unverified by kernel).**
- Where y_t ≠ y_T, the minimiser of λ_s CE(p, y_t) + λ_r CE(p, y_T) puts mass λ_s/(λ_s+λ_r) and λ_r/(λ_s+λ_r) on the two targets.
- The floor is (λ_s+λ_r) · h(λ_s/(λ_s+λ_r)), which is ln 2 at equal weights of 0.5.
- The argmax follows the step label iff λ_s > λ_r, which predicts a threshold in the ratio.

**D4 (spurious roots; scope narrowed).**
- The final-only zero set {Φ : Φ^T = S^T} contains Φ = S^s with T(s−1) ≡ 0 mod ord(S).
- This applies to finite-order permutation tasks.
- The toy did not exhibit it (§4).

**D5 (posterior-only regret).** See §4.3.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

### 4.1 Round 1 (Alchemist)

- **Action:** `run_rlt_4arm_loss_factorial_high_weight`, executed with no fallback.
- **Proxy:** high weight best separates H1, H2 and H3.
- **Observation sha256:** `be1de241…f276ff49`.

Adapter `rlt_stepwise_vs_terminal_supervision_cpu`: 2 training visits, 3 OOD visits, seed 137, 128 tasks.

| Arm | w=0.25 ID acc | w=0.25 OOD acc | w=0.25 OOD MSE | w=1.5 ID acc | w=1.5 OOD acc | w=1.5 OOD MSE |
|---|---|---|---|---|---|---|
| terminal_only | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| terminal_repeated | 0.8672 | 0.6172 | 0.013819 | 0.0859 | 0.0234 | 0.292485 |
| stepwise_exact | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| stepwise_shuffled | 0.4766 | 0.2266 | 0.039948 | 0.0078 | 0.0 | 1.000677 |

- **Receipts:** `7fd231ae…b8c530ed` (w=0.25) and `0e2bbbbc…a45cf849` (w=1.5).
- **Adapter flags:** `stepwise_beats_repeated_on_ood = true` and `shuffled_control_fails = true`.

**Reading.**
1. Repeated-terminal harm is dose-dependent. It appears in distribution as well as out of depth, so in this toy it is not a pure extrapolation failure. That fits an unsatisfiable-target account (D1).
2. Exact step labels are harmless at both weights and shuffled ones are destructive, so label content matters.
3. Terminal-only is at ceiling. The toy gives no evidence that stepwise labels help beyond final-only.
4. The adapter's own scope statement applies: "verifies gradient directionality only, NOT a 1B neural transformer measurement". It is also not a measurement of the 552-parameter TRM.

### 4.2 Round 2 (Rat)

- **Action:** `test_value_aware_aux_on_revocation`, executed with no fallback.
- **Observation sha256:** `3a801c15…7a7d8f20`.
- **Payload:** identical to Round 1, with all three adapter receipts unchanged.
- **What this shows:** the adapters are deterministic.
- **What it does not show:** anything about a trained value-aware auxiliary. No such result was returned.

### 4.3 Revocation oracle (both rounds)

Adapter receipt `0942c6c4…f5e598ce`; inner receipt `3f5e572f…e56b46be`.

| Quantity | h | h′ |
|---|---|---|
| Marginal | 5/8 | 5/8 |
| Value of act | 1/16 | 1/16 |
| Value of abstain | 0 | 0 |
| Value of wait | 1/8 | 0 |
| Optimal action | wait | act |
| Post-revocation optimum | abstain | act |

- The posterior-only minimum expected regret is 1/32.
- Consistency check, assuming equal weight on h and h′ (my assumption):
  - Always act: regret (1/16 + 0)/2 = 1/32.
  - Always wait: regret (0 + 1/16)/2 = 1/32.
  - Always abstain: regret 3/32.
- **Implication:** an auxiliary that only matches posterior marginals cannot be decision-sufficient. This parallels the shock, where a good likelihood proxy coexists with the wrong behaviour.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock (Round 1): `objective_improves_loss_degrades_causality`.** The description states:
- an NLL gain of −0.18 nats;
- repeated-terminal collapse to 19.5% OOD;
- a shuffled control matching 94% of the gain.

**Provenance audit.**
- None of the three figures appears in the adapter outputs.
- The adapters report MSE, not NLL.
- Both auxiliary arms show worse in-distribution MSE than baseline.
- Observed repeated-terminal OOD accuracy is 61.7% and 2.3%, not 19.5%.
- I therefore accept the shock as a scenario premise that defines the repair task, not as a measurement.

**Diagnosis under the premise.** If a shuffled-label twin recovers most of an auxiliary's loss gain, the gain is regularisation and not task information. Selecting on NLL is then invalid.

**Belief revision.**
- Confidence that repeated-terminal is harmful went up (theorem plus toy).
- Confidence in "stepwise is needed over final-only" went down (toy ceiling).
- H2 is down but still open.
- TTC is unchanged, because it is untested.
- New commitment: no auxiliary is credited without a shuffled twin and an OOD-accuracy criterion.

## 6. Lean 4.35 Formal Verification Status

There is one receipt and no others.

| Field | Value |
|---|---|
| Round | 1 |
| File | `reports/dg_rpg_01/lean/GW-06_r1.lean` |
| `verified_lean_kernel` | true |
| Theorems | `repeated_terminal_forces_idempotent`, `no_zero_repeated_terminal_loss` |
| Axioms | none for either theorem |

Caveats:
- I was given the theorem names and axiom lists, not the Lean source. The match between the formal statements and D1 is my reading of the names, and the exact hypotheses should be checked against the file.
- There is no Round-2 Lean receipt.
- Not kernel-verified: D2, D3, D4, the 1/32 oracle (exact rational, but outside Lean), and every empirical statement.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**ANVIL-SG.**

L = CE_final + λ_s Σ_t CE(R a_t, y_t) + g_SG · λ_aux · L_aux, with λ_r = 0.

- **Shuffle-gap gate g_SG.** It is detached and recomputed at each checkpoint. It equals 1 only if the auxiliary's held-out-depth accuracy gain over aux-off exceeds its shuffled twin's gain by a preregistered margin.
- **Selection metric.** Depth-OOD accuracy, never NLL alone.
- **Optional L_aux.** Round-1 TTC, which is unvalidated.
- **Value-aware lesson from §4.3.** Auxiliary targets should carry decision-relevant state, not marginals alone.

**Controls.**
- Aux-off arm.
- Shuffled twin at matched gradient norm.
- Repeated-terminal anchor.
- Norm-matched stepwise versus repeated-terminal.
- A λ_r/λ_s grid at fixed total weight.
- Random-basis and same-visit donors, if TTC is used.
- At least 6 paired seeds.

Nothing in this recipe has been run.

## 8. Error & Repair Taxonomy

| Class | What went wrong | Repair |
|---|---|---|
| Prediction–scope mismatch | I expected final-only to fail OOD, but the toy shows 1.0. | Restrict D4 to tasks with spurious roots, and design the gym so they exist. |
| Non-differentiating observation | Round 2 returned Round 1's payload, spending 2 compute units for no new data. | Check the action-to-adapter mapping against memory before spending. |
| Proxy-metric and narrative overreach | Shock figures are absent from the receipts, and NLL is not the target. | Tag them as premises, and use the shuffle-gap and OOD-accuracy criteria. |
| Single-seed inference (latent) | All toy numbers come from seed 137. | Use descriptive language only, and at least 6 seeds next. |

## 9. Counterexamples, Limitations & Open Questions

- **Counterexample to "posterior suffices":** h and h′ in §4.3.
- **Counterexample to my own D4-as-general-claim:** terminal_only is OOD-perfect in the toy.
- **Theorem scope:** it assumes a clock-free tied cell and exact readout. A cell with a visit clock, or RLT's linear clock, escapes it. Whether real cells exploit that route is the open clock-leakage question.
- **Toy limits:** 2D, linear, 2 → 3 visits, one seed, MSE loss. The gap to depths 4/6/8 on a graph TRM is not bridged.
- **Open questions:**
  - Is there a ratio threshold, or is damage monotone? Two weights cannot tell.
  - Does H2 survive norm matching?
  - Is H4 separable from H1 on short-orbit graphs?
  - Does TTC do anything?
  - Does the 19.5% figure correspond to some intermediate weight? This is unknown.

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Next gym: `test_shuffled_negative_control_gate`.** It is the only candidate action that addresses the shock repair and has not been run.

- **Design:** adapter `rlt_stepwise_vs_terminal_supervision_cpu`, extended with:
  - at least 6 seeds;
  - weights {0.25, 0.5, 1.0, 1.5};
  - joint (λ_s, λ_r) cells;
  - gradient-norm-matched arms;
  - the shuffle-gap gate decision per arm.
- **Pass criteria:**
  - the gate rejects terminal_repeated and stepwise_shuffled in every seed;
  - the gate does not reject stepwise_exact;
  - sign-consistent orderings across seeds.
- **Budget:** about 2 compute units and 2 verifier calls per invocation. Remaining: 6 compute units, 4 verifier calls, 24 minutes.

**Reproducibility pins.**
- **Observations:** R1 `be1de2414c6b8ff28abd8aba8146bd540265d95d07a2ac4f8499b044f276ff49`; R2 `3a801c15616764331ec651c15231507c2ba712f8a3f6c54aba6795677a7d8f20`.
- **Adapter receipts:**
  - w=0.25: `7fd231ae8f2fc32e080d5d6a845386e9749411fce33f324a5cf8f655b8c530ed`
  - w=1.5: `0e2bbbbc8251bb8bd864ff96f80ff557636fe3f6eb00535df9ea8b48a45cf849`
  - oracle: `0942c6c4207d364fb4cba9c3ec50d857d3014d3a39834fdbea624c30f5e598ce`
  - inner oracle: `3f5e572f3f54986526ae65e079b6d69368beeaab8d711d472e7e4312e56b46be`
- **Configuration:** seed 137, n_tasks 128, train_visits 2, ood_visits 3, aux_weight ∈ {0.25, 1.5}.
- **Lean:** `reports/dg_rpg_01/lean/GW-06_r1.lean`, re-checked under Lean 4.35 with the axioms printed for both theorems.

I was not given command lines for the adapters and do not invent any. Rerun via the environment's action interface and compare receipts byte for byte.
