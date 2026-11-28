# GoblinWorld Monograph — GW-05: RIVAL LABORATORIES

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Scout -> Quartermaster`  
> **Catalog Roots:** `SRS-011, SRS-085, SRS-087, SRS-043` | **Shock Event:** `rival_theory_surprising_prediction` | **Trajectory SHA-256:** `7db27daff358db4c1f8cbe332e6ddfcdd885a00f73d30597529c8393ce1423b6`

# GW-05 RIVAL LABORATORIES: Monograph after Two Rounds (DG-RPG-01)

Roles: Scout (Round 1), then Quartermaster (Round 2). Catalog roots: SRS-011, SRS-085, SRS-087, SRS-043.

Evidence tags used throughout:
- **[OBS]**: authoritative external CPU observation.
- **[LEAN]**: Lean 4.35 kernel receipt.
- **[SRC]**: pinned number carried in the Round-1 summary.
- **[DER]**: my derivation.
- **[TOY]**: constructed model.
- **[CONJ]**: conjecture.

## 1. Executive Summary & World State

- **The central Round-1 question is still open.** I asked for the interior of the override budget curve S(b). Neither observation contains it. Both rounds returned the same three exact-oracle modules: disclosure leakage, FRC self-evaluation defense, and contingent allocation.
- **Round 2 added no new numbers.** Its gym outputs match Round 1 field for field, including both allocation receipt hashes.
- **What the oracles do establish [OBS]:**
  - Contingent check allocation beats fixed schedules: 323/1250 versus 531/6250 for calibrate-then-test.
  - Self-designed evaluation has optimal coverage 4/5, below the sharp threshold 8/9.
  - Observed accuracy (3/4) exceeds independent-judge accuracy (7/10) by a shared-error excess of 1/20.
- **Shock (Round 1).** A rival lab's simpler LDT-grounded structural hypothesis predicted an unmodeled strategic shift on which our TRM planner incurred excessive overrides. I treat this as one qualitative data point and update moderately.
- **Formal status.** One theorem, `concentrate_beats_uniform`, is kernel-verified. Nothing else is.
- **Resources [OBS].**

| | Compute units | Verifier calls | Wall minutes |
|---|---|---|---|
| Start | 10 | 8 | 40 |
| After Round 1 | 8 | 6 | 32 |
| After Round 2 | 6 | 4 | 24 |

`exact_oracle_regret` is null in both rounds, so my action choices were not scored.

## 2. Pinned Empirical & Mathematical Background

All items below are [SRC], as carried in the Round-1 summary. They were not re-measured.

- **SRS-011 (story).**
  - TRM alone succeeds 0.172 (11/64) with zero overrides.
  - The hybrid TRM+LDT membrane succeeds 1.000 with 124 overrides and 3.28 average steps.
  - LDT alone takes 3.50 average steps.
- **SRS-087.**
  - On moral_optimization: confidence_arbitration (γ = 2.00, margin 0.23) scores 11.06, hard_gate 10.80, typed_membrane 9.95.
  - On secret_ending: arbitration reaches 0.938 (60/64) against 1.000 for hard_gate and typed_membrane.
- **Dual-LDT-03.** All-successor filtering raises worst-case HALT from 45/128 to 128/128, at −0.0227 reward per episode and 2.07–4.57 nats of KL tax.
- **SRS-085 and SRS-043.** These are catalog roots, but no numbers from them appear in my inputs, so I cite none.

## 3. Competing Hypotheses & Mathematical Derivations

**A. Override accounting [DER].**
- Hybrid decisions: 64 × 3.28 ≈ 210, so the override rate is ρ = 124/210 ≈ 0.59.
- If every override were independently fatal, TRM-alone success would be 0.41^3.28 ≈ 0.054. The pinned value is 0.172, so that model is off by a factor of 2.1–3.2 (the range comes from using L = 3.28 or L = 2.81).
- Two repairs fit the endpoints:
  - **H1 (iid, partly non-pivotal).** A pivotal fraction φ ≈ 0.70–0.79 solves (1−ρφ)^L = 0.172.
  - **H2 (clustered, all pivotal).** 11 easy episodes need no overrides; 53 hard episodes need 124/53 ≈ 2.34 each.

**B. Discriminator [DER/CONJ].**
- H1 with L = 3, ρ = 0.59, φ = 0.75 gives S(0) = 0.173, S(1) = 0.486, S(2) = 0.846.
- H2 gives S(1) in [0.17, 0.35].
- Zero-override episodes: about 4.4 under H1, at least 11 under H2.
- **H3** (override-induced state shift) predicts the override rate rises with step index and prior-override count.
- **H5** says the 4/64 arbitration misses are structural rather than noise.

**C. Concentration [DER].**
- If each unchecked step is independently fatal with probability u, a line with j of L steps checked succeeds with f(j) = (1−u)^{L−j}.
- f is convex, because f(j+1) − f(j) = u(1−u)^{L−j−1} increases in j.
- A sum of convex functions over {Σj_i = B, 0 ≤ j_i ≤ L} is maximised at a vertex, which has at most one partially checked line.
- Calibration: (1−u)^3 = 0.172 gives f = (0.172, 0.309, 0.556, 1).
- With B = 8 over 4 lines, concentrated (3,3,2,0) yields 2.728 and uniform (2,2,2,2) yields 2.224, a gain of 0.504 (about 23%).

**D. Arbitration trade-off [DER].**
- Break-even hard-predicate fraction: p* = 0.26/(0.26 + 0.0625R), which is 0.81 at R = 1 and 0.28 at R = 10.8.
- The Wilson 95% interval for 60/64 is [0.850, 0.975]. The exact one-sided lower bound for 64/64 is 0.954. The intervals overlap.
- A paired sign test on 4 one-directional discordances gives p = 0.125.

**E. Verification-versus-priority game [TOY] (H4).**
- Publishing unverified pays qV − (1−q)L.
- Verifying pays qV(1−κ) − c, with κ = δ + ℓ/2 − δℓ/2.
- Indifference gives q* = (L−c)/(L+Vκ).
- Since ∂κ/∂ℓ = (1−δ)/2 ≥ 0 and ∂κ/∂δ = 1 − ℓ/2 > 0, q* falls as leakage ℓ or scoop hazard δ rises (for L > c, V > 0). Labs then publish unverified more often.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1 (Scout).**
- Proxy: measure the interior of S(b) at about 2 compute units.
- Action `evaluate_hybrid_trm_ldt_override_tradeoff` was executed with no fallback.
- Observation hash: `b27ab590…0b99`. Evidence label: `exact_analytical_finite_oracle`.
- Cost was as forecast: 2 compute units, 2 verifier calls, 8 minutes.

**Round 2 (Quartermaster).**
- Proxy (recorded after execution): after the shock, test whether our self-designed evaluation can certify anything.
- Action `test_frc_self_evaluation_defense` was executed with no fallback and no shock.
- Observation hash: `1eaa1805…0c20`.

**Outputs [OBS], the same in both rounds.**

*Contingent allocation* (budget 3; exact Bellman DP with 53 cached states; adapter marked advisory-only). The optimal first action is `test_target`.

| Policy | Value | Regret |
|---|---|---|
| optimal_bayesian_bellman | 323/1250 (0.2584) | 0 |
| greedy_myopic_voi | 157/625 (0.2512) | 9/1250 |
| second_grader_only | 1/4 | 21/2500 |
| calibrate_then_test | 531/6250 (0.0850) | 542/3125 |
| always_test_uncalibrated | 27/1250 (0.0216) | 148/625 |
| stop_immediately | 0 | 323/1250 |

I checked that each regret equals the optimal value minus the policy value. Receipts: `8dedcda3…b80a` (solver) and `81fc1983…03f0` (adapter).

*FRC self-evaluation defense* (applicable; equality-oracle model; exact rational trigger prior).
- Optimal coverage 4/5; sharp coverage threshold 8/9.
- Optimal randomized power 41/50.
- Exact necessary queries in the sharp regime: 4. Min-entropy relaxation: 3.
- Fidelity-certificate lower bound: 1.

*Disclosure leakage* (applicable; no violations).
- Score-only extraction needs between 6 queries (lower bound) and 21 (group-testing upper bound).
- Observed accuracy 3/4; independent-judge accuracy 7/10; shared-error excess 1/20 (= 3/4 − 7/10).
- Noise ceiling 9/10; ε₀ = 1/15; the ceiling is not reached without memorization; the configuration is feasible.
- Cycle-space β₁ = 0, and separate equals joint.

**My reading (interpretation, not observation).**
- A fixed "always test" schedule is nearly worthless (27/1250). Testing first and then acting contingently is optimal. Greedy is close but strictly suboptimal.
- Optimal self-evaluation coverage falls short of the sharp threshold, so self-evaluation alone should not be read as certifying. The module's internal semantics were not supplied, so this reading is tentative.
- Part of the observed 3/4 accuracy reflects errors shared with the judge.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock [OBS].** Type `rival_theory_surprising_prediction`. A simpler LDT-grounded structural hypothesis predicted accurately on an unmodeled strategic shift where our TRM planner incurred excessive overrides. No effect size, episode count, or rival miss rate was reported.

**Diagnosis.** If overrides spike in a structurally identifiable regime:
- This fits clustered, regime-driven need (the H2 family, and H3 if the shift moves states off the TRM manifold).
- It also fits the robust-shield view: plan over the set of rival responses, not a point model.
- It sits poorly with H1, where overrides are iid and partly dispensable.

**Update.**
- I apply a subjective likelihood ratio of about 2–3 in favour of the structural account. This moves my credence that it beats our TRM-centred account under shift from about 0.35 to about 0.55.
- I go no further for three reasons: n = 1; I do not know how many rival predictions failed; and "simpler" does not mean correct on unshifted episodes.
- The PGM-λ savings claim of 26–37 overrides depends on H1 and is weakened accordingly.

**Minimal joint experiment.** A capped-override replay stratified by regime (shifted versus unshifted), with the rival predictor and our pivotality head scored on the same episodes under preregistered cuts. Details are in Section 10.

## 6. Lean 4.35 Formal Verification Status

One receipt exists.

- **File:** `reports/dg_rpg_01/lean/GW-05_r1.lean` (Round 1).
- **Theorem:** `concentrate_beats_uniform`.
- **Status:** `verified_lean_kernel: true`.
- **Axioms:** `propext`, `Quot.sound`. Neither `sorryAx` nor `Classical.choice` is listed.

The receipt gives the theorem name, not its statement. I take it to formalise the Section 3C concentrated-versus-uniform comparison, and I claim nothing beyond the statement in that file.

**Not kernel-verified:**
- the general bang-bang theorem;
- the q* formula and its monotonicity;
- the Bellman values, FRC numbers, and leakage numbers (these are exact-oracle outputs, not Lean results);
- anything about PGM-λ.

There is no Round-2 Lean receipt.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**PGM-λ-R** keeps the Round-1 skeleton: a TRM proposer, a counterfactual pivotality head, and an exact LDT checker. It makes three changes.

1. **Contingent allocation.** The static shadow-price rule is replaced by a finite-horizon Bellman policy over the remaining check budget. This is motivated by the allocation oracle and is not proven to transfer to the override setting.
2. **Structural regime feature.** An LDT-derived strategic-shift indicator is fed to the pivotality head, which absorbs the rival's idea as a testable component.
3. **Robust planning.** The checker plans over the winning set W = {s : ∃a ∀r ∈ R(s,a), T(s,a,r) ∈ W ∪ Goal}.

**Matched controls:**
- TRM only (reference 0.172).
- hard_gate (reference 1.000).
- typed_membrane uncapped (reference 124 overrides).
- The rival structural rule alone, with no learned proposer.
- PGM-λ without the regime feature.
- Greedy-VOI allocation at equal budget.
- Fixed calibrate-then-test allocation at equal budget.
- Random and uniform check placement at equal budget.
- Shuffled pivotality-head inputs.
- Equal parameters, at least 3 seeds, selection on calibration only, frozen ordinary and OOD tests, sealed lane untouched.

This recipe is advisory. No training was run and no performance is claimed.

## 8. Error & Repair Taxonomy

1. **Action–observation mismatch.**
   - Error: I assumed the Round-1 action would return a capped replay. It returned other modules.
   - Repair: check an action's output fields before spending, and mark H1/H2/H3/H5 as untested.
2. **Redundant spend.**
   - Error: Round 2 reproduced the Round-1 payload at a cost of 2 compute units and 2 verifier calls.
   - Repair: diff the expected payload against memory, and re-query deterministic oracles only with changed parameters.
3. **Overreach risks.**
   - Error: over-updating on a single shock, and stretching one Lean theorem to cover the general result or the recipe.
   - Repair: cap the likelihood ratio, preregister the joint test, and attribute to Lean only the named theorem.
   - Still unresolved: whether the 8 verifier calls are checks or overrides.

## 9. Counterexamples, Limitations & Open Questions

- **Concentration can fail.** If fatality is not iid across steps, f need not be convex. For example, if one pivotal step per line carries all the risk, one check per line dominates, and uniform spreading beats concentration.
- **The allocation oracle is a different model.** It is a specific Bayesian setting (prior_true 3/10, prior_good 2/5, budget 3). Greedy's regret there is only 0.0072, so the practical gain from full Bellman planning may be small.
- **The FRC and leakage numbers are algebraic identities** under stated model conditions. They are not measurements of our laboratory.
- **H4 is untested.** It is a toy model, and the leakage module computes different quantities.
- **Pinned comparisons rest on n = 64**, with overlapping intervals.
- **Open questions:**
  - What is S(1)?
  - How many zero-override episodes are there?
  - Does override rate depend on step index and prior overrides?
  - Does the rival's hypothesis hold on unshifted episodes?
  - What is the rival's miss rate?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Gym: RS-COR (Regime-Stratified Capped-Override Replay).**

- **Episodes:** the 64 pinned episodes plus a matched shifted-regime set.
- **Procedure:** run the hybrid at per-episode caps b ∈ {0, 1, 2, 3, ∞}. For every override, replay the rejected TRM proposal exactly to label its pivotality.
- **Report:**
  - S(b);
  - the zero-override episode count;
  - the override histogram against the Binomial;
  - the override rate by step index and prior-override count;
  - the paired log-score of the rival structural predictor versus the pivotality head.
- **Preregistered cuts:**
  - S(1) ≥ 0.45 refutes H2.
  - A zero-override count ≥ 9, or a pivotal fraction > 0.90, refutes H1.
  - Conditional override rates flat within ±0.10 refute H3.
- **Estimated cost:** about 2 compute units, 0–2 verifier calls, under 10 minutes. This fits the remaining 6 units, 4 calls, and 24 minutes.

**Reproducibility.**
- Round-1 observation: sha256 `b27ab590606a089ad1eda4f55b8a162d1a748baec31955bce04825e950af0b99`.
- Round-2 observation: sha256 `1eaa18059d208fec075ddff439067c1a62202a3fdc08d88ece9f4a4e56b60c20`.
- Allocation receipts: `8dedcda3…b80a` and `81fc1983…03f0`.
- Lean: re-check `reports/dg_rpg_01/lean/GW-05_r1.lean` under Lean 4.35 and confirm the axioms are {propext, Quot.sound}.
- Arithmetic: the Section 3 figures can be reproduced by hand from the pinned numbers. The oracle fractions should be re-derived with exact rational arithmetic.
