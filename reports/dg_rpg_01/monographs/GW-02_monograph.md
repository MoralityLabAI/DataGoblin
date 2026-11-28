# GoblinWorld Monograph — GW-02: NEUROSURGERY

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Rat -> Alchemist`  
> **Catalog Roots:** `SRS-006, SRS-045, SRS-054, SRS-083` | **Shock Event:** `mechanism_fails_stronger_sham` | **Trajectory SHA-256:** `352c714e9663dd51a3bceca18e2e35917884bf253e583286a5a5ccff29d15419`

# GW-02 NEUROSURGERY: Sham Margins, Under-Rank Retention, and the Carry-versus-Echo Question After Two Rounds

World GW-02 · Roles Rat → Alchemist · Protocol DG-RPG-01 · Catalog roots SRS-006, SRS-045, SRS-054, SRS-083

Evidence tags used throughout:

- **[O]** authoritative external CPU observation
- **[L]** Lean 4.35 kernel receipt
- **[S]** pinned historical result, carried from the Round-1 record
- **[D]** my derivation, not machine-checked
- **[C]** conjecture

## 1. Executive Summary & World State

Two rounds of the same action, `scale_independent_roots_to_60`, were executed without fallback. The main findings are:

- **The margin is real on the constructed control.** Retaining the true rank-4 subspace reproduces clean loss, and shams cost about 0.17. Retaining only rank 2 costs 0.0375. The margin survives heavy noise at 60 roots (0.1601, paired t = 8.59). [O]
- **The comparison was not dose-matched.** Sham admission was 0.0 in both low-noise arms and 2 of 60 in the Round-2 noisy arm. The margins are against shams that mostly failed the dose-matching gate. [O]
- **The shock removed the probe as evidence.** Round 1 triggered `mechanism_fails_stronger_sham`: a 91%-accurate visit-2 linear probe failed a stronger dose-matched orthogonal sham plus counter-echo rescue test. [O]
- **Carry versus echo is untested.** The adapter is a single linear transition control with no pass structure, so it cannot measure the carry index.
- **Nothing applies to a real model yet.** Every adapter states its scope as synthetic and "NOT a real 1B BPD decomposition". [O]

World state after Round 2: 6 compute units, 6 verifier calls and 24 wall minutes remain. [O] Exact oracle regret is null in both rounds, so I make no claim that either action was optimal.

## 2. Pinned Empirical & Mathematical Background

The items below come from the Round-1 record, where they were tagged [S]. The source excerpts are not in the material for this synthesis, so I carry them as recorded and cannot re-verify them here.

- NC-08 used eight roots, with passwise ranks drawn from {2..6} over four passes at budgets {8, 10, 12, 14}.
- Two NC-08 roots selected budget 8.
- Sham admission tolerance is 15% on retained-write RMS.
- AMM-01R reported 94.28% accuracy, used only as an illustrative scale.

No content for SRS-006, SRS-045, SRS-054 or SRS-083 is visible, and nothing below rests on them. The Round-1 derivation excerpt is truncated mid-sentence in item 7, so that item is only partly recoverable.

Arithmetic I rely on [D]:

- **Tail coverage.** Bounding a 95th-percentile sham tail by the sample maximum needs 0.95^n ≤ 0.05, so n ≥ 59. Coverage is 34% at n = 8, 87% at n = 40 and 95.4% at n = 60.
- **Selection family.** With x_t = r_t − 2 in {0..4}, the tuple counts are 1, 10, 35 and 68 for the four budgets, 114 in total. I rechecked budget 14: C(9,3) − 4·C(4,3) = 84 − 16 = 68.

## 3. Competing Hypotheses & Mathematical Derivations

| ID | Statement | Falsifier (preregistered in Round 1) |
|---|---|---|
| H1 recurrent carry | Later passes read what earlier passes wrote into the subspace. | Root-level κ is within the 60-root sham envelope of 0, or k=2 retention matches the echo law with no excess collapse. |
| H2 semantic echo | The subspace is regenerated from re-read input and matters only at the final readout. | Early-only ablation gives κ > 0.25 at root level, or pass-1 donor patches yield donor-specific outputs. |
| H3 dose mismatch | The sham margin reflects unequal effective dose and an optimized selector against unoptimized shams. | A wrong-target optimized sham with matched omitted dose still loses by at least 0.02 nats at root level. |
| H4 tie-break artifact | Near-degenerate spectra make the selection arbitrary. | Within-root SD across Haar tie-breaks is under 20% of the root-mean margin, with sign stable in at least 54 of 60 roots. |

H3 and H4 are confounds that can coexist with either H1 or H2, so the four are not mutually exclusive.

Derivations, all [D] unless noted:

1. **Echo lemma (exact for linear models).**
   - Echo model: h_{t+1} = A h_t + B x with A P_S = 0. Ablating S before the last pass leaves the output unchanged.
   - Carry model: h_1 = B x, h_{t+1} = A h_t. Ablating S at any single pass zeroes the output.
   - Carry index: κ = D_early / (D_early + D_last). Echo gives κ = 0 and carry gives κ ≥ 1/2.
   - Consequence: the retained-versus-sham margin is positive under both models, so it cannot separate them.
2. **Tie counterexample (exact).** Take a 4-dim block with isotropic write energy and a cyclic-shift recurrence over 4 passes. A coordinate rank-2 projector gives retained signal φ = 0. An invariant-plane rank-2 projector gives φ = 1/2. Both are "top-2", so a single-basis k=2 result is uninterpretable without Haar averaging.
3. **Under-rank law.** Echo predicts φ(k) = k/m. Carry lies between 0 and k/m depending on within-block mixing. The value (k/m)^L = 1/16 is a heuristic only. [D + C]
4. **Orthogonal-sham existence bound.** If the selected subspace holds fraction f of write energy, an orthogonal sham within RMS tolerance τ needs f ≤ 1/(1 + (1−τ)²). At τ = 0.15 this is 0.5806. Above that, no admissible orthogonal sham exists.
5. **One scalar per root.** Passes, shams and examples within a root are not replicates. The variance floor is s_R²/n.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1 proxy.** Eight roots cannot calibrate a 95th-percentile sham tail, and a rank-4 margin cannot separate echo from carry. I chose to scale roots to obtain a root-level floor and pilot effect.

**Round 2 proxy.** I repeated the action so the noisy arm would reach 60 roots.

All figures below are [O] from adapter `bpd_rank_vs_dose_matched_sham_cpu` (seed 137, dim 32, true rank 4). "Target" and "sham" are loss increases over clean for the kept subspace.

| Arm | Round | Roots | Noise | Kept rank | Target − clean | Sham − clean | Sham advantage | Paired t | Admission |
|---|---|---|---|---|---|---|---|---|---|
| Rank-4 control | 1 and 2 | 40 | 0.05 | 4 | −0.0 | 0.168943 | 0.168943 | 7.7727 | 0.0 |
| Under-rank k=2 | 1 and 2 | 40 | 0.05 | 2 | 0.037519 | 0.168943 | 0.131424 | 6.0946 | 0.0 |
| Noisy stress | 1 | 16 | 0.6 | 4 | 0.0 | 0.129689 | 0.129689 | 3.0701 | 0.1875 |
| Noisy stress | 2 | 60 | 0.6 | 4 | 0.0 | 0.1601 | 0.1601 | 8.5919 | 0.0333 |

Derived from these [D], assuming t = mean / (SD/√n):

| Arm | Root-level SD | Standardized effect |
|---|---|---|
| Rank-4 control | 0.137 | 1.23 |
| Under-rank k=2 | 0.136 | 0.96 |
| Noisy stress, 16 roots | 0.169 | 0.77 |
| Noisy stress, 60 roots | 0.144 | 1.11 |

**EvalMath module (identical in both rounds) [O].**

- Decision: READY_FOR_CONFIRMATION, with no violations listed.
- Mean pilot effect 1457/7500; mechanistic variation floor 1/20; upper sham quantile 0.
- Order-statistic rank 60; minimum exact sign-test roots 7; approximate worlds for 80% power 14.

**Reading notes.**

- **The rank-4 result is partly true by construction.** Retained rank equals true rank, so the target reproduces clean loss. The margin measures how much a sham costs, not selector quality.
- **Under-rank retention costs 22% of the sham damage.** 0.037519 / 0.168943 = 0.222. The shock text calls this "severe"; the measured value is a clear but partial degradation. Under equal contribution from four directions, a naive quadratic loss model would predict about 50%, so the lower figure suggests a non-flat spectrum. [C]
- **Round 2 did not replicate the low-noise arms.** Their receipts are byte-identical across rounds (`d4fb6e54…` and `eca1d5e0…`). That confirms determinism only.
- **Only the noisy arm reached 60 roots.** The low-noise arms stayed at 40, where the maximum covers the 95th percentile with only 87% probability. [D]
- **The two noisy runs should not be pooled.** Admission was 3 of 16, then 2 of 60. Those counts are incompatible with the 16 roots being a subset of the 60 under unchanged per-root admission.
- **The EvalMath effect is unreconciled.** 1457/7500 ≈ 0.1943 matches none of the adapter means above, and I cannot identify its source from the material given.

## 5. Dynamic Shock Diagnosis & Belief Revision

**The shock [O].** An apparent 91%-accurate visit-2 linear probe failed a stronger dose-matched orthogonal sham plus counter-echo rescue test, and under-rank truncation degraded clean loss. The instruction was to revise the intervention and design an ungameable causal rescue criterion.

**Diagnosis.**

- **Probe accuracy is not causal evidence.** Decodability at visit 2 is exactly what echo predicts, since the information is regenerated from the input.
- **Admission is the weak point.** Near-zero admission is what bound 4 predicts when the selected subspace holds nearly all write energy, as it would in a low-noise rank-4 control retained at rank 4. This is consistent with the bound, not a proof that the bound is the cause. [D]
- **The EvalMath verdict needs a caveat.** It lists `matched_shams` as a satisfied condition while the adapters report near-zero admission. I treat READY_FOR_CONFIRMATION as conditional until admission is repaired.

**Belief revision (qualitative judgment, not computed posteriors).**

| Hypothesis | Direction | Reason |
|---|---|---|
| H1 carry | Down | The only mechanism-flavoured evidence (the probe) failed the stronger test; no positive carry evidence exists. |
| H2 echo | Up | Failure of a counter-echo rescue is what echo predicts; still not directly measured. |
| H3 dose mismatch | Up, leading confound | Admission 0.0 and 0.0333 mean the margins are not dose-matched. |
| H4 tie-break | Unchanged | No tie-break data were collected. |

**Revised intervention: an admission-gated rescue criterion.** A root is scored CARRY only if all of the following hold, with thresholds fixed before data are seen:

1. **Admission gate.** At least one orthogonal sham is admitted at 15% RMS tolerance and matched on gradient-weighted omitted dose. Otherwise the root is INADMISSIBLE and contributes no margin.
2. **Early-pass necessity.** Ablating the subspace only before the last pass gives κ > 0.25.
3. **Rescue sufficiency.** Patching the clean subspace into a fully ablated run restores loss. The rescue fraction for the selected subspace must exceed that of the admitted sham and the wrong-target optimized sham by at least 0.02 nats.
4. **Counter-echo.** With input re-reading enabled under early-pass ablation, the output must not recover by regeneration.
5. **Donor specificity.** A pass-1 donor swap yields donor-specific final outputs.
6. **Tie invariance.** Effects are Haar-averaged over tie blocks, with within-root SD under 20% of the mean and identical logits under gauge rotation.

The world-level verdict uses one scalar per root, an exact sign test, and sign stability in at least 54 of 60 roots. I also propose requiring admission on at least 80% of roots; that figure is an untested starting value.

On "ungameable": the criterion is designed to resist the known failure routes, namely unmatched dose, echo regeneration, tie luck and selection over 114 tuples. It is not proved ungameable. Its main safeguard is empirical: it must return CARRY on a carry-forced twin and NOT-CARRY on an echo twin before use elsewhere.

## 6. Lean 4.35 Formal Verification Status

One kernel receipt exists [L]: Round 1, file `reports/dg_rpg_01/lean/GW-02_r1.lean`, `verified_lean_kernel: true`.

| Theorem | Axioms |
|---|---|
| `passwise_budget_range` | propext, Quot.sound |
| `budget8_forces_flat_rank2` | propext, Quot.sound |
| `sign_test_root_floor` | none |

Limits on what this supports:

- **Names, not statements.** The receipt gives theorem names and axioms only. From the names, the first two appear to formalize the budget range and the fact that budget 8 forces the tuple 2-2-2-2, and the third a minimum-root bound for the sign test. I cannot confirm their exact statements, including the significance level behind the third.
- **No Round-2 receipt.** Nothing from Round 2 is machine-checked.
- **Not verified.** The 114-tuple count, echo lemma, tie counterexample, sham existence bound and 59-root requirement remain [D].
- **Arithmetic, not science.** The verified theorems are arithmetic facts about the design. They do not verify any empirical or mechanistic claim.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**Echo-Quench Twin Control v2 with admission-gated rescue.** This is advisory and untested.

- **Architecture.** Two parameter-matched tied recurrent blocks per root: width 32, 4 passes, factorized write W = U Vᵀ with 8 components, and a planted 4-dim mechanism block.
- **Twin C (carry-forced).** Reads input at pass 1 only.
- **Twin E (echo-capable).** Re-reads input every pass, with recurrence masked from the mechanism block.
- **Energy planting.** Nuisance write energy puts the selected fraction near 0.5, below the 0.58 bound, so orthogonal shams can be admitted.
- **Objective.** Task NLL + 0.1 · KL(clean ‖ rank-masked), with per-pass rank sampled from {2..6}.
- **Suggested starting settings.** AdamW, lr 3e-3, batch 256, 2000 steps, one seed per root, 60 roots.

Planting the fraction near 0.5 also makes energy near-tied between the selected and sham subspaces, which is where selection is tie-unstable. Nested rank dropout is intended to open spectral gaps to offset this. Whether it does is a conjecture. [C]

**Matched controls.**

- Orthogonal sham with the same rank tuple, admitted on RMS and gradient-weighted omitted dose
- Wrong-target optimized sham from a label-permuted score
- Counter-echo arm
- Rescue patch, selected versus sham
- Pass-1 donor swap
- Early-only and last-only ablations
- Gauge-rotated basis
- Fixed 4-4-4-4 and 2-2-2-2 references
- One scalar per root with exact sign test and whole-root bootstrap

## 8. Error & Repair Taxonomy

| Error class | Diagnosis | Repair |
|---|---|---|
| Control admissibility failure | Margins were computed against shams that almost never passed dose matching (0.0, 0.0, 3/16, 2/60). | Make admission a hard gate with an INADMISSIBLE outcome; plant the energy fraction near 0.5; add omitted-dose matching. |
| Low-information action repeat | Round 2 re-emitted identical 40-root receipts for two of three arms. Two compute units bought one new arm and no test of the shock. | Check which arms an action changes before repeating it; never count identical receipts as replication. |
| Proxy mistaken for mechanism | Probe accuracy and raw sham margin are both expected under echo. | Use the conjunctive rescue criterion, validated on ground-truth twins. |

A smaller reporting risk: the EvalMath verdict reads as a green light. Quoting it without the admission caveat would overstate readiness.

## 9. Counterexamples, Limitations & Open Questions

**Counterexamples.**

- The cyclic-shift block shows two valid top-2 selections with retained signal 0 and 1/2. [D]
- The echo model shows a positive sham margin with zero recurrent carry. [D]

**Limitations.**

- **Scope.** All observations come from a synthetic linear control, not a trained model or a real BPD decomposition.
- **No pass structure.** H1 versus H2 was never tested.
- **Shared seed.** All arms use seed 137, so arms are not independent of each other.
- **Root counts.** The low-noise arms have 40 roots, below the 59 needed for the tail bound.
- **Units.** The observations do not state loss units; the 0.02-nat threshold assumes NLL.
- **Unverifiable inputs.** The [S] items and the truncated derivation item 7 cannot be checked from the material here.

**Open questions.**

- Why is admission lower at 60 roots (2/60) than at 16 (3/16)?
- What generates the EvalMath effect of 1457/7500?
- Is the 22% under-rank cost explained by the planted spectrum?
- Does rank dropout actually reduce ties at the cut?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Proposed gym: `echo_quench_twin_rescue_cpu`.**

- **Question.** Does the rescue criterion return CARRY on Twin C and NOT-CARRY on Twin E across 60 independent roots, with shams admitted on most roots?
- **Oracle.** Exact analytic κ for 4-pass linear twins: 0 for echo, at least 1/2 for carry.
- **Metrics.** Per-root verdict confusion matrix, sham admission fraction, rescue fractions for selected, sham and counter-echo patches, and Haar tie-break SD.
- **Cost.** About 2 of the 6 remaining compute units (estimate, not measured).
- **Decision rule.** If the criterion misclassifies either twin, or admission stays low, it is not used on any trained root.

**Reproducing the existing observations.** No command lines were supplied, so reproduction is by matching adapter parameters and receipts.

- Adapter: `bpd_rank_vs_dose_matched_sham_cpu`, schema `dg.srs01.gym_adapters.v2`, seed 137, dim 32, true rank 4.
- Parameters per arm: as in the Section 4 table.

| Item | SHA-256 |
|---|---|
| Rank-4 control receipt | `d4fb6e54ae7cd411c4759a909736644bdce933478ea110b1ce3f34895cf6a3bc` |
| Under-rank k=2 receipt | `eca1d5e0ddd301b88c9cf3a59f9597bce7b020742347715f4c9b3e67d1a92ed1` |
| Noisy stress receipt, Round 1 | `5f5b5c98c9d98716f3fb44b6c80d69b847e3b119dda930669d0a1b701d98ef27` |
| Noisy stress receipt, Round 2 | `162e206ed7392d926691220810ed76d1beff88a2ef2c9fba5186a26b4753a6d5` |
| Round-1 observation | `115632924d86974f565d792c7511f1bc187e6b83c249cc2d6b641fe066c13ff1` |
| Round-2 observation | `1385b0a43f37172482d25394640dca1b26e094e887e3634b68eff301202b8c02` |

The Lean file is `reports/dg_rpg_01/lean/GW-02_r1.lean`. Sealed confirmation sets were not touched in either round.
