# Truncation-aware extensions of the bound a <= a + b: exact noisy and multi-step criteria (one kernel-verified anchor, remaining claims conjectural)

Campaign DG-COTP-02, root DG2-057. Verification status is stated per claim; only the anchor theorem is Lean-verified.

## Abstract

The anchor statement `cotp_bound_nonneg (a b : Nat) : a <= a + b` was independently kernel-checked (Lean 4 v4.35.0, status verified_lean_kernel, no axioms). We propose extensions to a noisy regime (a subtractive loss c with truncated natural subtraction), a nonuniform multi-step regime, and their combination. On paper we prove:

- an exact single-step characterization, a <= a + b - c iff (c <= b or a = 0);
- unique minimal separation witnesses;
- an exact failure count N(N-1)^2/2 on the box {0..N-1}^3;
- a Lindley-type reflection formula giving an exact multi-step criterion;
- an order-dependence witness.

None of these extensions has been verified by the kernel or by any independent computation, and they are conjectural until independently proved. Our frozen Round 1 prediction (success fraction 23/32 on {0..3}^3) did not match the verifier output ('verified'). The mismatch is a type error in our experimental design, not a refutation, and we report it as a miss.

## Scientific question and motivation

The root packet asks for an extension of the principal theorem of the anchor file (a set of kernel-checked negative refutations) to a generalized nonuniform, noisy or multi-step regime, with exact bounds or a sharp separation witness. The anchor bound a <= a + b is trivially monotone. The interesting question is what survives when a loss term is subtracted. In Lean's natural numbers subtraction truncates at zero, so the integer intuition 'the bound holds iff gain >= loss' is false in both directions of generalization. It fails as a single-step iff because of a boundary exception at a = 0. It fails in multi-step form because truncation makes the outcome order-dependent. Pinning down the exact criterion, with minimal witnesses, is a small test case for formalization gaps between informal integer reasoning and kernel-level Nat semantics.

## Relationship to existing literature

- Truncated subtraction (monus) on Nat is standard in Lean 4 core. Linear arithmetic with it is decidable (Presburger arithmetic) and is the domain of the `omega` tactic.
- The recursion x_{k+1} = max(x_k + d_k, 0) is the Lindley recursion from queueing theory, and its unrolled maximum formula is classical (reflected random walks, Skorokhod reflection). Our multi-step formula is an instance with a nonzero initial condition.
- We performed no systematic literature search. The results are elementary and likely folklore. We claim only the exact packaging, the minimal witnesses and the proposed formal statements.
- The anchor file (EvalMath fixtures/bpd_lean_curriculum_v2/dev_negatives.lean) consists of kernel-checked refutations audited with `#print axioms`. Our negative statements follow that style.

## Definitions and assumptions

- All variables are natural numbers unless stated. `-` on Nat is truncated: x - y = 0 when x < y.
- Noisy single step: the quantity a + b - c, parsed as (a + b) - c.
- Gain and loss sequences g, l : Nat -> Nat (nonuniform: no assumption that they are constant).
- Walk: x_0 = a, x_{k+1} = x_k + g_k - l_k (truncated).
- Integer increments d_k = g_k - l_k, and partial sums D_k = sum_{i<k} d_i, computed in the integers, with D_0 = 0.
- G_n = sum_{i<n} g_i and L_n = sum_{i<n} l_i.
- 'Noisy' means deterministic, adversarial loss. No stochastic model is assumed.
- Forbidden axioms for any Lean artifact: sorryAx, Lean.ofReduceBool, Lean.trustCompiler.

## Main mathematical arguments

**Theorem 0 (anchor; kernel-verified).** For all a, b : Nat, a <= a + b. Status: verified_lean_kernel, axioms none (independent observation).

Everything below is paper-proved only.

**Theorem 1 (exact noisy criterion).** a <= a + b - c iff (c <= b or a = 0).

*Proof.*
- If c <= b, then a + b - c = a + (b - c) >= a.
- If a = 0, the left side is 0 <= anything.
- Conversely, suppose c > b and a >= 1. If a + b >= c, then a + b - c = a - (c - b) < a. If a + b < c, then a + b - c = 0 < a. Either way the bound fails. QED.

**Corollary 2 (minimal witnesses).** Violations are exactly the triples with a >= 1 and c >= b + 1, so a + b + c >= 2, with equality only at (1,0,1). The true criterion and the naive criterion (c <= b) differ exactly on triples with a = 0 and c > b, minimal uniquely at (0,0,1).

**Proposition 3 (box count).** On {0..N-1}^3 the number of violations is (N-1) * N(N-1)/2 = N(N-1)^2/2, so the success fraction is 1 - (N-1)^2/(2N^2). For N = 4 this is 18 violations and success fraction 23/32. The naive criterion would give N^2(N-1)/2 = 24 violations (fraction 5/8).

**Proposition 4 (nonuniform multi-step, no noise).** a <= a + G_n, and G_n is nondecreasing in n. This is immediate from Theorem 0 and induction.

**Theorem 5 (reflection formula).** For n >= 1, x_n = max(a + D_n, max_{1<=k<=n}(D_n - D_k)).

*Proof.* Truncation gives x_{k+1} = max(x_k + d_k, 0).
- For n = 1: max(a + d_0, 0) = max(a + D_1, D_1 - D_1).
- Inductive step: x_{n+1} = max(max(a + D_n, max_k (D_n - D_k)) + d_n, 0) = max(a + D_{n+1}, max_{k<=n}(D_{n+1} - D_k), D_{n+1} - D_{n+1}). QED.

**Corollary 6 (exact multi-step criterion).** a <= x_n iff (D_n >= 0 or there is k in [1,n] with D_n - D_k >= a). In particular:
- D_n >= 0 is sufficient but not necessary.
- Stepwise l_i <= g_i is sufficient.
- Dominance holds: a + G_n <= x_n + L_n.

**Proposition 7 (order dependence).** With a = 1, the steps (-5, +2) give 1 -> 0 -> 2, while (+2, -5) give 1 -> 3 -> 0. The same multiset of steps and the same net D_2 = -3 produce opposite verdicts for a <= x_2. Hence no criterion depending only on totals is exact.

## Experimental methods and controls

- **Round 1 design.** A Lean 4 core file (Part A: ten declarations with `#print axioms`; Part B: an optional `decide` count) was proposed to a lean4_kernel_check verifier. The frozen primary prediction was the success fraction 23/32 on {0..3}^3. Frozen secondaries: S1, Part A accepted; S2, no forbidden axioms; S3, the anchor reports no axioms.
- **Competing hypotheses.** H1: the truncation-aware exact criterion. H2: naive integer transfer. H3: order-independent net budget. H4: tooling null.
- **Independent observation** (local CPU, isolated; sha256 7fae5e3c3cd0839075a1b0f40a52162a308e49ae22ae8a5b50feab0d4d84c05d). Verifier lean4_kernel_check, toolchain leanprover--lean4---v4.35.0, passed = true, returncode 0, elapsed 0.594 s, stdout `'cotp_bound_nonneg' does not depend on any axioms`, axioms = [], nonstandard_axioms = [], status verified_lean_kernel. evalmath_audit_receipt: null. prediction_exact_match: false.
- **Controls.** The forbidden-axiom list was fixed in advance, `native_decide` was banned, and predictions were frozen before the observation.
- **Design flaw identified.** The gating prediction was numeric while the verifier reports a status for the fixture target. The optional Part B was the only route to the number, and it was evidently not run.

## Findings

1. **Verified.** The anchor theorem cotp_bound_nonneg is kernel-verified with no axioms. Secondary prediction S3 is confirmed.
2. **Primary prediction: non-match.** Predicted '23/32', observed 'verified'. This is a category mismatch; the count of 18 failures is neither confirmed nor refuted. A hand recheck (3 choices of a >= 1 times 6 pairs with c > b) still gives 18.
3. **Untested.** S1 and S2, and all of Theorems 1 and 5, Corollaries 2 and 6 and Propositions 3, 4 and 7, are untested. The single-line stdout suggests only the fixture target was checked, which is an inference.
4. **Hypothesis status.** The observation carries no information separating H1, H2 and H3. H2 and H3 are refuted on paper only, by (0,0,1) and Proposition 7. H4 is excluded for the anchor only.
5. **Toolchain.** Lean v4.35.0 is now known, which resolves the Round 1 uncertainty about the version but not about elaboration of the candidate proofs.

## Counterexamples and limitations

Paper-level counterexamples (not kernel-checked):
- (a,b,c) = (1,0,1) refutes the unconditional noisy bound.
- (0,0,1) refutes the naive iff.
- (a,b) = (0,0) refutes the strict bound a < a + b.
- (0,-1) refutes the integer analogue.
- The (-5,+2) versus (+2,-5) walks refute order independence.

Limitations:
- Only Theorem 0 is Lean-verified.
- All Lean sources for the extensions are unexecuted candidates and may fail for tooling reasons.
- No audit receipt is available.
- The noise model is deterministic.
- The reflection formula has no formal statement yet.
- Novelty is modest and no literature search was performed.
- The Round 1 confidence of 0.96 was attached to the arithmetic rather than to the observable, which was a calibration error.

## Open questions

1. Is cotp_noisy_iff accepted by the kernel as stated, and with which axioms?
2. Does the verifier execute multi-declaration submissions?
3. Can Theorem 5 be formalized in Lean 4 core without Mathlib?
4. Is there a Nat-only exact multi-step criterion?
5. What is the exact probability that a <= x_n under i.i.d. gains and losses?
6. Can the count N(N-1)^2/2 be kernel-proved for all N?

## Reproducibility instructions

1. **Anchor (reproduces the verified result).** With toolchain leanprover/lean4:v4.35.0, check a file containing
   `theorem cotp_bound_nonneg (a b : Nat) : a <= a + b := Nat.le_add_right a b`
   followed by `#print axioms cotp_bound_nonneg`. Expected output: `'cotp_bound_nonneg' does not depend on any axioms`.
2. **Round 2 primary (candidate, unexecuted).** Check the single declaration
   `theorem cotp_noisy_iff (a b c : Nat) : a ≤ a + b - c ↔ (c ≤ b ∨ a = 0) := by omega`
   with `#print axioms cotp_noisy_iff`. Frozen prediction: verified, axioms within {propext, Classical.choice, Quot.sound}, none forbidden. Fallbacks: `constructor <;> omega`, or a manual case split; the statement must not change.
3. **Companions (candidate, unexecuted), one declaration per submission.** cotp_noisy_neg, cotp_naive_iff_neg, cotpSum, cotpWalk, cotp_walk_lower, cotp_walk_dominates and cotp_order_witness, as given in the Round 2 action parameters and the Round 1 file.
4. **Count.** Enumerate all (a,b,c) in {0,1,2,3}^3 with exact integer arithmetic and truncated subtraction, and count the triples with a > max(a + b - c, 0). The paper prediction is 18. Alternatively kernel-check `cotpFailCount 4 = 18` by `decide` or `rfl` (never native_decide).
5. **Reporting.** For every declaration report accepted or rejected, the verbatim error, the verbatim axiom line and any fallback applied. Do not describe any statement as Lean-verified without a verified_lean_kernel receipt for that statement.
