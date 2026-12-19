# Commit-until-hit at three hits: a verified base inequality, a constant-miss dichotomy, and a Lean roadmap (DG-COTP-02, root DG2-010, Round 2)

## Abstract

EvalMath's feedback-lattice note asserts that commit-until-hit (CUH) policies are optimal when at most two hits exist (its Theorem 11) and reports that this fails for three hits from category size 14. This report records the outcome of one independent verification and what can and cannot be concluded from it.

A local, CPU-only Lean 4 kernel check (toolchain v4.35.0) returned `verified_lean_kernel` for the fixture lemma `cotp_bound_nonneg (a b : Nat) : a <= a + b`, with no axioms. This is the only machine-verified statement in the report. It is elementary and does not bear on the 3-hit failure.

The remaining results are hand proofs:

- a structural dichotomy (Proposition P and Corollary D) that localizes any strict 3-hit gap to informative non-hit observations or to a restricted CUH class;
- closed forms for committed probing cost in a uniform toy model, 2(m+1)/3 for two hits and 3(n+1)/4 for three;
- the observation that this toy model has zero gap at every size, so the reported failure must come from features the toy lacks.

We give a core-only Lean 4 candidate for the 2-hit base lemma, not yet verified. The cause of the threshold 14 remains conjectural.

## Scientific question and motivation

The root question has three parts:

1. Diagnose the structural cause of the 3-hit failure of CUH.
2. Verify an algebraic identity by symbolic algebra.
3. Produce a clean Lean 4 skeleton for the 2-hit base lemma.

The motivation is evaluation-feedback leakage. An adaptive agent that queries an evaluator learns about hidden labels through whatever feedback channel is exposed. Knowing when a simple policy class such as CUH is optimal tells us when a leakage bound computed for that class is tight. A failure at 3 hits means that bounds derived for CUH understate what an adaptive agent can extract. The structural reason matters for designing disclosure rules.

## Relationship to existing literature

Pinned anchors (taken as given, text not re-audited here):

- `EvalMath@7c9214f128f8:paper/evaluation_feedback_lattice.md`: feedback channels as a lattice; Theorem 11; the size-14 counterexample.
- `EvalMath@7c9214f128f8:lean/CLAIMS.md`: the Lean claim ledger.
- `MathCan@e0347e33a9a1:MathCan/BasinCapture.lean`: finite basin capture and external ambiguity.

The mathematics used is standard: triangular and tetrahedral closed forms, the hockey-stick identity, the expected position k(n+1)/(k+1) of the k-th success in sampling without replacement, and the sufficiency of deterministic policies in finite decision problems with perfect recall. The dichotomy in Proposition P is an instance of the general fact that open-loop and closed-loop control coincide along any path on which observations are predictable. We claim no novelty for these ingredients. The contribution is their assembly into a falsifiable diagnosis for this root.

## Definitions and assumptions

**Sequential model (assumed framework).** A hidden state theta is drawn from a known prior on a finite set. At rounds t = 1..T the agent chooses an action a_t and receives an observation o_t that is a function of theta and of a_1..a_t. Utility depends on theta and the full history. The agent has perfect recall and knows t.

**Hit and miss.** Observations split into hit observations (which may carry extra information) and non-hit observations.

**Constant-miss channel.** Every non-hit observation is the same symbol.

**Re-plan-at-hit CUH (class A2).** At the start, and immediately after each hit, the agent chooses a whole sequence of actions as a function of the full history. It follows that sequence until the next hit.

**Restricted CUH.** Any strict subclass of A2, for example one where the post-hit plan must be the continuation of the original commitment.

**Gap.** G_k(n) = V*_k(n) - V_CUH,k(n) >= 0 for k hits and category size n.

**Toy model.** A category of n items; a uniformly random k-subset are hits; the agent probes one item per round; the observation is the hit indicator only; cost is the number of probes until all k hits are found.

**Arithmetic functions.** tri(n) = 1 + 2 + ... + n. pairSum(m) is the sum over j = 1..m of (j-1)j.

**Assumption caveat.** We have not read the anchor text. Whether the repo's model fits this framework, and which CUH class it uses, is unverified.

## Main mathematical arguments

**Verified lemma (Lean kernel).** For all natural a, b: a <= a + b. Receipt: `verified_lean_kernel`, no axioms. Interpretation only: if V* = V_CUH + G in natural-number units, then V_CUH <= V*.

**Proposition P (hand proof).** Under a constant-miss channel, every deterministic policy is an A2 policy, so V* = V_A2.

*Proof.* Let pi be a deterministic policy and let h be the empty history or a history ending in a hit. Until the next hit, every observation is the constant miss symbol. The history after j further rounds without a hit is therefore h followed by j misses, and it is determined by h and j alone. Define plan_h(j) = pi(h, miss^j). This is a sequence chosen as a function of h, and following it until the next hit reproduces pi. A finite expected-utility problem with perfect recall has a deterministic optimal policy, so the optimum lies in A2. QED.

The proof makes one point explicit: a miss is informative about theta, but its content is predictable in advance along the no-hit path, so committing loses nothing.

**Corollary D (dichotomy).** If G_3(14) > 0 in a model of the assumed framework, then at least one of the following holds:

- (i) some reachable non-hit observation takes at least two values (miss-side leakage, H1);
- (ii) the CUH class is a strict subclass of A2 (restricted re-planning, H2).

The contrapositive of Proposition P gives this. H3 (budget effect) and H4 (numerical artifact) are separate possibilities about the reported computation.

**Identity A.** 2 tri(n) = n(n+1). Induction: 2 tri(n+1) = n(n+1) + 2(n+1) = (n+2)(n+1).

**2-hit base lemma.** 3 pairSum(m) = (m-1)m(m+1).

**Identity B (the induction step).** (m-1)m(m+1)/3 - (m-2)(m-1)m/3 = (m-1)m. Expansion: (m^3 - m)/3 - (m^3 - 3m^2 + 2m)/3 = (3m^2 - 3m)/3 = m^2 - m.

**Meaning of the base lemma.** If the two hits sit at positions i < j of a committed order, the cost is j, and there are j-1 placements with later position j. So the total over all C(m,2) placements is pairSum(m), and the mean is [(m-1)m(m+1)/3] / [m(m-1)/2] = 2(m+1)/3.

**Identity C (3 hits).** The sum over j = 3..n of j C(j-1,2) equals 3 C(n+1,4). This holds because j C(j-1,2) = 3 C(j,3), followed by the hockey-stick identity. The mean cost is 3 C(n+1,4) / C(n,3) = 3(n+1)/4.

**Toy-model invariance.** By exchangeability of the uniform k-subset, any non-repeating adaptive policy sees outcomes distributed as sampling without replacement. Its expected cost is k(n+1)/(k+1) regardless of the order chosen. Hence the toy-model gap is 0 for all k and n.

## Experimental methods and controls

**Executed.** One independent Lean 4 kernel check, run locally, CPU-only and isolated.

- Source: `theorem cotp_bound_nonneg (a b : Nat) : a <= a + b := Nat.le_add_right a b`, followed by `#print axioms`.
- Control: a forbidden-axiom list (sorryAx, Lean.ofReduceBool, Lean.trustCompiler).
- The prediction and decision threshold were frozen before the observation.

**Not executed.** There is no symbolic-algebra run, no exact DP recomputation of G_3(n), and no audit of anchor consistency (`evalmath_audit_receipt` is null).

**Hand spot checks (not receipts).**

- m = 14: pairSum = 13*14*15/3 = 910, C(14,2) = 91, mean = 10 = 2*15/3.
- n = 14, k = 3: 3*C(15,4)/C(14,3) = 4095/364 = 45/4.

**Planned controls for Round 2 and after.**

- Kernel check of the non-trivial lemmas.
- Miss-side ablation: replace all non-hit observations by one symbol in the repo's DP.
- Exhaustive CUH enumeration in exact rationals.
- A budget grid.

## Findings

| Item | Status |
|---|---|
| `cotp_bound_nonneg` | Verified by Lean kernel; returncode 0; no axioms; 0.657 s; Lean 4 v4.35.0; observation sha256 b156cd0d...53ef9 |
| Frozen Round 1 prediction (pass, no forbidden axioms) | Confirmed on substance |
| `prediction_exact_match` | False; observed value is the token `verified`, the frozen prediction was a sentence; we attribute the flag to this wording mismatch (inferred, not confirmed) |
| Proposition P, Corollary D | Hand-proved; not machine-checked |
| Identities A, B, C; 2-hit base lemma; toy-model invariance | Hand-proved; no computer-algebra or Lean receipt |
| Cause of the 3-hit failure at size 14 | Undetermined; H1 favoured, conjectural |

## Counterexamples and limitations

- **The toy model is a counterexample to the simplest reading.** With hit-indicator-only feedback and a uniform prior, CUH cannot fail at any size. The repo's reported failure therefore requires a richer channel, a narrower policy class, or a different objective or budget. We do not know which.
- **The verified lemma is not evidence about Theorem 11 or about the 3-hit failure.** Its name is suggestive, but its content is a <= a + b.
- **Proposition P has assumptions.** It needs the agent to know the round index and it needs non-hit rounds to be truly indistinguishable. If the repo's model violates the framework (for example through simultaneous batch queries or unknown timing), the dichotomy needs restating.
- **The anchors were not read.** The reported failure (Theorem 11, size 14) is taken from the root packet.
- **The Round 2 Lean source may fail to elaborate.** The statements are hand-checked but the proof scripts are uncompiled.
- **H4 is not excluded.** The reported gap could be an artifact of floating-point comparison or incomplete search until an exact rational computation is run.

## Open questions

1. What is the non-hit observation alphabet at the lattice element containing the size-14 counterexample?
2. Is the repo's CUH the class A2 or a restriction of it?
3. What is the exact rational value of G_3(14), and of G_3(13)?
4. Does G_3(n) vanish for n = 3..20 after miss-side ablation?
5. Is the first-failure size independent of the query budget?
6. Is there a counting argument explaining why miss-side information is useless for k <= 2 but useful for k = 3, and why the threshold is 14?
7. Where does 4-hit failure begin?
8. Can Proposition P be formalized over finite history trees in core Lean 4?

## Reproducibility instructions

**1. Verified fixture.** With Lean 4 v4.35.0 and no imports, create a file containing:

```lean
theorem cotp_bound_nonneg (a b : Nat) : a <= a + b := Nat.le_add_right a b
#print axioms cotp_bound_nonneg
```

Run `lean` on it. Expected output: `'cotp_bound_nonneg' does not depend on any axioms`, exit code 0.

**2. Round 2 candidate (unverified).** Compile the following core-only file and inspect both axiom printouts. Report any error verbatim, with the failing calc step.

```lean
namespace COTP

def tri : Nat -> Nat
  | 0 => 0
  | n + 1 => tri n + (n + 1)

def pairSum : Nat -> Nat
  | 0 => 0
  | n + 1 => pairSum n + n * (n + 1)

theorem two_mul_tri (n : Nat) : 2 * tri n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    calc 2 * tri (n + 1)
        = 2 * tri n + 2 * (n + 1) := Nat.mul_add 2 (tri n) (n + 1)
      _ = n * (n + 1) + 2 * (n + 1) := by rw [ih]
      _ = (n + 2) * (n + 1) := (Nat.add_mul n 2 (n + 1)).symm
      _ = (n + 1) * (n + 1 + 1) := Nat.mul_comm (n + 2) (n + 1)

theorem two_hit_base (n : Nat) : 3 * pairSum (n + 1) = n * (n + 1) * (n + 2) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    calc 3 * pairSum (n + 1 + 1)
        = 3 * pairSum (n + 1) + 3 * ((n + 1) * (n + 2)) :=
          Nat.mul_add 3 (pairSum (n + 1)) ((n + 1) * (n + 2))
      _ = n * (n + 1) * (n + 2) + 3 * ((n + 1) * (n + 2)) := by rw [ih]
      _ = n * ((n + 1) * (n + 2)) + 3 * ((n + 1) * (n + 2)) := by
          rw [Nat.mul_assoc n (n + 1) (n + 2)]
      _ = (n + 3) * ((n + 1) * (n + 2)) := (Nat.add_mul n 3 ((n + 1) * (n + 2))).symm
      _ = (n + 1) * (n + 1 + 1) * (n + 1 + 2) := Nat.mul_comm (n + 3) ((n + 1) * (n + 2))

end COTP

#print axioms COTP.two_mul_tri
#print axioms COTP.two_hit_base
```

**3. Symbolic identities.** In any computer-algebra system:

- expand (m-1)m(m+1)/3 - (m-2)(m-1)m/3 - (m-1)m and confirm it is 0;
- simplify 3*binomial(n+1,4)/binomial(n,3) - 3(n+1)/4 and confirm it is 0;
- evaluate 3*binomial(15,4)/binomial(14,3) and confirm it is 45/4.

**4. Ablation.** Use the repo's exact DP at the pinned commit, in rational arithmetic.

- Compute V*_3(n) and V_CUH,3(n) for n = 3..20.
- Repeat with every non-hit observation mapped to one symbol.
- Repeat across query budgets.
- Record the gaps as exact fractions.

Hashes for provenance: packet sha256 135d4cb3...41bd1; observation sha256 b156cd0d...53ef9.
