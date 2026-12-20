# Guards matter: an exact symbolic-to-Lean bridge for the shared-error judge pass-rate identity and its ceiling equivalence

Campaign DG-COTP-02, root DG2-015. Status: one identity independently verified by exact symbolic algebra; all Lean content is an uncompiled candidate.

## Abstract

A judge with total error rate eps grades a population whose true accuracy is a. Its false-pass rate on incorrect items is eps1, and its false-fail rate on correct items is eps0 = (eps - (1-a)*eps1)/a. The observed pass rate is S = a*(1 - eps0) + (1-a)*eps1.

An independent local-CPU sympy check confirmed our frozen prediction that S - (a - eps + 2*(1-a)*eps1) simplifies exactly to 0 (status verified_symbolic_algebra). We show by hand that this generic zero does not license an unguarded Lean theorem:

- Under Lean's total division the identity fails at a = 0 unless eps = eps1.
- The ceiling equivalence S <= a + eps iff eps1 <= eps/(1-a) needs a < 1. At a = 1 the coefficient of eps1 vanishes and the divided bound degenerates. For a > 1 the inequality reverses.

We give explicit rational witnesses, a conjectural reading of the guard eps <= (1+a)/2, closed forms for the maximal pass rate, and a nine-theorem Lean 4 candidate file. No Lean kernel receipt exists, and nothing here is claimed to be Lean-verified.

## Scientific question and motivation

The root question asks for the full algebraic decomposition of shared-error judge inflation, including the boundary exclusions a < 1 and eps <= (1+a)/2, checked by exact symbolic algebra and by the Lean 4 kernel. It also asks for a diagnosis of why dropping a < 1 invalidates the ceiling equivalence.

The practical concern is evaluation integrity. If a judge shares errors with the system it grades, the measured pass rate S can exceed true accuracy a. One wants an exact ceiling on that inflation and a correct statement of when the ceiling is attained.

The formal concern is the gap between a computer-algebra system and a proof assistant. A CAS reports an identity in a rational function field. A proof assistant with total division needs explicit guards at the poles.

## Relationship to existing literature

The pass-rate decomposition is the standard two-rate confusion-matrix identity: total error is a*eps0 + (1-a)*eps1 and pass mass is a*(1-eps0) + (1-a)*eps1. The convention x/0 = 0 in Lean 4 / Mathlib and the consequent need for nonvanishing hypotheses are well known.

The campaign pins two anchors: an EvalMath paper on the RL training signal as a feedback channel, and a MathCan Lean file of finite exact lemmas for stale-observer admission (SCCG-10). We cite them only as context for the modules feedback_channel_leakage and correlated_proof_fidelity. We did not inspect their contents and attribute no specific statement to them.

The contribution here is the explicit bridge: which guards are needed, why, and witnesses showing they cannot be dropped.

## Definitions and assumptions

- a: fraction of items that are truly correct. Intended domain 0 < a < 1.
- eps1: judge false-pass rate on incorrect items, in [0,1]. The chance-capped variant restricts it to [0,1/2].
- eps0: judge false-fail rate on correct items, in [0,1].
- eps: total judge error, eps = a*eps0 + (1-a)*eps1. Hence eps0 = (eps - (1-a)*eps1)/a when a != 0.
- S: pass rate, S = a*(1 - eps0) + (1-a)*eps1.
- Inflation: S - a.
- Ceiling: a + eps.
- Division conventions: in ordinary real analysis x/0 is undefined; in Lean/Mathlib x/0 = 0. Statements below say which convention is used.

This interpretation of the symbols is inferred from the fixture's algebraic form and the question text. It is an assumption.

## Main mathematical arguments

**M1. Fixture identity** (independently verified symbolically). For a != 0,

a*(1 - (eps - (1-a)*eps1)/a) = a - eps + (1-a)*eps1,

so S = a - eps + 2*(1-a)*eps1. Neither a < 1 nor eps <= (1+a)/2 is used. At a = 1 both sides equal 1 - eps.

**M2. Total-division boundary at a = 0** (hand-derived). With x/0 = 0 the left side is eps1 and the right side is 2*eps1 - eps. They agree iff eps = eps1. Model consistency at a = 0 forces eps = eps1, so the sharp hypothesis is (a != 0 or eps = eps1). Witness for failure: (a, eps, eps1) = (0, 1, 0) gives 0 versus -1.

**M3. Ceiling gap** (hand-derived, division-free). (a + eps) - S = 2*(eps - (1-a)*eps1) = 2*a*eps0. Hence S <= a + eps iff (1-a)*eps1 <= eps, for every a.

**M4. Divided ceiling equivalence and why a < 1 is needed** (hand-derived). Dividing (1-a)*eps1 <= eps by 1 - a preserves the inequality iff 1 - a > 0. So for a < 1, S <= a + eps iff eps1 <= eps/(1-a).

- At a = 1, three things go wrong together:
  - the coefficient 2*(1-a) of eps1 in S vanishes, so S carries no information about eps1;
  - eps1 is a conditional rate on an empty population;
  - under x/0 = 0 the right side becomes eps1 <= 0 while the left side is eps >= 0.

  Witness (1, 0, 1): left true, right false. Within eps >= 0 the failure is in this direction only. The converse direction fails only for out-of-domain eps < 0.
- For a > 1 the inequality reverses. Witness (2, 1, 0): S = 1 <= 3 is true but eps1 = 0 <= -1 is false. So a != 1 is not enough for the inequality form.
- The equality form S = a + eps iff eps1 = eps/(1-a) needs only a != 1.

**M5. The guard eps <= (1+a)/2** (algebra hand-derived; provenance conjectural). For a != 1,

(1+a)/2 - eps = (1-a)*(1/2 - (eps-a)/(1-a)).

Since eps0 <= 1 iff eps1 >= (eps-a)/(1-a), and eps0 >= 0 iff eps1 <= eps/(1-a), the feasible interval for eps1 under the chance cap is

[max(0, (eps-a)/(1-a)), min(1/2, eps/(1-a))].

It is nonempty iff 0 <= eps <= (1+a)/2.

**M6. Maximal pass rate** (hand-derived). S is increasing in eps1 when a < 1, so the maximum is at the upper feasible endpoint.

- Uncapped (eps1 <= 1, 0 <= eps <= 1): S_max = min(a + eps, 2 - a - eps) = 1 - |1 - a - eps|. The ceiling is attained iff eps <= 1 - a.
- Chance-capped (eps1 <= 1/2, 0 <= eps <= (1+a)/2): S_max = min(a + eps, 1 - eps).

## Experimental methods and controls

Round 1 froze the primary prediction (residual 0, confidence 0.97) and several secondary predictions before observation. The independent verifier was sympy_algebraic_check, run in a local CPU-only isolated environment with exact symbolic arithmetic and no numerical tolerance. It checked simplify(lhs - rhs) for lhs = a*(1 - (eps - (1 - a)*eps1)/a) + (1 - a)*eps1 and rhs = a - eps + 2*(1 - a)*eps1.

Controls proposed in Round 1:

- a negative control that drops the factor 2 (expected residual (1-a)*eps1);
- an a = 1 substitution;
- the ceiling-gap identity;
- the threshold identity.

The receipt reports only the primary residual, so these controls have no independent receipt and are scheduled for Round 2.

The a = 0 total-division control cannot be run by naive sympy substitution, because sympy yields nan at the pole. It is encoded as a Lean counterexample theorem instead.

## Findings

| # | Finding | Status |
|---|---------|--------|
| F1 | Fixture identity lhs - rhs = 0 as a generic symbolic identity | Verified: sympy receipt, verified_symbolic_algebra, elapsed 0.062 s, exact match with frozen prediction |
| F2 | Sharp total-division hypothesis (a != 0 or eps = eps1); witness (0,1,0) | Hand-derived, unverified |
| F3 | Ceiling gap 2*(eps - (1-a)*eps1) | Hand-derived, unverified |
| F4 | Divided ceiling equivalence requires a < 1; witnesses (1,0,1) and (2,1,0) | Hand-derived, unverified |
| F5 | Feasibility iff 0 <= eps <= (1+a)/2 under the chance cap; S_max formulas | Hand-derived, unverified; provenance of the guard conjectural |
| F6 | Nine-theorem Lean 4 candidate file | Uncompiled; not kernel-checked |

The confirmation of F1 was strongly expected and carries little evidential weight for F2-F6.

## Counterexamples and limitations

Counterexamples (hand-evaluated, exact rationals):

- (a, eps, eps1) = (0, 1, 0) refutes the unguarded identity under x/0 = 0: lhs 0, rhs -1.
- (1, 0, 1) refutes the divided ceiling equivalence when a = 1 is allowed: left true, right false.
- (2, 1, 0) refutes the claim that a != 1 suffices for the inequality form.
- Dropping the factor 2 leaves residual (1-a)*eps1, nonzero for a != 1 and eps1 != 0.

Correction to Round 1: the claim that the a = 1 failure is two-directional holds only if eps < 0 is allowed. Within eps >= 0 it is one-directional.

Limitations:

- Only F1 has an independent receipt.
- No Lean code has been compiled, and tactic scripts and lemma names may need repair.
- The symbol interpretation and the origin of eps <= (1+a)/2 are inferred, not read from the pinned source.
- The model is the two-rate confusion-matrix model. Richer shared-error correlation structures are not covered.

## Open questions

1. Do the Lean candidates pass the kernel, and with which repairs?
2. Does the pinned source derive eps <= (1+a)/2 from the chance-capped feasibility condition, or otherwise?
3. Is a division-free formalization (eps0, eps1 primitive; eps defined) the better canonical form, making a = 0 and a = 1 harmless?
4. Can the feasibility region and S_max be packaged as a single verified statement about the image of a polytope under S?
5. How do the ceilings change under correlated judge and generator errors beyond two rates?
6. Should the canonical ceiling statement be the multiplied form (1-a)*eps1 <= eps, valid for all a?

## Reproducibility instructions

**Symbolic check (independently reproduced).** In Python with sympy, declare symbols a, eps, eps1 and compute simplify(a*(1 - (eps - (1 - a)*eps1)/a) + (1 - a)*eps1 - (a - eps + 2*(1 - a)*eps1)). Expected output: 0. Use exact arithmetic only, with no floats.

**Auxiliary checks (pending receipts).** Simplify each expression:

- (a + eps) - (a - eps + 2*(1 - a)*eps1) - 2*(eps - (1 - a)*eps1), expected 0;
- (1 + a)/2 - eps - (1 - a)*(Rational(1,2) - (eps - a)/(1 - a)), expected 0;
- lhs - (a - eps + (1 - a)*eps1), expected (1 - a)*eps1.

**Witnesses.** Evaluate by hand or in Lean, not by sympy substitution at poles: (0,1,0), (1,0,1), (2,1,0) as described above, using x/0 = 0.

**Lean.** Place the candidate file (the candidate_lean_statement field accompanying this preprint) in a project with a pinned Mathlib and run lake build. Then run #print axioms on each theorem. Record the Mathlib commit and toolchain. Until a receipt with status verified_lean_kernel exists, treat every Lean statement here as a conjecture.

**Provenance.** Root packet sha256 0d4eaf7560e035713fe7f47574f303fff7f2d348f6c6d4c44db5ba74d81fa310. Observation sha256 7e08f653e25a06aa823236789700c907bebd76123e6f4400289ca9cbb9e7e0d0.
