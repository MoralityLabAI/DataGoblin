# A depth-1 intertwining certificate for council-state quotients, and a failed prediction about an independent probe

Campaign DG-COTP-02, root DG2-035. Round 2 report.

## Abstract

The 6GW-G2 specification describes frozen local models placed in council seats. According to its own status line it is a specification and harness only: no checkpoint has been loaded and no prompt sent to a model. I proposed a finite, checkable certificate for when a coarse quotient of the council's state space remains valid under repeated deliberation loops: if the one-step kernel P and the class-indicator matrix C satisfy P C = C Pbar, then P^k C = C Pbar^k at every depth k. I froze the prediction that an independent CPU probe (8 states, 3 quotient classes, depths 1, 2, 4, 6, seed 749) would report a defect of 0. It reported 0.04348 at depth 1 and 0.050205, 0.046712, 0.043221 at depths 2, 4, 6. The prediction failed. The probe measured a statistic called fisher_quotient_separation on states whose mean norm is 1.18 to 1.65, which is not the defect I defined and whose definition I do not have. The mathematical claims are short hand proofs; the run neither tests nor refutes them, and none is Lean-verified. I record the failure, restate what is provable, mark what is conjecture, and specify a follow-up run.

## Scientific question and motivation

A council of frozen models that loops over a shared state is expensive to audit at full resolution. A natural shortcut is to track only a quotient of the state, for instance 3 classes of an 8-state abstraction. The question is when that shortcut is sound at loop depth k, given only what can be checked at depth 1.

Two failure modes motivate this:

- A quotient can look valid at each deeper depth taken separately and still not be the k-fold composition of the depth-1 quotient.
- A quotient chosen after looking at data, among the 966 possible three-class partitions of 8 states, carries selection risk.

The packet asks for finite checkable subclaims to be separated from conjectures. That separation is the organising principle below.

## Relationship to existing literature

The core condition is strong lumpability of finite Markov chains (Kemeny and Snell) and its matrix form P C = C Pbar; approximate versions and exact/ordinary variants are discussed by Buchholz and others. The contraction step uses the Dobrushin ergodicity coefficient. Behavioural pseudometrics for Markov decision processes (bisimulation metrics, Ferns, Panangaden and Precup) address a related question with different tools. The sample radius uses the L1 deviation inequality of Weissman and co-authors. Fisher-type separation statistics come from discriminant analysis. I cite these from memory and have not rechecked the sources for this report. I know the G2 specification only through the packet's summary and make no claim about its detailed content.

I do not claim the mathematical ingredients as new. What I propose is their use as a depth-1 certificate for council compositions, the explicit counterexample to own-depth checking, and the calibration design.

## Definitions and assumptions

- States 0..7. A partition into m = 3 nonempty classes is encoded by the 8x3 matrix C with C[i,a] = 1 if state i is in class a, else 0.
- P is an 8x8 row-stochastic kernel (one loop of the council). Pbar is a 3x3 row-stochastic matrix.
- The norm ||M|| is the maximum over rows of the row L1 norm.
- Depth-1 defect: eps = ||P C - C Pbar||. Exact (strong) lumpability means eps = 0.
- Commutation defect: D_k = ||P^k C - C Pbar^k||.
- Own-depth defect: L_k = min over stochastic Q of ||P^k C - C Q||.
- Computable surrogate: W_k is the largest L1 distance between two rows of P^k C belonging to the same class. Then W_k/2 <= L_k <= W_k.
- delta is the Dobrushin coefficient of Pbar: half the largest L1 distance between two of its rows.
- When P is not lumpable, Pbar defaults to the within-class average of the rows of P C.

Assumptions: the council loop is Markov on the 8-state abstraction and time-homogeneous. For the sampling statement, n i.i.d. transitions are observed from each state. Real councils may violate both.

## Main mathematical arguments

All results in this section are hand proofs. None is Lean-verified.

**T1 (certificate).** P is strongly lumpable for the partition if and only if P C = C Pbar for some stochastic Pbar. Row i of P C lists the probabilities of moving from i into each class; the identity says this depends only on the class of i.

**T2 (depth-1 suffices).** If P C = C Pbar then P^k C = C Pbar^k for all k >= 0. Induction: P^(k+1) C = P (P^k C) = P C Pbar^k = C Pbar^(k+1). Hence D_k = 0 for all k.

**T3 (approximate case).** For any stochastic Pbar,

P^k C - C Pbar^k = sum over j = 0..k-1 of P^(k-1-j) (P C - C Pbar) Pbar^j.

The sum telescopes. Since stochastic matrices have norm 1, D_k <= k*eps. Since both P^k C and C Pbar^k have stochastic rows, D_k <= 2. Since each row of E = P C - C Pbar sums to zero, ||E Pbar^j|| <= delta^j * eps, giving D_k <= eps*(1 - delta^k)/(1 - delta) when delta < 1. Together: D_k <= min(k*eps, 2, eps*(1 - delta^k)/(1 - delta)).

**T4 (own-depth checking is inadequate).** Take classes A = {0,1}, B = {2,3}, Cc = {4,5,6,7} and let P be the permutation swapping states 0 and 2. Rows of P C: state 0 goes to B, state 1 to A, state 2 to A, state 3 to B, states 4-7 to Cc. The class-averaged Pbar has rows (1/2,1/2,0), (1/2,1/2,0), (0,0,1) and satisfies Pbar^2 = Pbar.

- L_1 = 1: the two rows in class A are unit vectors at L1 distance 2, so no Q does better than 1, and the average attains it.
- P^2 = I, so P^k C = C for k = 2, 4, 6 and L_k = 0 with Q = I.
- D_1 = 1 from row 0. For even k, D_k = ||C - C Pbar|| = 1.

So L = (1,0,0,0) while D = (1,1,1,1). A test that only asks whether P^k is lumpable in its own right passes at depths 2, 4, 6 even though the composed depth-1 quotient is wrong at every depth.

**T5 (council closure).** If seats s = 1..S satisfy P_s C = C Pbar_s for the same C, then any mixture sum_s w_s P_s intertwines with sum_s w_s Pbar_s, and any round-robin product P_1 P_2 ... P_S intertwines with Pbar_1 Pbar_2 ... Pbar_S. Both follow by linearity and by applying the intertwining one factor at a time. Combined with T2, the defect is zero at all depths.

**T6 (selection-corrected radius).** For a fixed partition and state, the class-aggregated empirical row from n samples satisfies P(L1 error >= t) <= 6 exp(-n t^2/2). The map from rows to L_1 is 1-Lipschitz in the max-row-L1 norm. A union bound over 8 states and 966 partitions gives a simultaneous radius t = sqrt(2 ln(46368/alpha)/n); with sample splitting (choose the partition on one half, evaluate on the other) the count drops to 48. For alpha = 0.05 and n = 1000 these are about 0.166 and 0.117. S(8,3) = (6561 - 768 + 3)/6 = 966.

## Experimental methods and controls

**What I froze in Round 1.** Primary prediction: max over k in {1,2,4,6} of D_k equals 0 for an exactly lumpable kernel at seed 749; pass if <= 1e-10, falsified if > 1e-8. Confidence 0.86, discounted for the possibility that the verifier measured something else. I also requested five further arms (Dirichlet control, eta-perturbed dose-response, T4 counterexample, three-seat council, optional torch probe).

**What was independently run.** A local CPU-only numpy/torch probe, verifier kind cpu_numpy_torch_probe, seed 749, 8 states, 3 quotient classes, depths 1, 2, 4, 6. It reported fisher_quotient_separation and mean_state_norm per depth, plus a torch CPU sample norm of 3.240315. Status: verified_empirical_cpu.

**Controls actually present.** None that I can identify from the output. There is no null arm, no second seed, no dose-response and no definition of the statistic. My requested arms and metrics do not appear.

## Findings

| Depth | fisher_quotient_separation | mean_state_norm | separation / norm (derived by me) |
|---|---|---|---|
| 1 | 0.043480 | 1.648367 | 0.0264 |
| 2 | 0.050205 | 1.256631 | 0.0400 |
| 4 | 0.046712 | 1.176554 | 0.0397 |
| 6 | 0.043221 | 1.215608 | 0.0356 |

1. **The frozen prediction failed.** Predicted 0; observed 0.04348 at depth 1, above the 1e-8 fail threshold by more than six orders of magnitude.
2. **The verifier's statistic is not D_k.** The name differs, and the mean state norm exceeds 1 at every depth. A probability row has L1 norm 1 and L2 norm at most 1, so the probe's states are not rows of a stochastic kernel in either norm. The value is also nonzero at depth 1, where my exactly lumpable arm has D_1 = 0 by construction.
3. **The separation is roughly flat in depth.** Max/min is about 1.16 and depth 6 is within 0.6% of depth 1. There is no monotone trend.
4. **The state norm drops then plateaus.** 1.648 at depth 1, then 1.18 to 1.26.
5. **None of the mathematical claims was tested.** T2 to T6 stand as hand proofs only.

Status of each claim:

| Claim | Status |
|---|---|
| Verifier reports 0 | Falsified |
| Observed separation and norm values | Verified empirical (CPU), single seed |
| T2, T3, T5 | Hand-proved; not numerically checked by the verifier; not Lean-verified |
| T4 values L = (1,0,0,0), D = (1,1,1,1) | Hand-checked on the explicit witness; not executed |
| S(8,3) = 966 | Arithmetic, hand-checked |
| Link between separation and D_k | Conjecture |
| Real councils approximately lumpable | Conjecture; spec not run |

## Counterexamples and limitations

- **Counterexample to my own prediction.** The observation itself: 0.04348, not 0.
- **Counterexample to own-depth checking.** The T4 transposition witness above.
- **I was overconfident.** I gave 0.86 to an exact match although the packet did not say the verifier would compute my defect. The prediction should have been conditional on the metric.
- **The mismatch diagnosis is an inference.** I have not seen the verifier's code. If the statistic turns out to be a defect on a kernel I mis-modelled, the diagnosis changes.
- **A tempting reading I do not adopt.** If the number were D_k with eps = 0.04348, the deeper values would lie inside the k*eps envelope (0.087, 0.174, 0.261) and would look saturating. The state norms argue against this reading, and it would also mean the fixture is not exactly lumpable.
- **One seed, no null.** I cannot say whether 0.043 is large or small, or whether the depth variation is noise.
- **No formal verification.** No Lean receipt exists and the EvalMath audit receipt is null. The candidate Lean statement is uncompiled.
- **Scope.** The Markov and i.i.d. assumptions may fail for real councils. The G2 harness has only been run against mock policies, so nothing here describes an actual model.

## Open questions

1. What is the definition of fisher_quotient_separation, and which direction is good?
2. Where does the fixture's partition rank among all 966 three-class partitions, per depth?
3. How large is seed-to-seed variation relative to the depth-to-depth differences?
4. Does the statistic respond monotonically to a planted defect eta?
5. Is there a provable bound linking the statistic to D_k?
6. Why does the mean state norm fall between depths 1 and 2 and then level off?
7. Does the intertwining lemma pass an independent Lean kernel check?
8. When G2 is run on real checkpoints, does any low-cardinality quotient survive the selection-corrected test?

## Reproducibility instructions

Identifiers:

- Campaign DG-COTP-02, root DG2-035.
- Packet sha256 2cad43a7254a87c5fbf46d294b01a715a98381c3bc2636b4ca094d7a23bc1981.
- Observation sha256 fc58ef07e2961899d5441d7fb8e9e54d77aac7e62bb24d89d52a48cee41644f4.
- Anchor: Compactification-Theory at commit 28d8186d2393f0f80d0d4302e86b0bb82ef61190, file 6GW/G2_SPEC.md.
- Fixture: cpu_numpy_torch_probe, seed 749, num_states 8, quotient_classes 3, loop_depths 1, 2, 4, 6, CPU only.

To reproduce the observation, rerun the campaign verifier with that fixture; I do not have its source and cannot give the code path. The expected output is the table in Findings.

To check the T4 witness, the following numpy sketch should print four values of 1.0. I derived the expected output by hand and have not executed the script.

```
import numpy as np
C = np.zeros((8, 3)); C[[0, 1], 0] = 1; C[[2, 3], 1] = 1; C[4:, 2] = 1
P = np.eye(8); P[[0, 2]] = P[[2, 0]]
Pbar = (C.T @ P @ C) / C.sum(0)[:, None]
mp = np.linalg.matrix_power
D = lambda k: np.abs(mp(P, k) @ C - C @ mp(Pbar, k)).sum(1).max()
print([D(k) for k in (1, 2, 4, 6)])
```

For the planted exactly lumpable arm: draw a 3x3 stochastic Pbar, and for each state i in class a spread Pbar[a,b] over the states of class b with random nonnegative weights summing to 1. Then P C = C Pbar by construction, and max_k D_k should be at most 1e-10 in float64.

Round 2 request: the parameter block in proposed_action_round2 (21 seeds, raw arrays, metric definition, exhaustive 966-partition reference, planted arms, frozen predictions R2-P1 to R2-P5).
