# Permutation-calibrated quotient audits for looped maps: a missed forecast, an exact null, and what a kernel check leaves open

Campaign DG-COTP-02, root DG2-025, Round 2 working preprint. No statement in this document is Lean-verified.

## Abstract

Round 1 proposed an exact finite quotient audit for looped maps on 8 states with 3 classes and froze the prediction 10571/2097152 for the fraction of self-maps that pass. The independent CPU verifier measured something else: a Fisher quotient separation of 0.103717 at depth 1 (0.074573, 0.090803, 0.092744 at depths 2, 4, 6; seed 962). The forecast missed because it targeted a different observable. The counting theorem itself was not tested. This revision keeps the hand-proved finite claims as unverified and adds a calibration layer matched to what the verifier reports: an exact label-permutation null over all partitions of the same shape, an identity fixing the null mean of the between-to-total scatter ratio at 2/7, and a floor on the exact p-value. If the verifier's statistic is a trace ratio, the depth-1 p-value is at least 0.203 and the observed value is not evidence of class structure. Whether it is a trace ratio is unknown. Learned-loop closure, the Lean mutation-twin claim and the CI-erasure reading remain conjectures.

## Scientific question and motivation

The anchor, BPD-LG-01 independent Lean kernel audit, reports (per the packet summary; I have not read the file) that a private CI job failed before executing steps and that an independent runner checked the generated positive theorem source with pinned Lean 4.19.0. A kernel check shows that the stated proofs are accepted. It leaves three things open:

1. Whether the checked statements are non-vacuous and say what was intended.
2. What the failed CI job tells us about the theorems.
3. How exact statements about quotient structure relate to graded empirical probes of looped networks at several depths.

The task is to design a verification method that addresses these limits and to separate finite checkable subclaims from conjectures. Round 1 answered with an exact integer audit. The verifier returned a graded statistic. Round 2 adds the missing bridge and records the miss.

## Relationship to existing literature

No literature search was done for this preprint; the following pointers are from memory.

- Maps that respect an equivalence relation are congruences in universal algebra and correspond to lumpability of Markov chains (Kemeny and Snell, Finite Markov Chains, 1960) and to bisimulation in concurrency theory. Closure under iteration is standard.
- The between-to-within scatter ratio is Fisher's discriminant criterion. Exact permutation tests go back to Fisher and Pitman. The permutation behaviour of scatter ratios is the basis of PERMANOVA (Anderson, 2001).
- Mutation testing as a measure of test strength is due to DeMillo, Lipton and Sayward (1978). Applying it to formal statements, by asking that a mutated twin be refutable, is the same idea transferred to theorem statements.
- Weight-tied looped transformers are studied in Dehghani et al. (Universal Transformers), Giannou et al. (Looped Transformers as Programmable Computers, 2023) and Yang et al. (Looped Transformers are Better at Learning Learning Algorithms, 2023).
- Treating a run that never executed as an erasure and not as a failure follows the erasure-channel model in information theory.

What I claim as mine is the specific finite counts, the witness maps, the p-value floor as applied here, and the layered protocol. The components are standard.

## Definitions and assumptions

D1. States are X = {0,...,7}. A quotient map q sends X onto 3 classes. Its shape is the multiset of class sizes. The integer arms use the class vector [0,0,0,1,1,1,2,2], shape (3,3,2). The verifier's partition is not reported.

D2. A self-map f respects q iff q(x) = q(y) implies q(f(x)) = q(f(y)). The exact depth-L audit passes iff the L-th iterate of f respects q. N_L is the number of passing maps among the 8^8.

D3. Given a map Tb on classes, f is a lift of Tb iff q(f(x)) = Tb(q(x)) for all x. A single-point mutant changes f at one state to one of the 7 other targets.

D4. For points x_1..x_n with grand mean m and class means m_c: T is the sum of |x_i - m|^2, B is the sum over classes of n_c |m_c - m|^2, W = T - B, and R = B/T, which lies in [0,1].

D5. The exact permutation null is the set of all set partitions of the index set with the same shape as q. The exact p-value is the fraction of these whose statistic is at least the observed value, the observed partition included.

D6. Outcomes are pass, fail or erasure. A run that does not execute is an erasure and counts for neither side.

Assumptions. A1-A3 from Round 1 (partition (3,3,2), exact pass criterion, uniform maps) are now known not to describe the verifier's primary output. A4 (new, unverified): fisher_quotient_separation is a function of 8 state vectors per depth and a 3-class labelling. Its formula is unknown to me.

## Main mathematical arguments

All proofs are hand proofs. None is independently verified.

**P1 (iterate closure; standard).** If f respects q, then every iterate of f respects q. Proof: induction on L. L = 0 is the identity. If q(x) = q(y) then q(f(x)) = q(f(y)), and the induction hypothesis applied to f(x) and f(y) gives the claim for L + 1. Corollary (depth-1 sufficiency): for any depth set containing 1, the joint pass set equals the depth-1 pass set.

**P2 (count).** For class sizes s_1..s_k, the number of maps respecting q is the product over classes c of the sum over classes c' of s_c' ^ s_c. Proof: f respects q iff each class is sent into a single class. That target class is unique because the image is non-empty. A class of size s can be sent into a class of size t in t^s ways, and classes are handled independently. For (3,3,2): (27+27+8)^2 * (9+9+4) = 62*62*22 = 84568 of 16777216, which is 10571/2097152, about 0.00504065.

**P3 (deep-only audits are strictly weaker).** Let P_L be the set of maps whose L-th iterate respects q. By P1 applied to the L-th iterate, P_L is a subset of P_mL. So P_1 is a subset of P_2, P_2 of P_4, and P_2 of P_6. Strictness: W1 = [0,0,3,0,0,0,0,0] sends states 0 and 1 to class 0 and state 2 to class 1, so it fails depth 1, while its square is constant 0. W2 = [0,0,6,0,0,0,3,0] has square sending 2 to 3 and 0, 1 to 0, so it fails depths 1 and 2, while its cube is constant 0, so it passes depths 4 and 6. This argument does not order P_4 and P_6.

**P4 (mutants).** Let f be a lift of the 3-cycle on classes (0 to 1, 1 to 2, 2 to 0). There are 8*7 = 56 single-point retargets. A retarget keeps the depth-1 identity iff the new target is in the same class as the old one. There are 3*(3-1) + 3*(2-1) + 2*(3-1) = 13 of these, so 43 are killed, each with defect 1/8. Because every class has at least two points, the same 43 also fail the weaker respects-q test.

**P5 (permutation mean; standard).** For any points with T > 0 and any shape with k classes on n points, the mean of R over all labellings of that shape is (k-1)/(n-1). Proof: centre the data, so B is the sum over c of |sum of x_i in c|^2 / n_c. Under a uniform labelling, P(i in c) = n_c/n and P(i and j in c) = n_c(n_c-1)/(n(n-1)) for i different from j. The centred points sum to zero, so the sum over ordered pairs i != j of x_i . x_j equals -T. Hence E|sum in c|^2 = T n_c (n - n_c)/(n(n-1)). Dividing by n_c and summing over c gives T(k-1)/(n-1). For n = 8 and k = 3 the mean is 2/7, about 0.2857, whatever the states are.

**P6 (p-value floor).** Let r be the observed R and p the exact p-value. Since R <= 1, the mean obeys (k-1)/(n-1) <= p + (1-p) r. So p >= ((k-1)/(n-1) - r)/(1 - r) whenever r is below (k-1)/(n-1). The ratio F = B/W is an increasing function of R, so the same p applies with r = F/(1+F).

**P7 (approximate depth bound; standard).** Let F act on states, G on a readout space with metric d, and pi be the readout. If d(pi(F(x)), G(pi(x))) <= eps along the orbit and G is K-Lipschitz, then the depth-L defect is at most eps(1 + K + ... + K^(L-1)). Proof: triangle inequality and induction. This is the graded replacement for P1. Depth-1 defect controls depth-L defect only up to a factor that grows with L unless K < 1.

**Counting fact.** Set partitions of 8 points into 3 blocks, by shape: (6,1,1): 28; (5,2,1): 168; (4,3,1): 280; (4,2,2): 210; (3,3,2): 280. Total 966, the Stirling number S(8,3).

## Experimental methods and controls

**Round 1 run (as reported).** Verifier cpu_numpy_torch_probe, CPU only, isolated, seed 962, depths 1, 2, 4, 6, elapsed 3.578 s, status verified_empirical_cpu. It reports fisher_quotient_separation and mean_state_norm per depth and a torch CPU sample norm of 3.415294. I can see no null distribution, replicate seed, or positive or negative control in the output. The exhaustive enumeration, mutant sweep and witness checks I requested were not run; under D6 they are erasures.

**Round 2 design.**

- Arm M: report the statistic's formula, the class vector, the state dimension and how the loop is built.
- Arm R: replay seed 962.
- Arm P: for each seed and depth, compute the verifier's statistic and R for every same-shape partition; report rank, exact p, and the partition mean of R.
- Arm S: 64 seeds (962 to 1025), depths 1, 2, 3, 4, 5, 6, 8, paired contrasts against depth 1.
- Arm C: positive control with planted class means at two signal levels; negative control with labels drawn independently of states.
- Arm E: all 8^8 maps in integer arithmetic; N_1, N_2, N_4, N_6, joint count; witnesses.
- Arm K: all 56 mutants.

**Decision rules (frozen now).** The identity check fails if any partition mean of R differs from 2/7 by more than 1e-9. Above-chance separation at a depth is declared iff at least 8 of 64 seeds have exact p <= 0.05. A systematic depth effect is declared iff the sign count of the contrast is at most 21 or at least 43 of 64. Any integer count other than those in P2-P4 falsifies the corresponding proof.

## Findings

| Depth | fisher_quotient_separation | ratio to depth 1 | mean_state_norm | p floor if statistic is B/T |
|---|---|---|---|---|
| 1 | 0.103717 | 1.000 | 1.528462 | 0.203 |
| 2 | 0.074573 | 0.719 | 1.182895 | 0.228 |
| 4 | 0.090803 | 0.875 | 0.979089 | 0.214 |
| 6 | 0.092744 | 0.894 | 1.030238 | 0.213 |

The first, second and fourth columns are independently observed. The third is arithmetic on them. The last column is my conditional calculation from P6.

F1. The frozen prediction 10571/2097152 (about 0.00504) did not match the observed 0.103717. The two are different quantities. Forecast: missed. Counting theorem: untested.

F2. Separation is not monotone in depth. It dips 28% at depth 2 and sits near 88-89% of the depth-1 value at depths 4 and 6. With one seed this cannot be told apart from noise.

F3. Mean state norm contracts from 1.53 to 0.98 and then rises slightly. Separation does not follow the norm.

F4. Conditional: if the statistic is B/T, all four values are below the permutation mean 2/7 and the exact p-value is at least 0.20 at every depth. If it is B/W, the depth-1 floor is 0.212. Under either reading there is no evidence of class structure. I put roughly 0.4 on the statistic being one of these.

F5. Status of Round 1 hypotheses: H1, H2, H3 hand-proved and unverified; H4 and H5 untested.

| Claim | Status |
|---|---|
| Observed separations and norms at seed 962 | verified_empirical_cpu |
| N_1 = 84568, depth-1 sufficiency, deep-only weakness, 43/56 mutants | hand-proved, not independently verified |
| Permutation mean 2/7, p-value floor, shape counts | hand-proved, not independently verified |
| Reading of 0.1037 as non-significant | conditional on an unknown formula |
| Learned-loop closure, N_6 > N_4, Lean mutation twins, CI erasure | conjecture |
| Any Lean verification | none |

## Counterexamples and limitations

Counterexamples.
- W1 and W2 show that auditing only at depths 2, 4 or 6 can pass maps that fail at depth 1.
- The 13 surviving mutants show that a quotient audit cannot see within-class changes. This is by design, but it bounds what the audit certifies.
- The observation itself is a counterexample to carrying exact depth redundancy over to graded probes: the statistic differs at every depth.
- My Round 1 forecast is a counterexample to my own calibration: 0.95 stated, miss observed.

Limitations.
- The statistic's formula, the partition and the state dimension are unknown. All interpretation of 0.103717 is conditional.
- One seed, no null, no controls in the observed run.
- Every proof here is checked only by me. The Lean text is uncompiled. evalmath_audit_receipt is null.
- I worked from the packet summary of the anchor, not the anchor file.
- With 280 partitions the smallest exact p-value is 1/280, and power at n = 8 is low unless the effect is large.
- The p-value floor covers trace ratios only.
- The Round 2 action is a request; arms not run are erasures.

## Open questions

1. What is the formula of fisher_quotient_separation, and what partition does the probe use?
2. Where does the observed labelling rank among all same-shape partitions at each depth?
3. Is the depth-2 dip reproducible, and does it appear at depths 3 and 5?
4. What are N_2, N_4, N_6, is N_6 > N_4, and is there a closed form for N_L?
5. Does a trained weight-tied loop keep quotient commutation beyond the trained depth?
6. Do the audited Lean positive theorems survive mutation twins?
7. Did the private CI job reach a Lean step, and do the source hashes match?
8. Can the p-value floor be extended beyond trace ratios?

## Reproducibility instructions

Identifiers. Packet sha256 bdda287535478721ae66397a0b8d356ddb23d51d350fa7cf187a58821f530e90. Observation sha256 e50f9cc9c09b9d926b20e4dc9778a9728f9a22f84a98bbda259ea26a08ad5cca. Anchor BPD commit 267d89bcf6bab38cba4fb5299c44246f1c1e09bf, file sha256 3d310fa78c552c925981ebab37581403e0847040c37606f5340b4e5572d5a6d0. Fixture: 8 states, 3 classes, depths 1, 2, 4, 6, seed 962, CPU only.

I cannot reproduce 0.103717 myself because I do not have the verifier's source. The integer claims and the permutation identity can be checked from this document alone. The snippets below were written for this preprint and have not been executed by me.

Exhaustive enumeration (arm E):

```python
import numpy as np
cls = np.array([0,0,0,1,1,1,2,2], dtype=np.uint8)
def respects(g):
    c = cls[g]
    return ((c[:,0]==c[:,1]) & (c[:,1]==c[:,2]) &
            (c[:,3]==c[:,4]) & (c[:,4]==c[:,5]) & (c[:,6]==c[:,7]))
def compose(a, b):  # (a o b)[x] = a[b[x]]
    return np.take_along_axis(a, b.astype(np.int64), axis=1)
N = {1: 0, 2: 0, 4: 0, 6: 0, 'joint': 0}
chunk = 1 << 20
for start in range(0, 8**8, chunk):
    idx = np.arange(start, start + chunk, dtype=np.int64)
    f = np.stack([(idx >> (3*i)) & 7 for i in range(8)], axis=1).astype(np.uint8)
    f2 = compose(f, f); f4 = compose(f2, f2); f6 = compose(f4, f2)
    p1, p2, p4, p6 = respects(f), respects(f2), respects(f4), respects(f6)
    N[1] += int(p1.sum()); N[2] += int(p2.sum())
    N[4] += int(p4.sum()); N[6] += int(p6.sum())
    N['joint'] += int((p1 & p2 & p4 & p6).sum())
print(N)  # frozen: N[1] == N['joint'] == 84568; N[1] < N[2] < N[4]; N[2] < N[6]
```

Exact permutation null for shape (3,3,2) (arm P):

```python
from itertools import combinations
def partitions_332():
    out = []
    for a in combinations(range(8), 3):
        rest = [i for i in range(8) if i not in a]
        for b in combinations(rest, 3):
            if a < b:
                c = tuple(i for i in rest if i not in b)
                out.append((a, b, c))
    return out  # frozen: len == 280
def R(X, blocks):  # X: (8, d) array of states at one depth
    Xc = X - X.mean(0)
    T = (Xc**2).sum()
    B = sum(len(b) * (Xc[list(b)].mean(0)**2).sum() for b in blocks)
    return B / T
# frozen: mean of R(X, p) over partitions_332() equals 2/7 up to rounding, for any X
# exact p-value: fraction of partitions with statistic >= the observed one
```

Mutants (arm K): take any f with cls[f[x]] == (cls[x] + 1) % 3, for example f = [3,4,5,6,7,6,0,1]; for each state x and each target y != f[x], test whether cls[y] == cls[f[x]]. Frozen: 13 survive, 43 are killed.

Lean: the candidate statements are in the candidate_lean_statement field. They must be compiled under pinned Lean 4.19.0 with a matching Mathlib, and a verified_lean_kernel receipt recorded, before any formal claim is made. No such receipt exists today.
