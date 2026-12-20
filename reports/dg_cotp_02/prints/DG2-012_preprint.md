# Shared-error interpretability judges at the noise ceiling: exact conditions and a four-rater tetrad audit

Campaign DG-COTP-02, root DG2-012. Status: fixture arithmetic independently verified (exact, finite); general theorems are hand proofs, conjectural until independently proved; nothing is Lean-verified.

## Abstract

An automated interpretability judge trained on a looped transformer's activations may inherit the model's own errors. We ask when such a judge scores at the noise ceiling 1-eps while adding no information about truth beyond the model's state. With true accuracy a, marginal judge error eps and false-pass rate e_w, the judged accuracy obeys p-(1-eps) = (1-a)(2e_w-1). For a < 1 the ceiling is hit iff e_w = 1/2, which is feasible iff a >= 1-2eps. An independent exact-rational verifier confirmed the frozen prediction p = 9/10 for the fixture (a = 4/5, eps = 1/10, e_w = 1/2), together with implied on-correct error 0, independent-judge control 37/50 and excess 4/25. We give a construction in which the judge is a pure readout of model state, and a four-rater audit whose within-pair excess covariance equals the judges' expected conditional covariance (1/20 on the fixture, 0 for independent judges). A counterexample shows that vanishing tetrads do not certify truth recovery.

## Scientific question and motivation

Claims that a probe has recovered a 'dark-fiber' mechanism in BPD-style looped transformers are often scored by automated judges. If the judge reads the same activations that produce the model's mistakes, its agreement score can sit at the level expected of an honest noisy judge on a perfect system. We need three things:

- the exact conditions under which this happens;
- a precise meaning for 'no true feature recovered';
- an audit that separates shared error from genuine recovery.

## Relationship to existing literature

The analysis combines standard ingredients:

- latent-class models of rater error with conditional independence given truth (Dawid-Skene type);
- Spearman's tetrad differences for single-factor covariance structure;
- three-rater identifiability of a binary latent class;
- the cycle rank of a graph;
- counting and group-testing bounds for score-only label leakage, as in the adaptive-leaderboard literature.

The three pinned anchors are the BPD FSI-01 retrospective audit and the EvalMath notes on judge shared error and on second-grader gold calibration. They were used by title and metadata only, so no claim is made about their detailed content. What is specific to this note is the exact ceiling-gap identity with its feasibility interval, the conditional-independence formulation of 'no recovery', and the anchored bipartite audit.

## Definitions and assumptions

- T in {0,1}: whether the claim or item is truly correct, with a = P(T=1).
- J in {0,1}: judge pass.
- e_c = P(J=0|T=1), e_w = P(J=1|T=0).
- Marginal error eps = P(J != T) = a*e_c + (1-a)*e_w.
- Judged accuracy p = P(J=1) = a(1-e_c) + (1-a)e_w.
- 'Noise ceiling' is 1-eps, the score of an independent-error judge on a perfect system.
- Independent control: p_ind = a(1-eps) + (1-a)eps.
- Model state Z: any variable computable from activations.
- 'No true feature recovered' means J is a function of Z and exogenous noise, so I(J;T|Z) = 0.
- Raters: r0, r1 are activation-trained judges; c0, c1 are references. s(x,y) is covariance.
- Anchoring assumption (A): given T, c0 and c1 are independent of each other and of (r0,r1), with discriminations d_c = P(c=1|T=1) - P(c=1|T=0) non-zero.

## Main mathematical arguments

**Theorem 1 (ceiling gap).** p-(1-eps) = (1-a)(2e_w-1) and p-p_ind = 2(1-a)(e_w-eps).

Proof: substitute a*e_c = eps-(1-a)e_w into p to get p = a-eps+2(1-a)e_w, then expand. Hence for a < 1, p = 1-eps iff e_w = 1/2.

**Theorem 2 (feasibility and non-identifiability).** Given (a, eps, e_w), a valid e_c in [0,1] exists iff (1-a)e_w <= eps <= a+(1-a)e_w. With e_w = 1/2 and eps <= 1/2 this is a >= 1-2eps. So the observation (p, eps) = (1-eps, eps) is compatible with exactly a in [1-2eps, 1].

**Theorem 3 (extremality; the ceiling is not a bound).** |p-a| <= eps, with p-a = eps iff e_c = 0. The maximum of p over feasible judges is a+eps when eps <= 1-a, which exceeds 1-eps iff a > 1-2eps.

Proof: p-a = (1-a)e_w - a*e_c and eps = (1-a)e_w + a*e_c.

**Theorem 4 (readout construction).** Let Z = 1 whenever T = 1, let Z be Bernoulli(1/2) when T = 0, and let J = Z. Then e_c = 0, e_w = 1/2, eps = (1-a)/2, p = 1-eps and I(J;T|Z) = 0. With a = 4/5 this gives eps = 1/10 and p = 9/10. J is still marginally dependent on T (P(T=1|J=1) = 8/9), but all of that dependence is inherited from the model.

**Theorem 5 (anchored four-rater audit).** Under (A), the law of total covariance gives:

- s(r_i,c_j) = a(1-a) d_ri d_cj;
- s(c0,c1) = a(1-a) d_c0 d_c1;
- s(r0,r1) = a(1-a) d_r0 d_r1 + E[Cov(r0,r1|T)].

Therefore:

- (i) the cross tetrad s(r0,c0)s(r1,c1) - s(r0,c1)s(r1,c0) = 0;
- (ii) E := s(r0,r1) - s(r0,c0)s(r1,c1)/s(c0,c1) = E[Cov(r0,r1|T)].

Independent-error judges give E = 0. Readout judges r0 = r1 = Z give E = E[Var(Z|T)] = (1-a)e_w(1-e_w) + a*e_c(1-e_c).

**Theorem 6 (two-factor tetrads).** If s_ij = l_i l_j + g_i g_j (truth loading l, shared-error loading g), then s_ab s_cd - s_ac s_bd = D(a,d) D(b,c), where D(i,j) = l_i g_j - g_i l_j. The cross tetrad equals D(r0,r1) D(c0,c1). It vanishes under anchoring (g_c = 0), but also whenever either pair has proportional loadings.

**Proposition 7 (cycle rank).** For non-zero weights on a bipartite graph, a factorisation s_ij = x_i y_j exists iff the alternating product around each cycle is 1. This gives E-V+c independent constraints: 1 for K(2,2), which is the cross tetrad.

**Protocol.**

1. Freeze the item set and both judges.
2. Obtain c0 and c1 under a documented blinding procedure (no activations, judge outputs or model explanations).
3. Compute the four cross covariances and the two within covariances.
4. Check the cross tetrad with a bootstrap interval. This is a necessary consistency check only.
5. Report E with an interval. E > 0 indicates shared error.
6. Optionally fit the three-rater latent class (r_i, c0, c1) to estimate a and e_w.
7. Run a contaminated-reference negative control.
8. Confirm on gold-adjudicated failures. This step needs human authorisation.

## Experimental methods and controls

The Round 1 action was an exact-rational recomputation by an isolated local-CPU verifier (evalmath_leakage, module feedback_channel_leakage). The prediction 9/10 was frozen before observation. The alternatives 41/50 (on-correct reading), 37/50 and 22/25 were named as falsifying outcomes.

Controls:

- The independent-judge control is p_ind.
- For the audit, the positive control is readout judges, the null control is independent judges, and the negative control is contaminated references.
- For the proposed gold test (reject independent error if the judge passes >= 4 failures), my own unverified exact computation gives size 25637470165/10^12 (about 0.0256) and power 3797/4096 (about 0.927) with 12 failures. With 10 failures the size is about 0.0128 and the power 848/1024 (about 0.828).

## Findings

Independent observation (verified_exact_finite; prediction_exact_match = true):

| Quantity | Verifier | Formula here |
|---|---|---|
| observed accuracy | 9/10 | a(1-e_c)+(1-a)e_w |
| noise ceiling | 9/10 | 1-eps |
| eps0 (implied e_c) | 0 | (eps-(1-a)e_w)/a |
| independent judge | 37/50 | a(1-eps)+(1-a)eps |
| shared-error excess | 4/25 | 2(1-a)(e_w-eps) |
| feasible | true | boundary a = 1-2eps |
| beta1 of K(2,2) | 1 | E-V+c = 4-4+1 |
| separate equals joint | false | consistent with one cycle constraint (my reading) |
| L2 lower / upper | 10 / 73 | not predicted; see below |

The on-correct reading (41/50) is falsified as the verifier's target.

My exact audit computations on the fixture construction, with references at symmetric error 1/10, are not verifier-checked:

- s(r0,r1) = 9/100, s(r,c) = 8/125, s(c0,c1) = 64/625;
- cross tetrad 0, within tetrad 16/3125, E = 1/20;
- with independent judges all tetrads and E are 0.

The L2 values match ceil(log2 C(50,12)/log2 13) = 10 and 1+12*ceil(log2 50) = 73. This is a post hoc reconstruction only.

## Counterexamples and limitations

- **C1 (failed hypothesis H3).** Vanishing tetrads do not certify truth. If all four raters load only on the shared-error factor, the covariance is rank one and every tetrad is zero.
- **C2 (exact contaminated references).** Let r0 = r1 = Z and let c0, c1 be Z flipped independently with probability 1/10. Then s(r0,r1) = 9/100, s(r,c) = 9/125 and s(c0,c1) = 36/625, and all three tetrads are exactly 0, although no rater is anchored to truth. Blinding cannot be tested by tetrads alone.
- **C3.** A vanishing cross tetrad does not exclude leakage (Theorem 6, proportional loadings).
- **C4.** E can vanish through cancellation of conditional covariances across truth strata.
- **C5.** The 'ceiling' is exceeded when a > 1-2eps and e_w > 1/2. For example a = 9/10, eps = 1/10, e_w = 1 gives p = 1.

Limitations:

- one synthetic boundary fixture and no empirical judge;
- fixture rates imply 10 failures while the count is 12;
- there is no power analysis for tetrads at n = 50;
- cpf_prospective_critique was not run;
- the sealed confirmation is unreleased;
- there is no Lean receipt.

## Open questions

1. Does the verifier confirm infeasibility below a = 1-2eps and exceedance above it?
2. What is the exact definition of the Prop 2c flag, and does it hold iff beta1 = 0?
3. What are the verifier's L2 formulas?
4. What sample size gives E adequate power against 1/20?
5. Can reference contamination be detected without a procedural guarantee?
6. Can E lower-bound the inflation p-a?
7. Do real BPD judges have e_w near 1/2?
8. How does the analysis extend to graded truth and multiple shared-error factors?

## Reproducibility instructions

Identifiers:

- packet_sha256: e0b5a17d2fa1aa6f522ec542734ad4ede293a5c52558fb10969415c1bc4c86b8
- observation_sha256: 5ffb2b27219cb5806cc6131e82cfed3208f0bf37c88dce56fe7274a78a1af642
- receipt_sha256: b904475c88ab96a9057f179d2457ec543ab0c88a38d5049cd92ca97b150bdd02

Exact recomputation (Python standard library):

```
from fractions import Fraction as F
a, eps, ew = F(4,5), F(1,10), F(1,2)
ec = (eps - (1-a)*ew)/a
p = a*(1-ec) + (1-a)*ew
p_ind = a*(1-eps) + (1-a)*eps
print(ec, p, 1-eps, p_ind, p-p_ind)   # 0 9/10 9/10 37/50 4/25
V = a*(1-a); dZ = F(1,2); dc = F(4,5)
s_rr = V*dZ*dZ + (1-a)*ew*(1-ew)
s_rc = V*dZ*dc; s_cc = V*dc*dc
print(s_rr*s_cc - s_rc*s_rc, s_rr - s_rc*s_rc/s_cc)   # 16/3125 1/20
```

The Round 2 sweep (fixtures F1-F4, G1-G2, L2_perturb) and its frozen predictions are listed in the proposed action. The candidate Lean statements are provided separately and are uncompiled. No theorem here should be cited as Lean-verified.
