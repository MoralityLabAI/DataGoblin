# Continuation-sufficient research-state quotients under source revocation: a Nerode characterization, a minimal posterior-only counterexample, and an exactly verified finite selection-risk instance

Campaign DG-COTP-02, root DG2-002. Status: the finite fixture values are independently verified (exact rational). All theorems are hand arguments. Nothing is Lean-verified.

## 1. Abstract

We ask when two research states (histories of sourced observations, source revocations and amendments) admit the same optimal continuation policy, and what the smallest state preserving this is. We argue that the exact minimal recursively updatable sufficient state is the Nerode right-congruence of the optimal-action-set signature. In a provenance model with latent truth theta and a validity pattern over revocable roots, the joint belief over (theta, validity) plus a public register is sufficient, and is necessary under task richness and identifiability. The theta-marginal posterior is not sufficient: with binary theta and one revocable root, two histories share marginal 5/8 but have unique optimal actions 'wait' and 'act'. An independent exact verifier confirmed our frozen prediction 18/31 for the label-channel selection risk on the campaign fixture (17/31 without feedback, 1 with full information). It also reported 48 continuation classes and 6 minimal bits. Re-analysis shows that minimality depends on the criterion: 3 label classes under optimal-set equality, and two different 2-cell partitions under value preservation.

## 2. Scientific question and motivation

A research agent accumulates evidence from sources that may later be revoked, and records amendments in some order. Carrying the full history is expensive. Carrying only the current posterior is cheap but, as shown below, unsafe. The question is which compression is exactly lossless for every future decision, which features of chronology it must keep, and how a learner could approximate it. A second motivation comes from adaptive evaluation: a transcript leaked to a selecting agent inflates false-authorization risk, and the amount depends on what the transcript preserves, not on its size.

## 3. Relationship to existing literature

References are cited from memory. The pinned repository anchors were used by title and tag only.

- Minimal state as a coarsest right congruence: the Myhill-Nerode theorem and Moore-machine minimization. Our Theorem 1 is an instance, not a new result.
- Belief-state sufficiency in partially observed control: Astrom (1965); Smallwood and Sondik (1973); Kaelbling, Littman and Cassandra (1998). Predictive state representations: Littman, Sutton and Singh (2001).
- Bisimulation and its metrics for MDPs: Givan, Dean and Greig (2003); Ferns, Panangaden and Precup (2004).
- Comparison of experiments: Blackwell (1953).
- Assumption-based truth maintenance: de Kleer (1986). Its labels over assumption sets are the logical analogue of our counterfactual posterior table over revocation subsets.
- Partial commutation: Cartier and Foata (1969); Mazurkiewicz (1977). Commutative replicated data types: Shapiro et al. (2011).
- Adaptive data analysis and selection: Dwork et al. (2015); Blum and Hardt (2015); Russo and Zou (2016).
- Weight-shared recursive reasoners: 'tiny recursive models', Jolicoeur-Martineau (2025).

## 4. Definitions and assumptions

- Events. The alphabet Sigma contains obs(r, y) (observation y attributed to root r), rev(r) (root r revoked) and amd(i, c) (item i amended to content or source c). Admissible histories H form a prefix-closed subset of Sigma*.
- Latent state. omega = (theta, v), with theta in a finite set Theta and v in {0,1}^R the validity pattern, under prior pi. A valid root emits through a known theta-dependent kernel. An invalid root emits theta-independent noise. rev(r) truthfully reveals v_r = 0.
- Register. rho(h) is the public bookkeeping (revoked set, current content and source of each item). The effective register is rho modulo 'same admissible continuations and same future kernels'.
- Tasks. A family of tasks tau, each with finite action sets and payoffs depending on (omega, register, actions). A*_tau(h) is the set of optimal first actions under optimal continuation.
- Continuation equivalence. h ~ h' iff for every word w, hw is admissible iff h'w is, and A*_tau(hw) = A*_tau(h'w) for every tau.
- Assumption R1 (richness). For every u in R^(Theta x {0,1}^R), the family contains the bet 'take u(omega) or abstain for 0' at every history.
- Assumption R2 (identifiability). Distinct effective registers are separated by admissibility or by some bet after some word.
- Fixture. Seven atoms with null weights (6,5,2,5,5,6,2), total 31; three false-authorization events; transcript labels (1,2,0,1,2,0,1); best_of_k 7; revocable_roots 4. For a partition P of atoms, the selection risk is R(P) = sum over cells c of max over events j of w(E_j and c), divided by 31.

## 5. Main mathematical arguments

**Theorem 1 (exact minimal quotient; standard).** (a) ~ is a right congruence. (b) If phi: H -> S is recursively updatable, phi(hx) = upd(phi(h), x), and sufficient, A*_tau(h) = read_tau(phi(h)), then phi(h) = phi(h') implies h ~ h'. (c) H/~ is itself recursively updatable and sufficient. Hence H/~ is the unique minimal such state up to isomorphism.

Proof. (a) is immediate from the quantifier over all w. (b) By induction phi(hw) = phi(h'w), so the read-outs agree after every w. (c) Define upd([h], x) = [hx], well defined by (a), and read([h]) = A*(h).

**Theorem 2 (belief form; hand argument).** Let b_h be the posterior over (theta, v) given h. (a) (b_h, rho_h) is recursively updatable by Bayes filtering and determines all A*_tau, so equal (b, rho) implies ~. (b) Under R1 and R2, h ~ h' implies b_h = b_h' and equal effective registers.

Proof of (b), belief part. If b_h differs from b_h', pick u0 with <u0, b_h> > <u0, b_h'> and subtract the midpoint constant. Both are probability vectors, so the shifted u has <u, b_h> > 0 > <u, b_h'>. The bet is then uniquely optimal at h and abstaining is uniquely optimal at h'. The register part is R2.

Equivalently, the state is the counterfactual table v -> P(theta | h, v) on the support of P(v | h), together with P(v | h) and the effective register. This gives the necessary and sufficient condition: two research states admit the same optimal continuation policies exactly when these three objects coincide.

**Corollary (posterior-only fails).** The marginal m_h(theta) = sum over v of b_h(theta, v) is sufficient only if it determines the ~ class on reachable histories. It fails whenever two reachable histories share m but some revocation word moves their marginals to opposite sides of a decision threshold.

**Proposition (chronology).** If the updates of x and y commute on all reachable states and admissibility is symmetric, then hxyw ~ hyxw. So ~ factors through the trace monoid of the independence relation. Revocations of distinct roots commute. For R = 4 there are 1+4+12+24+24 = 65 ordered chronologies of distinct revocations and 2^4 = 16 resulting states. Under last-writer-wins, two amendments to the same item do not commute. If revocation deletes current dependents, then rev(r) and a re-sourcing amendment moving an item off r do not commute: the item survives only if the amendment comes first.

**Criterion dependence of minimality.** If 'same optimal continuation' is weakened to 'some common optimal selector exists', the compatibility relation is not transitive and minimal partitions need not be unique. The fixture exhibits this (Section 7).

**Proposed recurrent learner (untested).** A single weight-shared cell z_{t+1} = f(z_t, x_t) reads the event stream. Three training signals are proposed:
1. A Nerode probe loss: from z, predict optimal-action sets (or Q-values) for sampled probe bets after sampled continuation words, always including counterfactual revocation probes.
2. A commutation-consistency penalty ||f(f(z,x),y) - f(f(z,y),x)|| on pairs declared or discovered to be independent.
3. A vector-quantized bottleneck whose codebook size is swept. The smallest size with zero probe error estimates the class count.

Evaluation would be against the exact quotient on exhaustively enumerated small worlds, reporting over-merge and under-merge errors separately. Controls would be a posterior-only baseline, which must fail on the counterexample below, and an order-shuffle ablation.

## 6. Experimental methods and controls

- Before observation we froze the primary prediction 18/31 (confidence 0.4, reflecting uncertainty about verifier semantics) and four alternatives: 17/31, 1, 40/31 and 27407200607/27512614111. The comparison rule was exact rational equality.
- An independent exact-rational adapter (evalmath_selection_risk, module selection_risk_continuations) ran on an isolated local CPU. Applicability conditions checked: finite positive null weights, boolean false-authorization events, declared transcript partition. No violations.
- Internal controls: hand values for the no-feedback and full-information risks were derived alongside the headline value.
- Not controlled: only one fixture was run; there was no negative-control fixture; the second listed module (dynamic_filtration_validity) was not run; four requested diagnostic outputs (per-label argmax, uncapped union bound, the two formulas) were not returned.

## 7. Findings

Verifier-certified (verified_exact_finite, algebraic identity):

| Quantity | Value | Frozen prediction |
|---|---|---|
| post_transcript_risk | 18/31 | 18/31 (exact match) |
| no_feedback_risk | 17/31 | 17/31 (secondary hand value) |
| full_information_risk | 1 | 1 (secondary hand value) |
| risk_inflation | 1/31 | not separately frozen |
| continuation_equivalence_classes | 48 | not predicted |
| continuation_sufficient_min_bits | 6 | not predicted |
| best_of_k_kl_upper_nats (k=7) | 1.0887672919 | not predicted |

Hand analysis (not independently verified):

| Label | Atoms (weight, signature E1E2E3) | Joint weights E1, E2, E3 | Optimal set |
|---|---|---|---|
| 0 | 2 (2, 011), 5 (6, 100) | 6, 2, 2 | {E1} |
| 1 | 0 (6, 100), 3 (5, 001), 6 (2, 011) | 6, 2, 7 | {E3} |
| 2 | 1 (5, 010), 4 (5, 101) | 5, 5, 5 | {E1, E2, E3} |

- Headline: 6 + 7 + 5 = 18. No feedback: max(17, 9, 14) = 17. The events cover all atoms, so full information gives 1.
- Merging labels {0,2} gives 11 + 7 = 18, and merging {1,2} gives 6 + 12 = 18. Merging {0,1} gives 12 + 5 = 17. So a 1-bit transcript attains the full inflation, in two distinct ways, while optimal-set equality keeps 3 classes.
- Transcript size is not the driver. The best arbitrary 2-cell partition of atoms gives 26/31, and some 3-cell partition gives 1, against 18/31 for the declared 3-label transcript.
- Post hoc readings: 48 = 3 * 2^4, 6 = ceil(log2 48), and ln 7 - 6/7 = 1.0887672919, which is KL(Beta(7,1) || Uniform). These fit the output but the verifier did not confirm them as its formulas.

## 8. Counterexamples and limitations

**Minimal counterexample to posterior-only compression (hand-derived).** Theta is {0,1} with a uniform prior. Root A has validity prior 1/2; if valid, P(s=1 | theta=1) = 3/4 and P(s=1 | theta=0) = 1/4; if invalid, P(s=1) = 1/2. Root B is certainly valid with P(s=1 | theta=1) = 5/8 and P(s=1 | theta=0) = 3/8. Let h = obs(A,1) and h' = obs(B,1).

- At h the joint over (theta, v_A) is (1,1): 3/8, (0,1): 1/8, (1,0): 2/8, (0,0): 2/8, so the marginal is 5/8. At h' the marginal is also 5/8.
- Actions: 'act' pays +1 if theta=1 and -3/2 if theta=0; 'abstain' pays 0; 'wait' costs 1/16, triggers an audit revealing validity, and then allows act or abstain.
- At h: act is worth 1/16. Wait is worth (1/2)(3/4 - 3/8) + (1/2)(0) - 1/16 = 1/8. So A*(h) = {wait}.
- At h': the audit is uninformative about theta, so wait is worth 1/16 - 1/16 = 0 and act is worth 1/16. So A*(h') = {act}.
- Nerode form without 'wait': after the word rev(A), the marginal at h is 1/2 (abstain uniquely optimal) and at h' is 5/8 (act uniquely optimal).

The example is minimal in that theta is binary, there is one revocable root and one signal. With no revocable root and theta-measurable payoffs, the marginal is sufficient.

**Fixture analogue.** Atoms 2 and 5 share label 0 but have complementary signatures 011 and 100, so no label-measurable selector is right on both. The verified gap between 18/31 and 1 is consistent with this. The identification of 'label' with 'posterior-only' is our analogy.

**Limitations.** The verification covers one finite fixture and one module. The fixture has no root-to-atom map, so the revocation and chronology claims are untested. Theorems 1-2 and the proposition are hand arguments. The amendment semantics are conventions. No Lean receipt exists and the candidate Lean statement is uncompiled. The learner is untested. The snippet in Section 10 was not executed in this session.

## 9. Open questions

1. Which equivalence does the verifier's class count implement? Round 2 fixture A (labels 1,2,0,1,2,0,3) predicts risk 19/31 and separates 64, 48 and 32 classes.
2. With an explicit provenance map, does the class count fall below labels * 2^R?
3. What is the exact minimal quotient under theta-only payoffs?
4. What is the complexity of minimum value-preserving partitions, and how common is non-uniqueness?
5. Are there regret bounds for approximate quotients under revocation?
6. Does public e-process validity under the actor's filtration require extra state?
7. Can a recurrent learner discover the independence relation unsupervised?

## 10. Reproducibility instructions

- Packet sha256: 6dac3039f7e3a12d85e1b923dd806052778875329a8039258d8d6ca184082679
- Observation sha256: 7a225bbbd71c623f45243ad8e2e471a29e19fea05366a65357748c0101f52fb1
- Audit receipt sha256: d28d07e4d52fb756013de6802519bcbb0f34f5401007ca11ad7e7d4de92a039e
- Authoritative reproduction: rerun verifier evalmath_selection_risk on the fixture in the root packet with exact rational arithmetic.
- Independent hand check (Python standard library). The values in comments are hand-computed, because the snippet was not executed in this session:

```python
from fractions import Fraction as F
from math import log
w = [6, 5, 2, 5, 5, 6, 2]
lab = [1, 2, 0, 1, 2, 0, 1]
E = [[1,0,0,0,1,1,0], [0,1,1,0,0,0,1], [0,0,1,1,1,0,1]]
W = sum(w)
def risk(cells):
    return F(sum(max(sum(w[a] for a in c if e[a]) for e in E) for c in cells), W)
L = [[a for a in range(7) if lab[a] == t] for t in sorted(set(lab))]
print(risk([list(range(7))]))        # 17/31  no feedback
print(risk(L))                       # 18/31  declared labels
print(risk([[a] for a in range(7)])) # 1      full information
print(risk([L[0] + L[2], L[1]]))     # 18/31  merge labels 0 and 2
print(risk([L[0], L[1] + L[2]]))     # 18/31  merge labels 1 and 2
print(risk([L[0] + L[1], L[2]]))     # 17/31  merge labels 0 and 1
print(round(log(7) - 6/7, 10))       # 1.0887672919
```

- Round 2 frozen predictions are recorded in proposed_action_round2. For fixture A, set lab = [1, 2, 0, 1, 2, 0, 3]; the expected risk is 19/31.
- Lean: the candidate statement must be compiled against Mathlib and an independent kernel receipt obtained before any formal-verification claim is made.
