# DG2-003: Adaptive allocation policy for expensive research actions under uncertain verifier reliability

- **Campaign**: `DG-COTP-02` | **Faculty**: `6. Learning theory, data curricula and adaptive computation`
- **Difficulty**: `L6` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Formulate a finite-horizon adaptive allocation policy for expensive research verification actions when verifier reliability and shared-error rate are unknown, derive its exact finite-horizon Bellman optimality conditions, and characterize when calibrating the verifier beats running an uncalibrated confirmation test.

## Scientific question and motivation

Formulate a finite-horizon adaptive allocation policy for expensive research verification actions when verifier reliability and shared-error rate are unknown, derive its exact finite-horizon Bellman optimality conditions, and characterize when calibrating the verifier beats running an uncalibrated confirmation test.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `EvalMath@7c9214f128f8:paper/agency_unknown_reliability.md` (SHA-256 `420243562fa438e9...`) — FAW-03: Bayesian experiment design with an unknown evaluation channel
- `EvalMath@7c9214f128f8:paper/gold_calibration_second_grader.md` (SHA-256 `b66d94c8feaa7972...`) — Estimating the gold grader's error with a second grader
- `DataGoblin@cce1e070fad5:docs/data_collection_etiquette.md` (SHA-256 `3bb0a5cc3860e390...`) — Data collection etiquette and LDT sorting

## Definitions and assumptions

Scope and provenance. I was given only the titles, tags and hashes of the three anchors (FAW-03 unknown evaluation channel; gold calibration with a second grader, tagged failed_or_counterexample; data collection etiquette). I have not seen their contents and do not attribute any specific claim to them. All modelling choices below are my own, and nothing here is an execution result: every number is a hand derivation that the verifier should check.

A. General decision problem (theory part). A claim has truth H in {0,1} with prior pi = P(H=1). Terminal decision: accept (payoff +g if H=1, -l if H=0) or reject (payoff 0), with g,l > 0. A verifier has unknown type theta. Two costly actions are available under a hard budget B: T = run the verifier on the target claim (cost c_T, verdict + or -); C = run the verifier on a gold item of known truth (cost c_C). Shared error means the verifier's error is persistent and correlated with the claim-producing process, so repeating T does not average it out.

B. Tractable model M used for closed forms. theta is G with probability q and B with probability 1-q. A G verifier reports the truth with accuracy a in (1/2,1), independently across runs. A B verifier is a rubber stamp: it outputs + on every item, on every run. Here q is the unknown reliability mass and 1-q the shared-error rate. Calibration uses a gold negative, so P(pass|G)=a and P(pass|B)=0. Continuous priors on (reliability r, shared-error rate s) are covered by the general Bellman equation but not by the closed form.

C. Fixture interpretation (an assumption, not confirmed). 6 latent states with prior masses weights/22 = (5,4,2,2,4,5)/22. Each query is a noiseless membership test 'is the latent state in members?' with the listed cost. Total cost along every path is at most the budget 3. Terminal reward is the probability of naming the latent state correctly (the Bayes MAP guess). Queries only mention states 0..3, so states 4 and 5 have identical answer signatures under every query. The verifier's true objective is unknown to me; alternatives are listed as competing hypotheses.

D. Identifiability fact motivating calibration (proved by parameter counting). With two binary graders and no gold labels, the observable joint verdict distribution has 3 free parameters. The unknowns (base rate, two accuracies, error correlation) number at least 4. So the shared-error rate is not identifiable from agreement data alone. Only gold-labelled calibration, or within-verifier disagreement, can separate 'reliable and claim true' from 'errors shared'.

## Main mathematical arguments

1. Exact finite-horizon Bellman conditions (general; proved by the standard dynamic-programming argument).
Let m be the unnormalised joint measure over (H, theta, Z) given the history, where Z collects persistent per-item error latents. This makes shared errors Markov in the augmented state. For an action a with outcome o and likelihood L_a(o | H, theta, Z), define m_o = m times L_a(o | .). Define the stop value S(m) = (g m(H=1) - l m(H=0))^+. Then
  W(m, B) = max{ S(m), max over a in {C,T} with c_a <= B of sum_o W(m_o, B - c_a) }, and W(m, B) = S(m) when B < min(c_C, c_T).
The optimal policy picks any maximiser. The normalised value is W divided by m(all).
Lemma 1 (proved by induction on B). W(., B) is positively homogeneous and convex in m, and nondecreasing in B. Hence information never hurts, and under a pure budget constraint leftover budget is weakly worth spending.
Lemma 2 (proved). If H is independent of (theta, Z) under m and the budget left after C is below c_T, then C has zero value. L_C does not depend on H, so each m_k keeps the ratio m(H=1):m(H=0), and sum_k S(m_k) = S(m). Calibration is therefore worth only its option or interpretive value: it must be paired with a target test, before or after.
Lemma 3 (proved). For a fixed multiset of actions the terminal information is order-independent. Order matters only through adaptive branching. With unit costs and B=2, the value is V_2 = max(U_TT, U_CT), where CT and TC are informationally equivalent.

2. Closed form in model M.
Notation, all joint masses for a good verifier: A0 = g pi - l(1-pi); A+ = g pi a - l(1-pi)(1-a); A- = g pi (1-a) - l(1-pi) a; A++ = g pi a^2 - l(1-pi)(1-a)^2; A-- = g pi (1-a)^2 - l(1-pi) a^2. Identities: A+ + A- = A0, and A+ - a A0 = l(1-pi)(2a-1) > 0.
Single test: U_T = (q A+ + (1-q) A0)^+ + q (A-)^+. A minus verdict reveals type G.
Calibrate then test: a pass has joint mass q a and reveals G. A fail leaves masses q(1-a) on G and 1-q on B. So U_CT = q a (A+)^+ + (q(1-a) A+ + (1-q) A0)^+ + q (A-)^+.
Double test: U_TT = (q A++ + (1-q) A0)^+ + 2 q a(1-a) (A0)^+ + q (A--)^+.
Proposition 1 (proved). U_CT - U_T = x^+ + y^+ - (x+y)^+ >= 0, with x = q a A+ and y = q(1-a) A+ + (1-q) A0. It is strictly positive iff A+ > 0 and y < 0, that is A0 < 0 < A+ and q < q_star = |A0| / (|A0| + (1-a) A+). So when the feasible alternative is one uncalibrated test (for example c_C + c_T <= B < 2 c_T), calibration helps exactly when the prior is sceptical, a trusted confirmation would flip the decision, and a confirmation after a failed calibration would not. The gain is q a A+ - (q A+ + (1-q) A0)^+.
Theorem 1 (proved; unit costs, B=2). Take the sceptical regime A0 < 0 < A+. Then A- < 0 and A-- < 0, so U_TT = (q A++ + (1-q) A0)^+. Let q2 = |A0| / (|A0| + A++) and D = l(1-pi)(1-a)(2a-1) = A++ - a A+. One checks (1-a)A+ < D < A++, since D - (1-a)A+ = a(1-a)|A0| > 0 and A++ - D = a A+ > 0. Hence q2 < q_dagger < q_star with q_dagger = |A0| / (|A0| + D). Let f(q) = U_CT - U_TT. It is piecewise linear:
  for q <= q2, f = q a A+ > 0;
  for q2 <= q <= q_star, f = |A0| - q(|A0| + D), strictly decreasing with unique zero at q_dagger;
  for q >= q_star, f = q a(1-a) A0 < 0.
Therefore calibrate-then-test strictly beats double confirmation iff q < q_dagger.
Complement (proved). If A0 >= 0 (default accept) then y >= 0, so U_CT = U_T <= U_TT. If A+ <= 0 then U_CT = 0 <= U_TT. In both cases calibration never strictly wins. The reason in the default-accept case is that the only decision-relevant verdict, a minus, self-certifies the verifier.
Interpretation. Calibration beats confirmation when (i) the decision hinges on a confirming verdict, (ii) trust q is below q_dagger so that a rubber-stamp plus cannot move the posterior past the action threshold, and (iii) a calibrated plus would. For high trust (q > q_dagger) replication is better, because A++ > A+ when A0 < 0.
Hand-worked example (my arithmetic, to be verified). pi=3/10, g=l=1, a=9/10 gives A0=-2/5, A+=1/5, A++=59/250, D=7/125, q_dagger=50/57 (about 0.877). At q=4/5: U_CT=18/125 > U_TT=68/625. At q=9/10: U_CT=81/500 < U_TT=431/2500.
Conjectures (not proved). (a) Single crossing persists for noisy shared-error verifiers and Beta priors. (b) q_dagger(B) is nonincreasing in the horizon, because any minus among repeated tests reveals G.

3. Fixture instance (exact, by hand, under interpretation C).
Bellman recursion on (consistent set S, remaining budget b), with unnormalised masses:
  V_b(S) = max{ max over h in S of w_h, max over q with c_q <= b of V_{b-c_q}(S intersect M_q) + V_{b-c_q}(S minus M_q) }, and V_b(empty) = 0.
Upper bound (proved). No query contains state 4 or 5, so every reachable cell containing 5 also contains 4. Any policy's value is therefore at most 22 - 4 = 18.
Achievability (proved by construction). Using zero-based positions in the fixture query list, ask q2 = {0,1,2} (cost 1). On yes, ask q0 = {0}, and on its no ask q3 = {1}; the path cost is 3 and states 0, 1, 2 are isolated, worth 5+4+2 = 11. On no, ask q5 = {1,2,3}; the path cost is 2 and the cells are {3} and {4,5}, worth 2+5 = 7. The total is 18, so V_3 = 18/22 = 9/11.
The non-adaptive set {q2,q5,q3} (cost 3) gives signatures 0:(1,0,0), 1:(1,1,1), 2:(1,1,0), 3:(0,1,0), 4 and 5:(0,0,0), which is also 18. The adaptivity gap is 0 under this objective.
Budget curve by the same recursion: V_0 = 5/22, V_1 = 10/22 (q0 or q2), V_2 = 16/22 (q2 then q0 on yes and q5 on no), V_3 = 18/22.
Cost-2 queries are strictly suboptimal as first actions at B=3; for example q1 first yields at most 16.
Myopic tie: q0 and q2 both give 10 after one step, and both continue to 18. From q0 this requires adaptive branching (q2, then q3 or q5), which illustrates Lemma 3: order matters only through branching.
Values under the alternative objectives: singleton-identified mass or coverage 13/22 (H2); linear-span disclosure 11/22 (H3); expected residual version-space mass (25+16+4+4+81)/22 = 65/11.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

Pre-registration. The primary prediction (9/11), the secondary predictions (gap 0; budget curve 5/22, 5/11, 8/11, 9/11) and the hypothesis-switch rules are frozen above, before any verifier output is seen.

Stage 1 (fixture, decisive).
1. Run exhaustive dynamic programming over (subset of the 6 states, remaining budget 0..3) using the recursion in derivation section 3, with exact rational arithmetic.
2. Independently brute-force all adaptive decision trees of total path cost at most 3 as a cross-check on the DP.
3. Enumerate all query subsets of total cost at most 3 for the non-adaptive optimum.
4. Record the verifier's own objective definition and compare values by exact equality.
5. Decision: equality with 9/11 confirms H1; 13/22 or 13 confirms H2; 1/2 or 11 confirms H3; anything else rejects all three, and the objective must be re-derived from the verifier's definition before any further claim.

Stage 1 controls.
(a) Add a hypothetical query {4}. The predicted MAP optimum at budget 3 stays 18/22, because six singleton cells would need at least 4 cost-1 queries along the deepest path. Predicted value at budget 4: 22/22.
(b) Set all costs to 1. Prediction unchanged at 18/22.
(c) Replace the weights by uniform. Predicted value 5/6.
These test that the bound mechanism (inseparability of 4 and 5), rather than coincidence, drives the value.

Stage 2 (theory, H4).
1. Enumerate the budget-2 tree of model M exactly on the rational grid pi in {1/10,...,9/10}, a in {11/20,...,19/20}, q in {1/20,...,19/20}, (g,l) in {(1,1),(1,3),(3,1)}.
2. Compute U_T, U_CT and U_TT directly from joint outcome masses, without using the closed forms.
3. Check (i) the three closed forms, (ii) sign(U_CT - U_TT) against the condition A0 < 0 < A+ and q < q_dagger, (iii) the worked example values 18/125, 68/625, 81/500, 431/2500.
A single mismatch falsifies H4 as stated.

Stage 3 (conjecture, H5; exploratory, lower priority).
1. Replace the rubber stamp by a biased-noisy verifier and put Beta priors on (r,s), discretised.
2. Solve the Bellman recursion exactly for B = 2,3,4.
3. Count sign changes of U_CT - U_TT in prior mean reliability and track the critical trust level against B.

Reporting. Report all outcomes including refutations. No result is claimed here, and nothing above has been executed.

## Findings

- `evalmath_adaptive_disclosure` -> status `verified_exact_finite`, observed `9/11`, prediction_match=`True` (receipt `bfdb54c8cac7afbc...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-003
```

### Minimal follow-up research tickets

- **T-DG2-003-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-003
```
