# DG2-013: Value-aware versus prediction-aware lossy quotients of multi-turn research transcripts

- **Campaign**: `DG-COTP-02` | **Faculty**: `4. Compactification and sufficient-state theory`
- **Difficulty**: `L5` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Derive sufficient-state error bounds for lossy compression of multi-turn research transcripts under budgeted adaptive queries. Construct an exact finite counterexample where a compressed state has arbitrarily small next-observation prediction error yet induces large downstream decision regret.

## Scientific question and motivation

Derive sufficient-state error bounds for lossy compression of multi-turn research transcripts under budgeted adaptive queries. Construct an exact finite counterexample where a compressed state has arbitrarily small next-observation prediction error yet induces large downstream decision regret.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `Compactification-Theory@28d8186d2393:experiments/interface-relative-compactification/README.md` (SHA-256 `3a48efa322b37869...`) — IRC-02: interface-relative compactification experiment protocol
- `EvalMath@7c9214f128f8:paper/adaptive_disclosure.md` (SHA-256 `f01a59b55067e0a2...`) — Adaptive disclosure: exact transcript fibres and an interval-query separation

## Definitions and assumptions

Scope. The two pinned sources (IRC-02 protocol; EvalMath adaptive_disclosure paper) are known to me only by title and tags, not content. Everything below is derived from the fixture and standard theory. No verifier has been run and no execution result is reported.

Model (general). Finite world set Omega with prior mu. Each query q is a deterministic map from Omega to answers, with cost c_q; total budget B. A transcript h is a sequence of (query, answer) pairs. Its fibre F(h) is the set of worlds consistent with all answers; its residual budget is b(h) = B minus spent cost. After stopping, the agent takes a decision d with utility u(d, w) in [0, U]. A lossy quotient is a map phi from transcripts to compressed states z.

Fixture interpretation [ASSUMPTION A1, not confirmed]. The 8 weights are an unnormalised prior over 8 hidden worlds 0..7 (total 31). Each query is a membership test 'is the hidden world in members?' with the listed cost. The budget 3 bounds the total cost along every root-to-leaf path of an adaptive policy. The terminal decision is a guess of the hidden world with 0/1 utility, so the value is MAP identification probability. The query list matches the first 8 intervals of length 1..3 over starts 0,1,2, which is consistent with A1.

Rival interpretation [A2]. Since there are 8 queries and 8 weights, the weights could instead be per-query values over a 4-point domain. The fixture alone cannot decide between A1 and A2.

Conventions. A non-adaptive policy is a fixed query set of total cost at most B. Unless stated otherwise, re-asking a query is allowed and costs again. Queries are indexed 0..7 in fixture order; q2 = {0,1,2}, q3 = {1}, q5 = {1,2,3}, each of cost 1.

## Main mathematical arguments

PART 1. Exact sufficient state [PROVED].
For deterministic queries the posterior given h is mu restricted to F(h) and renormalised. The affordable continuations depend only on b(h). So (F(h), b(h)) is an exact sufficient state, with
V(F, b) = max( max_d E[u(d,w) | F], max over q with c_q <= b of sum_a mu(q=a | F) * V(F intersect q^-1(a), b - c_q) ).

PART 2. Error bounds for lossy quotients [PROVED].
(a) Terminal bound. Let the compressed state carry a surrogate belief muhat_z, and let delta(h) = TV(mu_h, muhat_phi(h)). For every d, |E_mu_h u(d) - E_muhat u(d)| <= U*delta(h). So the decision that is greedy for muhat has regret at most 2*U*delta(h) at h.
(b) Multi-turn bound. Assume b is retained exactly and that for every transcript h and decision d:
  (P1) |E[u(d,w) | h] - rhat(phi(h), d)| <= eps_r, with rhat clipped to [0, U];
  (P2) for every affordable q, TV( law of phi(h.(q,A)) given h, Phat(. | phi(h), q) ) <= delta_T.
Let alpha_t bound |Q_t(h,a) - Qhat_t(phi(h),a)| with t query steps remaining. For stopping actions the gap is at most eps_r. For a query, the gap is at most alpha_(t-1) + U*delta_T: push the value gap through the true kernel, then swap kernels at cost U*TV. Hence alpha_t <= eps_r + t*U*delta_T. The same recursion bounds |V^pi_t(h) - Vhat_t(phi(h))| for the policy pi that is greedy in the compressed model. Therefore
  regret(h) <= 2*(eps_r + T*U*delta_T), T <= floor(B / c_min).
For the fixture, T <= 3. The terminal error eps_r does not accumulate because reward is collected once.
(c) What the bound needs. It needs P1 (value-awareness) and P2 for all affordable queries (closure). Next-observation accuracy controls only a marginal of the belief and gives neither. It is sufficient in one special case: if u(d,w) = g(d, q*(w)) for a single affordable query q*, then accuracy on q* alone gives regret at most 2*U*delta_q*.

PART 3. Exact counterexample family CE(eps), 0 <= eps < 1/2 [PROVED].
Worlds w = (x, y) in {0,1}^2, with x uniform and P(y = x) = 1/2 + eps. Queries: q_x reveals x at cost 2; q_y reveals y at cost 1. Budget B = 3. Decision: guess t = x XOR y, with utility 1 if correct and 0 otherwise.
- Full transcript: ask q_x then q_y (cost 3). Then t is known and the value is 1.
- Compressed state: after turn 1, phi forgets the answer x and keeps only residual budget 1. The only affordable query is q_y.
- Next-observation error: P(y=1 | h) = 1/2 + eps or 1/2 - eps, while P(y=1 | z) = 1/2. The TV error is exactly eps on every transcript and for every affordable next query. Excess log-loss is 1 - H2(1/2 + eps) bits, which is O(eps^2).
- Compressed value: after seeing y, P(t = 0 | y) = P(x = y) = 1/2 + eps, so the best guess wins with probability 1/2 + eps.
- Regret = 1 - (1/2 + eps) = 1/2 - eps exactly. For example eps = 1/10 gives 2/5 and eps = 1/100 gives 49/100. With stake M the regret is M*(1/2 - eps).
- Consistency with 2(a): the full-belief TV between mu_h and the compressed belief is exactly 1/2, so the bound 2*U*delta = 1 holds. The failure is that next-observation TV (eps) is not belief TV (1/2). The discarded bit x is nearly independent of the next observation but is the decision-relevant coordinate through the XOR.
- Remark: with utilities scaled as 1/eps (a rare catastrophic world of prior mass eps), even averaged belief TV of order eps gives constant regret. So the factor U in 2(a) cannot be removed.

PART 4. Fixture computation under A1 [PROVED given A1].
Prior masses for worlds 0..7 are 5,5,2,5,5,4,2,3; total 31. No query contains any of worlds 4..7, so R = {4,5,6,7} (mass 14, maximum weight 5) is never split. Every reachable partition is therefore a coarsening of {0},{1},{2},{3},R. MAP success is at most (5+5+2+5+5)/31 = 22/31.
Achievability non-adaptively at cost 3 with q2, q3, q5: the answer vectors are world 0 -> (1,0,0), world 1 -> (1,1,1), world 2 -> (1,0,1), world 3 -> (0,0,1), R -> (0,0,0). All are distinct. So optimal adaptive = optimal non-adaptive = 22/31 and the adaptivity gap is 0. Budget 3 is the minimum cost: 5 cells need at least 3 binary queries, each of cost at least 1.
Budget curve:
- B = 0: 5/31.
- B = 1: 10/31 (one cost-1 query gives two cells, each with maximum 5).
- B = 2: 20/31. Achieved by q2 and q5 with cells {0}, {1,2}, {3}, R. It is optimal because at most 4 leaves force a merge losing at least the weight 2.
- B = 3: 22/31.
Other functionals of the finest partition: expected fibre mass 275/31; expected fibre cardinality 73/31.

PART 5. Fixture-embedded quotient [PROVED given A1].
Run q2, then q5, and merge the transcripts (q2 = no, q5 = yes), with fibre {3}, and (q2 = no, q5 = no), with fibre R, into one state z with residual budget 1. Every fresh affordable query (q0, q3, q6) answers 'no' with probability 1 on both fibres, so next-observation error is exactly 0.
- If re-asking is forbidden, or the logged continuation q3 is frozen, the final cells are {0}, {1}, {2}, {3} union R. The value is 17/31 and the regret is 5/31.
- If re-asking q5 is allowed, a replanning agent recovers 22/31 and the regret is 0.
So regret here depends on budget-aware replanning, not on predictive accuracy.

PART 6. Conjecture [CONJECTURE, unproved].
The coarsest quotient that is both closed under updates and value-exact is the bisimulation quotient of (F, b) with respect to the terminal utility profile max_d E[u | F]. Q*-equivalence alone is strictly coarser but in general is not recursively updatable.

Under A2 (weights per query, additive value) the budgeted optimum would be 14 via queries 0, 3, 5. This is conditional on A2 and is not my primary claim.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

1. Freeze. Record the primary prediction 22/31 and the secondary values with packet hash 7c13cc5b400aa3c2f863946373518cf86f68ae6351d6074a624bbcb7f94d100e before any verifier call.
2. Semantics check. Read the verifier schema to decide A1 (weights per hidden world) versus A2 (weights per query), and whether re-asking is permitted. Record the finding before looking at values. Under A2, score against the conditional value 14 and mark the primary prediction as interpretation-mismatched, not confirmed.
3. Exact enumeration. In rational arithmetic, enumerate all adaptive decision trees with path cost at most 3 by dynamic programming over (fibre, residual budget), and all query subsets of total cost at most 3. Report both optima, the gap, and the terminal fibres.
4. Budget sweep. Repeat for B = 0, 1, 2, 3 and compare with 5/31, 10/31, 20/31, 22/31.
5. Quotient test. Apply the Part 5 merge. Compute next-observation TV for each fresh affordable query (predicted 0). Compute the value with re-asking forbidden (predicted 17/31) and allowed (predicted 22/31).
6. Counterexample test. Build CE(eps) for eps in {0, 1/10, 1/100} as a 4-world instance with costs 2 and 1 and budget 3. Compute next-observation TV (predicted eps), full-state value (predicted 1), compressed value (predicted 1/2 + eps), and full-belief TV (predicted 1/2). Check that the bound 2*U*delta holds with belief TV and fails if next-observation TV is substituted.
7. Bound stress test. On random small instances with at most 6 worlds and at most 5 queries, compute eps_r and delta_T exactly for random quotients and check regret <= 2*(eps_r + T*U*delta_T). Any violation falsifies H2.
8. Decision rule. Exact equality is required throughout. Report mismatches verbatim, do not retune after seeing results, and label the Part 6 conjecture as untested unless step 7 is extended to bisimulation quotients.

## Findings

- `evalmath_adaptive_disclosure` -> status `verified_exact_finite`, observed `22/31`, prediction_match=`True` (receipt `e702e8883cdb6b75...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-013
```

### Minimal follow-up research tickets

- **T-DG2-013-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-013
```
