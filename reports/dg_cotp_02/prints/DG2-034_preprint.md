# Cycle-space fibres in evaluation leakage: shared judge error, marginal non-identifiability and score-only query bounds on a K(2,2) fixture

Campaign DG-COTP-02, root DG2-034, Round 2. Verification status: one fixture verified exact-finite by an independent exact-rational adapter. No statement in this note is Lean-verified.

## Abstract

An independent exact-rational verifier confirmed a frozen prediction for the DG2-034 fixture: with clean accuracy 4/5, marginal judge error 1/10 and judge error on wrong answers 1/2, the judged accuracy is 9/10 and the implied judge error on correct answers is 0. The verifier also returned values that were not predicted: an independent-judge baseline 37/50, a shared-error excess 4/25, a noise ceiling 9/10 that is reached without memorization, cycle-space dimension 1 with 'separate != joint' for K(2,2), and score-only query bounds 10 and 73 for locating 12 failures among 50 items. I reconstruct formulas that reproduce every value and derive: (i) excess = 2a(1-a)(eps1 - eps0); (ii) given the marginals, judged accuracy ranges over [|a-eta|, 1-|1-a-eta|], with the fixture at the top; (iii) judged accuracy minus (1-eta) equals (1-a)(2*eps1 - 1). I propose a cycle-pairing identifiability test under which the shared-error excess and the separate-versus-joint failure are the same one-dimensional fibre, and a 39-query count-splitting bound that would tighten 73. The reconstructions and new identities are hand-derived and conjectural until independently proved.

## Scientific question and motivation

The root asks for a construction or verification method that addresses open limits in the EvalMath working conventions, with finite checkable subclaims kept apart from conjectures. The concrete setting is feedback-channel leakage. An evaluated model is scored by a noisy judge, and the only feedback is a score. Three questions follow.

1. How far can a judged score move away from the clean score when judge errors are correlated with model errors, with the judge's marginal error rate held fixed?
2. When category-level results are disclosed separately (by row and by column), what about the joint table remains hidden, and which statistics are thereby unidentifiable?
3. How many score-only queries does it take to locate the failing items?

A judged score at the 'noise ceiling' is often read as a sign of memorization or leakage. The fixture shows that shared error alone can produce it.

## Relationship to existing literature

The ingredients are standard, and I claim no novelty for them.

- Frechet-Hoeffding bounds give the range of a joint probability with fixed marginals.
- Contingency tables with fixed margins on a bipartite support form a fibre whose dimension is the cycle rank E - V + C; this is the setting of transportation polytopes and of Markov-basis methods for tables.
- Correcting an observed rate through a 2x2 misclassification channel by inverting it is the Rogan-Gladen style estimator, and the noisy-label literature uses the same transition-matrix view.
- Adaptive group testing by binary splitting, and the stronger additive-query (coin-weighing, quantitative group testing) model, are classical.
- Leaderboard overfitting through adaptive score queries is studied in adaptive data analysis.

What is new here is the packaging: reading the judge-versus-model table as a table on K(2,2), so that 'shared judge error' and 'separate disclosure does not equal joint disclosure' are one phenomenon, and turning that into a finite cycle-pairing test. I have not seen the EvalMath repository beyond the packet's one-line summary, so I make no claim about how this relates to its internal statements.

## Definitions and assumptions

- a: clean accuracy (fixture 4/5).
- eta: marginal judge error probability (fixture 1/10).
- eps1: judge error probability on wrong answers (fixture 1/2).
- eps0: judge error probability on correct answers, defined by eta = a*eps0 + (1-a)*eps1.
- Feasible: eps0 and eps1 both lie in [0,1].
- Judged (observed) accuracy: J = a(1-eps0) + (1-a)eps1.
- Independent-judge baseline: I = a(1-eta) + (1-a)eta.
- Shared-error excess: X = J - I.
- w = (1-a)eps1, the probability that the model is wrong and the judge errs.
- Category graph G: finite bipartite graph with E edges, V vertices, C components. beta1 = E - V + C.
- Margin map M: sends an edge-weighted table x to its vertex sums.
- N items, k failures (fixture 50, 12).

Assumptions that are inferred, not stated by the verifier:

- A1: noise ceiling = 1 - eta.
- A2: a score-only query returns the exact number of failures in a chosen subset, and k is known.
- A3: 'separate equals joint' means M is injective on tables supported on G.
- A4: num_failures feeds only the L2 bounds.

## Main mathematical arguments

All arguments are elementary and exact. Their status is 'hand-derived, pending independent proof' unless marked verified.

**P1 (forced eps0).** eps0 = (eta - (1-a)eps1)/a. Fixture: (1/10 - 1/10)/(4/5) = 0. Verified on the fixture.

**P2 (excess identity).** J = a - a*eps0 + (1-a)eps1 and I = a + (1-2a)eta. Substituting eta gives X = 2a(1-a)(eps1 - eps0). Fixture: 2*(4/5)*(1/5)*(1/2) = 4/25. The value is verified; the general identity is not.

**P3 (Frechet interval).** J = a - eta + 2w with max(0, eta - a) <= w <= min(eta, 1-a). Hence |a - eta| <= J <= 1 - |1 - a - eta|. Fixture: [7/10, 9/10], and the fixture has w = 1/10, the maximum. So 4/25 is the largest excess the marginals permit.

**P4 (ceiling gap).** J - (1 - eta) = (1-a)(2*eps1 - 1). Under A1 the ceiling is reached iff eps1 = 1/2 or a = 1. A feasible judge with eps1 > 1/2 exceeds it; this requires eta > (1-a)/2. Example: a = 4/5, eta = 1/5, eps1 = 3/4 gives eps0 = 1/16, J = 9/10 > 4/5.

**P5 (cycle-space fibre and the cycle-pairing test).** For bipartite G, negating the rows of M on one side yields a signed incidence matrix, so rank M = V - C and dim ker M = beta1. Each fundamental cycle is even, so it carries an alternating +1/-1 vector, and these vectors span ker M. A linear statistic f is constant on every fibre of M iff f is orthogonal to ker M, that is, iff its alternating sum on each fundamental cycle is 0.

For K(2,2) with r0 = model correct, r1 = model wrong, c0 = judge right, c1 = judge errs:

| cell | fixture | independent | difference |
|---|---|---|---|
| r0c0 | 4/5 | 18/25 | +2/25 |
| r0c1 | 0 | 2/25 | -2/25 |
| r1c0 | 1/10 | 9/50 | -2/25 |
| r1c1 | 1/10 | 1/50 | +2/25 |

Both tables have row sums (4/5, 1/5) and column sums (9/10, 1/10). The difference is t*z with z = (+1, -1, -1, +1) and t = 2/25. Judged accuracy is f = r0c0 + r1c1, and f paired with z is 2, so X = 2t = 4/25. The non-negative part of the fibre is the segment t in [-1/50, 2/25], which gives J in [7/10, 9/10] and recovers P3.

**P6 (query bounds).**
- Lower: an adaptive strategy with at most k+1 = 13 outcomes per query distinguishes at most 13^q sets. Since 13^9 = 10604499373 < C(50,12) = 121399651100 <= 13^10 = 137858491849, q >= 10.
- Upper (reconstruction of the verifier's value): k*ceil(log2 N) + 1 = 12*6 + 1 = 73.
- Upper (new, under A2): split the item set in balanced halves recursively. A node whose count is 0 or equals its size needs no query. A mixed node needs one query on its left child; the right child's count follows by subtraction. Mixed nodes on one level are disjoint and each contains a failure, so there are at most min(number of nodes, k) of them. Node counts per level are 1, 2, 4, 8, 16, 32, and only the first six levels have nodes of size at least 2. Total: 1+2+4+8+12+12 = 39 queries, or 40 if k is unknown.

## Experimental methods and controls

- Round 1 froze a primary prediction (9/10) with confidence 0.3, and five competing hypotheses with explicit falsifiers, before any observation.
- The observation was generated by an independent exact-rational adapter (local CPU, isolated), which checked applicability conditions: exact rational rates, judge marginal feasibility, finite bipartite category graph. No violations were reported.
- Scoring was exact rational equality.
- Authority separation: the model's assessment is a non-authoritative candidate; the verifier is the authority for fixture values.
- Controls planned for Round 2: fixtures that break the coincidence a + 2*eta = 1, an interior fixture, an infeasible fixture, a fixture exceeding 1 - eta, a forest, a disconnected forest, K(2,3), and two new (N, k) pairs. Each has a frozen prediction and a named alternate.

## Findings

Verified on the fixture (verifier_status = verified_exact_finite):

| quantity | verifier value | Round 1 prediction |
|---|---|---|
| judged accuracy | 9/10 | 9/10 (primary, matched) |
| eps0 | 0 | 0 (matched) |
| feasible | true | not stated |
| independent-judge accuracy | 37/50 | listed as rival H2, not as baseline |
| shared-error excess | 4/25 | not predicted |
| noise ceiling | 9/10 | not predicted |
| reaches ceiling without memorization | true | not predicted |
| cycle-space beta1 | 1 | 1 (matched) |
| separate equals joint | false | not predicted in this form |
| score-only lower bound | 10 | not predicted |
| group-testing upper bound | 73 | not predicted |

Derived in this note and not independently verified: P2 to P6 in general form; the fixture's extremality; the 39-query bound.

The main correction to Round 1 is conceptual. 9/10 and 37/50 are not competing readings of the fixture. They are the correlated and independent ends of one comparison, and their gap is what the leakage module measures.

## Counterexamples and limitations

- Counterexample to 'score at the ceiling implies memorization': the fixture's model has clean accuracy 4/5, yet its judged accuracy equals 1 - eta = 9/10 purely because the judge errs only on wrong answers. This is verifier-confirmed.
- Counterexample to '1 - eta is a ceiling' (hand-derived): a = 4/5, eta = 1/5, eps1 = 3/4 is feasible and gives J = 9/10 > 4/5.
- Counterexample to 'margins determine the joint' on K(2,2): the two tables in P5 share all margins and differ in every cell.
- The fixture is doubly degenerate (eps0 = 0, and a + 2*eta = 1), so several definitions coincide on it. The match of one rational does not confirm the reconstructed definitions.
- Assumptions A1 to A4 are inferences from outputs. If A2 is wrong, the 39-query bound may not apply.
- Round 1 secondaries not addressed by the receipt remain unverified: leak fraction 1/4, matroid rank 3, channel determinant 1/2, effective sample size 200/9, likelihood ratio 2^126/3^76.
- The packet's modules adaptive_disclosure and dynamic_filtration_validity were not exercised.
- There is no Lean receipt. The candidate Lean statements have not been compiled.

## Open questions

1. Which ceiling does the verifier use, 1 - eta or the Frechet maximum 1 - |1 - a - eta|?
2. Is 'separate equals joint' equivalent to beta1 = 0 for every finite bipartite graph, including disconnected ones?
3. What is the exact adaptive count-query optimum for N = 50, k = 12, within [10, 39]?
4. How do the query bounds change when each score passes through the judge channel with determinant 1 - eps0 - eps1?
5. Can the identities P2 and P4 and the rank statement in P5 be kernel-checked in Lean?
6. Does the cycle-pairing test extend to sequences of disclosures, giving a criterion for dynamic filtration validity?

## Reproducibility instructions

1. Use exact rational arithmetic throughout (for example Python's fractions.Fraction); no floating point.
2. Inputs: a = 4/5, eta = 1/10, eps1 = 1/2, N = 50, k = 12, edges r0c0, r0c1, r1c0, r1c1.
3. Compute eps0 = (eta - (1-a)*eps1)/a and check it is 0 and lies in [0,1].
4. Compute J = a*(1-eps0) + (1-a)*eps1 = 9/10, I = a*(1-eta) + (1-a)*eta = 37/50, X = J - I = 4/25, and check X = 2*a*(1-a)*(eps1-eps0).
5. Check 1 - eta = 9/10 and J - (1-eta) = (1-a)*(2*eps1-1) = 0.
6. Build the two 2x2 tables in P5, confirm equal margins, and confirm their difference is (2/25)*(+1,-1,-1,+1).
7. Compute beta1 = E - V + C = 4 - 4 + 1 = 1.
8. Compute C(50,12) = 121399651100, 13^9 = 10604499373, 13^10 = 137858491849, and confirm the sandwich; compute 12*ceil(log2 50) + 1 = 73.
9. For the 39-query bound, enumerate the balanced splitting tree of 50 items (level sizes 50; 25, 25; 13, 12, 13, 12; ...) and sum min(nodes, 12) over the six levels with nodes of size at least 2.
10. Compare with the receipt: episode DG2-034, receipt_sha256 a0e72e228b1122fc83fd7334396d15a47669427c5ac1b76655ad6a7297966a20, observation_sha256 8100267422055be6f0d82ec2797e1b6da024c7cc883b15b9c84dc50c3583eb43, packet_sha256 c8c4a0c15d182953899250e97035009447d42fabf5c7b4b18ecf181c6c3ac1f4.
11. For Round 2, run the nine fixtures listed in the proposed action and compare each field with its frozen prediction by exact equality.
