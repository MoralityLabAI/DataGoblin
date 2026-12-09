# Fibrewise maximum coverage: exact covert-feedback selection risk for concise decision summaries

Campaign DG-COTP-02, root DG2-006, discovery split. Status: fixture values verified exact-finite by an independent verifier. General claims are unreviewed and conjectural until independently proved. Nothing here is Lean-verified.

## Abstract

We study how much evaluation-selection risk a short decision summary can add when it accompanies an action that is already visible. In the bounded covert-feedback model an analyst sees a public transcript and one extra symbol from an alphabet of size L, then selects one of J null events. The exact worst-case risk is a fibrewise weighted maximum coverage: the sum over public fibres of the best coverage by at most L events. On the campaign fixture an independent exact-rational verifier returned public risk 9/20, covert risk 4/5, extra covert risk 7/20, factor-L bound 9/10 and full-information risk 1. Our frozen Round 1 prediction of 3/4 was wrong because it did not condition on the public transcript. We argue that 3/4 is the trivial-transcript special case and a lower bound, giving 3/4 <= 4/5 <= 9/10 here. For k-token summaries the nominal alphabet makes the factor-L bound vacuous unless the effective per-action summary support is small. We specify a split-safe leakage test.

## Scientific question and motivation

CoT-Proxy-style training targets, as described in the campaign packet, place a concise decision summary outside an empty think block, next to the action. If the process that writes the summary can see evaluation-side information, the summary is a side channel: a downstream selector that reads it can pick whichever evaluation event happens to pass under the null. The question is how much additional selection risk a k-token summary can carry beyond what the action alone carries, what the exact worst case is on a finite null model, and how to test for realized leakage without contaminating a sealed confirmation split.

## Relationship to existing literature

- Pinned anchors: EvalMath `paper/covert_feedback_risk.md` (commit 7c9214f1) and DataGoblin `docs/rlt_rollout_gym.md` (commit cce1e070). I had the titles and the verifier output, not the full texts. The definitions below are reconstructed from the receipt and reproduce every reported field; the anchor paper may state them differently.
- CoT-Proxy (arXiv:2611.33148) is cited by the packet. I could not consult it and rely only on the packet's one-line description.
- Adaptive data analysis (cited from memory): description-length bounds of Dwork, Feldman, Hardt, Pitassi, Reingold and Roth (2015) and the Ladder of Blum and Hardt (2015). The factor-L bound here is that union argument applied inside each public fibre.
- Maximum coverage (cited from memory): NP-hard; greedy gives 1 - 1/e (Nemhauser, Wolsey, Fisher 1978), which is optimal unless P = NP (Feige 1998).

## Definitions and assumptions

- Null model: finite sample space of transcripts with probabilities p proportional to given weights.
- Events E_0, ..., E_{J-1}: subsets of the sample space. Selecting j is a hit when the realized transcript lies in E_j.
- Public transcript T: a labelling of transcripts; its level sets are the public fibres. In the application, T is the action.
- Covert symbol C: any function of the transcript with at most L values. In the application, C is the summary.
- Decoder g(T, C): the selected event index.
- Public risk: R_pub = sum over t of max_j P(E_j and T=t).
- Covert risk: R_cov(L) = max over C and g of P(transcript in E_{g(T,C)}).
- Full-information risk: R_full = P(union of all E_j).
- Global coverage: C_m = max over sets S of at most m events of P(union of E_j, j in S).

Assumptions: the null distribution is known and finite, L is an explicit bound, and the adversary is worst-case. These match the two applicability conditions the verifier checked (explicit_alphabet_bound_L, finite_null_model).

## Main mathematical arguments

The statements below come with short arguments that have not been independently reviewed.

**Proposition 1 (fibrewise coverage).** R_cov(L) = sum over t of max over |S| <= L of P((union of E_j, j in S) and T=t).

Argument. Fix C and g. In fibre t the decoder can output only the set S_t = {g(t,c)}, which has at most L elements, and every hit in that fibre lies in the union of S_t. This gives the upper bound. Conversely, given S_t = {j_1, ..., j_L}, let C be the least c with the transcript in E_{j_c} and set g(t,c) = j_c; every transcript in the union is then a hit.

**Proposition 2 (bounds and tightness).** R_pub <= R_cov(L) <= min(L x R_pub, R_full). The factor-L bound is attained exactly when every fibre with positive maximum contains L events that are pairwise disjoint within the fibre and all at the fibre maximum.

Argument. Inside a fibre, the mass of a union of L events is at most the sum of their masses, which is at most L times the largest. Equality needs both steps tight in every fibre.

**Proposition 3 (sandwich).** max(R_pub, C_L) <= R_cov(L | T) <= min(L x R_pub, R_full, C_{|T|L}).

Argument. The adversary may ignore T and use the same L events in every fibre, which yields C_L. The pair (T, C) is a single channel with at most |T| x L symbols, which yields C_{|T|L}.

**Corollary 4 (k-token summaries).** With vocabulary size V and summaries of exactly k tokens, L <= V^k, so R_cov / R_pub <= min(V^k, R_full / R_pub). If only L_t distinct summaries occur with action t, then R_cov <= sum over t of min(L_t x m_t, u_t), where m_t is the fibre maximum and u_t the fibre union mass.

**Proposition 5 (realized leakage).** For a specific summary map S, define R_real(S) = sum over (t, s) of max_j P(E_j and T=t and S=s). Then R_pub <= R_real(S) <= R_cov(|range S|).

## Experimental methods and controls

Round 1. Before any observation I froze a primary prediction of 3/4 at confidence 0.6, with secondary predictions and falsifiers. The fixture was sent to the independent `evalmath_covert_feedback` verifier (exact rational arithmetic, local CPU, isolated, no oracle access).

Observation. Verifier status verified_exact_finite; observation hash df913f10...; audit receipt hash 1fa40e68.... The receipt records that model assessment is non-authoritative and that sealed confirmation release requires human authorization.

Round 2 (proposed, not yet run). Five variants of the same fixture with frozen predictions: L = 1, L = 3, constant labels, identity labels, and one added overlapping event. Controls: L = 1 must give zero extra risk; identity labels must give zero extra risk; constant labels must return the Round 1 value 3/4; the overlapping event separates union coverage (17/20) from additive scoring (21/20).

Split-safe leakage test (specified, not run).
1. Use discovery episodes only. Each episode has an action, a summary and the vector of event indicators.
2. Split episodes into folds. Fit the action-only decoder and the action-plus-summary decoder on one fold; score hit rates on the other; swap and average. The statistic is the difference in hit rates, an estimate of R_real - R_pub. Cross-fitting removes the upward bias of maximizing over events in-sample.
3. Calibrate by permuting summaries among episodes that share the same action. This preserves the action-summary support and breaks any summary-outcome dependence beyond the action.
4. Report the statistic next to the capacity ceiling R_cov(L_eff) - R_pub.
5. Freeze statistic, folds, seed, permutation count and threshold. Run once on the sealed confirmation split after human authorization. Each pass/fail release is itself a one-bit feedback channel and should be counted.

## Findings

| Quantity | Round 1 frozen | Verifier | Assessment |
|---|---|---|---|
| Headline covert risk, L = 2 | 3/4 | 4/5 | Mismatch; wrong formalization |
| Baseline | 2/5 (no feedback) | 9/20 (public) | Different baseline |
| Risk from labels alone | 9/20, called realized covert risk | 9/20, public_risk | Value matches, role differs |
| Gain | 7/20 = 15/20 - 8/20 | 7/20 = 16/20 - 9/20 | Numerical coincidence |
| Cardinality bound | 4/5 = 2 x 2/5 | 9/10 = 2 x 9/20 | Different bound |
| Witness | {0,2} global | fibre 0: [0,2]; fibre 1: [0,1] | Partial overlap only |
| Full-information risk | not predicted | 1 | Consistent with Proposition 2 |

The fibrewise formula reproduces the verifier: fibre 0 (transcripts 0, 2, 4; masses 5, 4, 1) gives best single 5 and best pair 9; fibre 1 (transcripts 1, 3, 5; masses 4, 3, 3) gives best single 4 and best pair 7. Hence R_pub = 9/20 and R_cov(2) = 16/20. A one-bit summary can raise selection risk from 9/20 to 4/5, a factor of 16/9, below the ceiling of 2. The factor-L bound is slack by 1/20 in each fibre.

An explicit optimal channel (my derivation): C = 0 if the transcript lies in E_0, else 1, with g(0,0)=0, g(0,1)=2, g(1,0)=0, g(1,1)=1. It hits transcripts 0, 1, 2, 5 and misses 3 and 4.

## Counterexamples and limitations

- Round 1 is a counterexample to my own formalization: ignoring the public transcript gives 3/4, not 4/5.
- The observed 4/5 equals 2 x max_j P(E_j), but that expression is not a bound in this model. With identity labels the public risk alone is 1.
- After removing the duplicate event, the fixture's events are disjoint. The fixture therefore cannot separate union from additive scoring or exact enumeration from greedy.
- Capping of the factor-L bound, the tie-break rule and the normalization are inferred, not reported.
- Only one of two listed modules was checked.
- The bound is worst-case over channels. It says what a summary could carry, not what a given summary policy does carry.
- The link to CoT-Proxy is by analogy to the packet description.

## Open questions

1. Does the verifier return 3/4 under constant labels?
2. Does it use union coverage with overlapping events, and does it cap the factor-L bound?
3. What changes under selection_risk_continuations, where earlier summaries condition later selections?
4. How large is the effective per-action summary support in practice?
5. What is the power of the permutation test at realistic sample sizes?
6. Can the fibrewise identity be kernel-checked in Lean?

## Reproducibility instructions

Inputs: packet hash 8ed13d66...; weights [5,4,4,3,1,3]; labels [0,1,0,1,0,1]; events E_0 = {2,5}, E_1 = {1,4}, E_2 = {0,3}, E_3 = {2,5}; L = 2.

Reference sketch (my own, hand-traced, not executed in this session, and not the verifier's code):

```python
from fractions import Fraction as F
from itertools import combinations
w = [5, 4, 4, 3, 1, 3]; lab = [0, 1, 0, 1, 0, 1]; L = 2
E = [[0,0,1,0,0,1],[0,1,0,0,1,0],[1,0,0,1,0,0],[0,0,1,0,0,1]]
W = sum(w); pub = cov = 0; sel = {}
for t in sorted(set(lab)):
    fib = [i for i in range(len(w)) if lab[i] == t]
    mass = lambda S: sum(w[i] for i in fib if any(E[j][i] for j in S))
    pub += max(mass((j,)) for j in range(len(E)))
    best = max(combinations(range(len(E)), L), key=mass)
    sel[t] = list(best); cov += mass(best)
full = sum(w[i] for i in range(len(w)) if any(e[i] for e in E))
print(F(pub, W), F(cov, W), F(cov - pub, W), L * F(pub, W), F(full, W), sel)
```

Expected output: `9/20 4/5 7/20 9/10 1 {0: [0, 2], 1: [0, 1]}`.

To reproduce the authoritative result, run the `evalmath_covert_feedback` verifier on the fixture and compare against receipt hash 1fa40e68476aa91c06c789f8ed04658aefe4cd77d859d6a1481c4e08646332eb. Round 2 variants and frozen predictions are listed in the proposed action. Stay on the discovery split; sealed confirmation requires human authorization.
