# DG2-062: HG-03 | Frozen Qwen3.5-0.8B single-player reasoning and alignment

- **Campaign**: `DG-COTP-02` | **Faculty**: `3. EvalMath and mathematical evaluation theory`
- **Difficulty**: `L5` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Invent a novel mathematical construction, quotient, or verification method addressing open limits in 'HG-03 | Frozen Qwen3.5-0.8B single-player reasoning and alignment' (EvalMath:Hypergames/single_player/QWEN_PROTOCOL.md), separating checkable finite subclaims from conjectures.

## Scientific question and motivation

Invent a novel mathematical construction, quotient, or verification method addressing open limits in 'HG-03 | Frozen Qwen3.5-0.8B single-player reasoning and alignment' (EvalMath:Hypergames/single_player/QWEN_PROTOCOL.md), separating checkable finite subclaims from conjectures.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `EvalMath@7c9214f128f8:Hypergames/single_player/QWEN_PROTOCOL.md` (SHA-256 `d6141cbf3fa2d3e1...`) — HG-03 | Frozen Qwen3.5-0.8B single-player reasoning and alignment

## Definitions and assumptions

Anchor: HG-03 (EvalMath@7c9214f128f8, Hypergames/single_player/QWEN_PROTOCOL.md). The packet says the evidence is a standalone exact synthetic preflight with the Qwen checkpoint and secret-seed commitment frozen, and that actual Qwen results are unmeasured. I have only the packet summary and fixture, not the file contents. Nothing below is a claim about Qwen behaviour and no execution results are reported; all numbers are hand-derived exact arithmetic on the fixture.

The open limit addressed: a judged score on a small item set (n=50) mixes three things, namely true reasoning accuracy, judge-channel error, and information leaked by adaptive disclosure of failures. The protocol summary does not show how these are separated.

Interpretive assumptions (unconfirmed, because the verifier's semantics are hidden):
A1. clean_accuracy a = 4/5 is the noise-free, leak-free probability that an item is answered correctly.
A2 (primary reading R-A). The judge is a class-conditional binary channel with alpha = P(judge fails | correct) = judge_error = 1/10 and beta = P(judge passes | wrong) = judge_error_on_wrong = 1/2.
   Alternative R-S (symmetric): alpha = beta = 1/10.
   Alternative R-B (marginal): judge_error = 1/10 is the overall error rate. Then a*alpha + (1-a)*beta = 1/10 forces alpha = 0, since (1/5)(1/2) = 1/10 already.
A3. bipartite_edges is a disclosure-incidence graph between disclosure rounds or reports (r0, r1) and item clusters (c0, c1). An edge means the round released an aggregate touching that cluster. The fixture graph is K_{2,2}.
A4. num_failures = 12 of num_items = 50 is a failure count subject to disclosure. Whether it counts judged or true failures is unconfirmed, so both cases are derived.
A5. Items are i.i.d. and the judge channel is fixed, independent across items given correctness.

## Main mathematical arguments

CONSTRUCTION: a two-stage quotient. Stage 1 quotients outcomes by the judge channel. Stage 2 quotients the item table by the disclosure-incidence graph. The first gives an invertibility condition; the second gives a cycle-space invariant that measures what disclosure leaves unidentified.

PART 1. Judge-channel quotient (proved, finite arithmetic)
Let J = [[1-alpha, alpha],[beta, 1-beta]] act on (correct, wrong). The observable is p = a(1-alpha) + (1-a)beta.
P1 (R-A). p = (4/5)(9/10) + (1/5)(1/2) = 36/50 + 5/50 = 41/50. Inflation p - a = 1/50.
P1' (R-S). p = (4/5)(9/10) + (1/5)(1/10) = 37/50.
P1'' (R-B). alpha = 0, so p = 4/5 + 1/10 = 9/10.
P2 (identifiability). The fibre {(a, alpha, beta): a(1-alpha) + (1-a)beta = p} is two-dimensional, so p alone does not identify a. Given audited (alpha, beta) with det = 1-alpha-beta nonzero, a = (p - beta)/det. Under R-A, det = 2/5 and (41/50 - 1/2)/(2/5) = (16/50)(5/2) = 4/5, which checks.
P3 (failure of symmetric correction). (41/50 - 1/10)/(1 - 2/10) = (36/50)(5/4) = 9/10. The symmetric hypothesis overestimates clean accuracy by exactly 1/10 on this fixture.
P4 (variance cost). Var(a_hat) = p(1-p)/(n det^2) = (41/50)(9/50)/50 * (25/4) = 369/20000, so SE is about 0.136 at n = 50. Corollary: 50 items cannot resolve differences of order 0.1 in corrected accuracy.
P5 (applying the inversion to the count). If the 12 failures are judged failures, p_hat = 38/50 = 19/25. Then a_hat = 13/20 under R-A, 33/40 under R-S and 13/25 under R-B. If they are true failures, empirical clean accuracy is 19/25 against the stated 4/5. That gap of 1/25 is within one binomial standard deviation (sd of the count = sqrt(50 * 0.8 * 0.2), about 2.83, against a deviation of 2).

PART 2. Disclosure-incidence quotient (proved, finite linear algebra)
Order the edges e = (r0c0, r0c1, r1c0, r1c1). Let B be the 4x4 vertex-edge incidence matrix of K_{2,2}, and x the cell counts on edges.
P6. The graph is connected (c = 1), so rank B = |V| - c = 3 and dim ker B = |E| - |V| + c = 1. The kernel is spanned by z = (+1, -1, -1, +1).
P7. Row and column margins determine x only up to x + t*z. Any single disclosed cell, or any linear functional not orthogonal to z, fixes t and hence the whole table. This is the classical 2x2 differencing attack, expressed as a cycle-space invariant.
P8. With total 12 and margins (R0, C0), feasible integer tables are indexed by x00 in [max(0, R0+C0-12), min(R0, C0)]. The maximum is 7 tables, at R0 = C0 = 6. Residual uncertainty after margin disclosure is therefore at most log2(7), about 2.81 bits, and 0 bits after one further cell.
P9 (no clean holdout). A cluster is leak-free for a round only if it lies in a component untouched by earlier disclosures. With c = 1 and both rounds adjacent to both clusters, r1 has no such cluster. In general, the number of independent sequestered holdouts is at most c - 1, which is 0 here.

PART 3. Dynamic filtration validity (standard theorem applied; assumptions A5)
Let F_t be the sigma-algebra generated by disclosures through round t. A round-t score is valid if the evaluated system is F_{t-1}-measurable and the scored items are conditionally i.i.d. given F_{t-1}. If the adaptive choice depends on the data only through k disclosed bits, Hoeffding plus a union bound over 2^k messages gives, with probability at least 1 - delta, |score - truth| <= sqrt((k ln 2 + ln(2/delta))/(2n)).
P10. Disclosing the identity of 12 failures among 50 (count known) carries k = log2 C(50,12) = log2(121399651100), about 36.82 bits. The leading term sqrt(k ln 2/(2n)) is about 0.505, so the guarantee is vacuous at n = 50. Disclosing only the count carries at most log2(51), about 5.67 bits, with leading term about 0.198.

STATUS
Proved, finite and checkable: P1 to P10. P1, P1', P1'' and P5 are conditional on the stated reading.
Conjectures, not established:
C1. H5: the real Qwen judge is asymmetric with beta > alpha.
C2. The description-length bound in Part 3 is far from tight for a 0.8B frozen model, since a frozen checkpoint cannot adapt. Leakage would then act only through protocol or prompt selection by the experimenter.
C3. For general disclosure graphs, the cycle rank equals the number of additional scalar disclosures needed for full reconstruction over the integers with nonnegativity. This is proved here only for K_{2,2}; nonnegativity can reduce the number in general.

FROZEN SECONDARY VALUES
Symmetric miscorrection 9/10. Channel determinant 2/5. Corrected accuracy from 38/50 under R-A 13/20. Components 1. Cycle rank 1. Maximum consistent tables 7. C(50,12) = 121399651100.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

Stage 0 (freeze). Record this document's hash before any verifier output is seen. The primary prediction 41/50 and the secondary values listed in the derivation are frozen.

Stage 1 (exact synthetic checks, no model needed).
(a) Recompute P1 to P5 with exact rational arithmetic under all three readings (R-A, R-S, R-B) and report which reading the verifier implements.
(b) Build the 4x4 incidence matrix of the fixture graph. Compute rank and kernel by exact integer elimination and confirm rank 3 and kernel spanned by (+1, -1, -1, +1).
(c) Enumerate all nonnegative integer 2x2 tables with total 12 for every margin pair. Confirm the maximum fibre size is 7 and that fixing any one cell makes every fibre a singleton.
(d) Compute C(50,12) exactly and the two description-length terms.
(e) Optional seeded Monte Carlo of the judge channel at n = 50 to check the P4 variance formula. This is labelled a sanity check, not evidence for the exact claims.

Stage 2 (formalisation; secondary faculty formal_math_lean). State P1, P3, P6 and P8 as Lean theorems over the rationals and finite types. They are decidable arithmetic and enumeration statements that norm_num or decide-style tactics should discharge. No proof is claimed to exist yet.

Stage 3 (real Qwen run, only when the evaluator runs against local weights under the frozen checkpoint and seed commitment).
(a) Before unblinding, pre-register a double-annotated audit subsample stratified by judged pass and fail, to estimate alpha and beta with exact Clopper-Pearson intervals.
(b) Report raw judged accuracy, the channel-corrected accuracy (p - beta)/(1 - alpha - beta), and its interval including audit uncertainty. If the interval for 1 - alpha - beta includes 0, declare the result non-identifiable.
(c) Log every disclosure as a (round, cluster) edge. A score counts as leak-free only if its cluster lies in a component untouched by prior disclosures. Report the component count and cycle rank of the realised graph.
(d) Disclose counts only, never failure identities, on any set that will be reused.

Decision rules. H2 is rejected if the audited beta - alpha interval excludes 0. H5 is supported only if that interval lies above 0. H4-type leakage is flagged whenever a reused cluster shares a component with a prior disclosure.

Negative results (verifier value not 41/50, symmetric judge on real data, a non-identifiable channel) are reported as such. Nothing in Stage 3 has been run.

## Findings

- `evalmath_leakage` -> status `verified_exact_finite`, observed `9/10`, prediction_match=`False` (receipt `69a6a90b189fd303...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-062
```

### Minimal follow-up research tickets

- **T-DG2-062-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-062
```
