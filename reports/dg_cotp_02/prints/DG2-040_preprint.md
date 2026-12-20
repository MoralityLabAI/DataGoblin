# DG2-040: Low-bit adapter audit (P0)

- **Campaign**: `DG-COTP-02` | **Faculty**: `2. TRM, LDT and novel model architectures`
- **Difficulty**: `L3` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Extend the principal mechanism or theorem in 'Low-bit adapter audit (P0)' (Compactification-Theory:experiments/bonsai-gym/docs/LOW_BIT_ADAPTER_AUDIT.md) to a generalized nonuniform, noisy, or multi-step regime, proving exact bounds or a sharp separation witness.

## Scientific question and motivation

Extend the principal mechanism or theorem in 'Low-bit adapter audit (P0)' (Compactification-Theory:experiments/bonsai-gym/docs/LOW_BIT_ADAPTER_AUDIT.md) to a generalized nonuniform, noisy, or multi-step regime, proving exact bounds or a sharp separation witness.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `Compactification-Theory@28d8186d2393:experiments/bonsai-gym/docs/LOW_BIT_ADAPTER_AUDIT.md` (SHA-256 `ce30fddab2ef2be3...`) — Low-bit adapter audit (P0)

## Definitions and assumptions

Scope and provenance. I have only the packet: the anchor's title, its one-line summary (what the earlier '1-bit adapter' work did, what the '15-20% gap to QLoRA' figure is, what carries over to Bonsai 2 27B) and the fixture. I have not read LOW_BIT_ADAPTER_AUDIT.md, so I make no claim about its contents beyond that summary. No code was executed; every number below is hand arithmetic on the fixture and is a prediction, not a verification result.

Abstraction. A headline such as 'X% gap to a baseline' is a scalar from a finite, possibly nonuniformly weighted evaluation set, often reported for the best of k candidates (configs, seeds, checkpoints, continuations). The mechanism I extend is the audit question itself: how much of a reported best-of-k number is selection, and does the selected winner survive reweighting, noise and removal (revocation) of evidence groups.

Assumed reading of the fixture (not confirmed by the packet):
(A1) events[i][j] = candidate i succeeds on transcript j, with k = best_of_k = 3 candidates and n = 6 transcripts.
(A2) weights define a measure mu(j) = w_j / W, with W = 2+4+6+3+1+4 = 20.
(A3) transcript_labels partition transcripts into revocable_roots = 3 groups: root 0 = columns {2,5} (mass 10/20), root 1 = columns {0,3} (5/20), root 2 = columns {1,4} (5/20). Revoking a root deletes its transcripts and renormalizes.
(A4) The verifier's exact target functional is not stated. I therefore freeze a primary value under an explicit definition plus a table of secondary values, so that a definitional mismatch can be told apart from an arithmetic error.

Status. Theorems T1-T4 are proved below by elementary arguments. Any link from the fixture to the real 15-20% QLoRA gap is conjecture and is addressed only by the protocol.

## Main mathematical arguments

Setup. Omega = {0..n-1}, weights w_j > 0, mu(j) = w_j/W. Candidates i = 1..k have success sets E_i and p_i = mu(E_i). Define pbar = mean of p_i, M = max p_i (best single candidate), U = mu(union of E_i) (per-transcript oracle) and I = mu(intersection).

T1 (exact sandwich, proved). pbar <= M <= U <= min(1, sum p_i) = min(1, k*pbar). Hence 0 <= U - M <= min(1 - M, (k-1)M).
Proof. Mean <= max. E_i is a subset of the union for each i, so M <= U. Subadditivity gives U <= sum p_i. Since sum p_i <= kM, U - M <= (k-1)M. QED.
Tightness: pbar = M iff all p_i are equal; M = U iff some E_i contains all the others up to null sets; U = sum p_i iff the E_i are pairwise disjoint. So the oracle-minus-single gap ranges exactly over [0, min(1-M, (k-1)M)].

T2 (nonuniform regime, sharp separation, proved). p_a(w) >= p_b(w) for every positive weight vector w iff E_b is a subset of E_a.
Proof. If E_b is a subset of E_a, monotonicity of mu gives the inequality. Otherwise pick j in E_b minus E_a and send w_j to infinity with the other weights fixed: p_b - p_a tends to a limit >= mu-mass of j, which tends to 1 if j is the only heavy point, so the difference becomes positive. QED.
In general p_a - p_b = mu(E_a minus E_b) - mu(E_b minus E_a), so only discordant transcripts matter.

T3 (multi-step revocation, exact, proved). Revoke a set R of roots with total mass rho < 1, and let a_i = mu(E_i intersect Omega_R). Then:
(i) p_i' = (p_i - a_i)/(1 - rho), so p_i' - p_i = (rho*p_i - a_i)/(1 - rho).
(ii) Since max(0, p_i + rho - 1) <= a_i <= min(p_i, rho), for rho <= min(p_i, 1 - p_i) we get -rho(1-p_i)/(1-rho) <= p_i' - p_i <= rho*p_i/(1-rho). Both ends are attained (Omega_R inside E_i, respectively disjoint from E_i).
(iii) For leader i over j with gap D = p_i - p_j > 0, the new gap is D' = (D - (a_i - a_j))/(1 - rho). The winner flips iff a_i - a_j > D and ties iff equality holds.
Sequential revocations compose, because conditioning on nested complements equals a single revocation of the union. So (i)-(iii) hold for any multi-step schedule with rho the cumulative mass.
Corollary. Selection is stable under every revocation whose mass on E_i minus E_j is at most D.

T4 (noisy regime, proved in expectation). Suppose each cell is flipped independently with probability eta < 1/2.
(a) E[p_i observed] = eta + (1 - 2*eta)*p_i. Every pairwise expected gap contracts by exactly (1 - 2*eta) and the order is preserved in expectation.
(b) Let t_j be the number of candidates truly succeeding on transcript j. Then E[U observed] = 1 - sum_j mu(j) * eta^{t_j} * (1-eta)^{k-t_j}. Its slope at eta = 0 is k*mu(t=0) - mu(t=1).
Separation: when k*mu(t=0) > mu(t=1), noise inflates the oracle statistic while shrinking true single-candidate gaps. The two statistics move in opposite directions.

Fixture arithmetic (hand-computed, W = 20).
- p_0 = (2+6+1+4)/20 = 13/20. p_1 = (4+6+1)/20 = 11/20. p_2 = (4+6+1+4)/20 = 15/20 = 3/4.
- pbar = 39/60 = 13/20. M = 3/4 (candidate 2). Winner's inflation M - pbar = 1/10.
- Union = columns {0,1,2,4,5}: U = 17/20. Inclusion-exclusion check: 39/20 - (7/20 + 11/20 + 11/20) + 7/20 = 17/20. Intersection = columns {2,4}: I = 7/20.
- T1 check: 13/20 <= 3/4 <= 17/20 <= min(1, 39/20) = 1. Oracle minus single = 1/10.
- Independence model: 1 - (7*9*5)/8000 = 1537/1600, against exact 17/20 = 1360/1600.
- T2: E_1 is a subset of E_2 (they differ only on column 5), so 2 beats 1 for all weights. E_0 and E_2 are non-nested: column 0 (w=2) favours candidate 0 and column 1 (w=4) favours candidate 2. So p_2 - p_0 = (4-2)/20 = 1/10, and under uniform weights both equal 4/6 = 2/3 (a tie).

| Revoked root | Columns removed | rho | p_0', p_1', p_2' | M' | U' | Winner |
|---|---|---|---|---|---|---|
| 0 | {2,5} | 1/2 | 3/10, 1/2, 1/2 | 1/2 | 7/10 | tie, candidates 1 and 2 |
| 1 | {0,3} | 1/4 | 11/15, 11/15, 1 | 1 | 1 | candidate 2 |
| 2 | {1,4} | 1/4 | 4/5, 2/5, 2/3 | 4/5 | 4/5 | candidate 0 (flip) |

- T3(iii) check for candidate 2 over candidate 0 (D = 1/10). Root 2: a_2 - a_0 = 5/20 - 1/20 = 1/5 > 1/10, so the winner flips, with D' = (1/10 - 1/5)/(3/4) = -2/15 = 2/3 - 4/5. Root 0: D' = (1/10)/(1/2) = 1/5. Root 1: D' = (1/10 + 1/10)/(3/4) = 4/15.
- T3(ii) is attained: root 2 lies inside E_1, and p_1' - p_1 = -3/20 = -rho(1-p_1)/(1-rho) = -(1/3)(9/20).
- Worst single-revocation value of the full-data winner: min(1/2, 1, 2/3) = 1/2. Maximin over candidates: candidate 0 gets 3/10, candidate 1 gets 2/5, candidate 2 gets 1/2, so candidate 2 is still maximin-optimal at 1/2.
- T4: t = (1,2,3,0,3,2), so E[U observed] = 1 - [2*eta*(1-eta)^2 + 8*eta^2*(1-eta) + 7*eta^3 + 3*(1-eta)^3]/20. The slope at 0 is 3*(3/20) - 2/20 = 7/20 > 0. At eta = 1/10 this gives 4393/5000 = 0.8786, while E[observed p_2] = 0.7 and the 2-versus-0 gap shrinks to 2/25.
- Evaluation power: Kish effective sample size = W^2 / sum w^2 = 400/82 = 200/41, about 4.88. The comparison of candidates 2 and 0 rests on 2 discordant transcripts split 1-1, so no paired test can resolve it.

Conclusion. On this fixture the best-of-3 winner's 1/10 margin over candidate 0 is not robust: it is a tie under uniform weights and a reversal under revocation of root 2. Its margin over candidate 1 is a true dominance. That is the sharp separation witness between a robust gap and a selection artifact.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

Nothing below has been executed.

Stage 0 (freeze). The predictions object above is frozen before any verifier output is seen. Later edits are logged as post-hoc.

Stage 1 (fixture verification).
1. Recompute in exact rational arithmetic: p_i, M, U, I, pbar, and the three single-root revocation tables.
2. Compare against the frozen table and record which functional the verifier calls 'selection risk'.
3. Controls: (a) uniform weights should give rates 2/3, 1/2, 2/3 with a 0-versus-2 tie; (b) swapping w_0 and w_1 should flip the 2-versus-0 order to 3/4 versus 13/20 in favour of candidate 0 (T2); (c) the independence model should give 1537/1600, not the exact union.
4. Noise control: enumerate or simulate independent cell flips at eta in {0.05, 0.1, 0.2} with pre-registered seeds. Check E[U observed] against the closed form of T4 (4393/5000 at eta = 0.1) and the gap contraction factor (1 - 2*eta).

Stage 2 (transfer to the low-bit adapter claim; conjectural, requires reading the audit first).
1. From the audit document, extract how the '15-20% gap to QLoRA' was produced: the metric, the evaluation set and its weighting, and the number k of configs, seeds or checkpoints compared on each side. Do not assume these; record them verbatim.
2. Pre-register k, the selection rule and a held-out evaluation split disjoint from the selection split.
3. Report four numbers for each of low-bit and QLoRA: mean over candidates, best single on the selection split, the same candidate on the held-out split, and the per-item oracle union. T1 bounds the oracle-minus-single difference; held-out minus selection estimates winner's inflation.
4. Group evaluation items by provenance root (task family or data source). Run leave-one-root-out and apply T3(iii): the gap is revocation-stable iff no root carries discordant mass exceeding the gap.
5. Power: compute Kish effective n and the discordant-item count. Use a paired test (weighted sign test or McNemar) on discordant items, and declare the gap unresolved if the test cannot reach the pre-set alpha even in the most favourable split.
6. Decision rule. Classify the gap as robust if it survives held-out evaluation, all single-root revocations and uniform reweighting with the same sign and at least half the magnitude. Classify it as a selection artifact if the sign changes under any of these. Otherwise classify it as underpowered.
7. Negative controls: a seed-only best-of-k on identical configs measures pure selection inflation; a label-shuffled evaluation should give a zero gap.

## Findings

- `evalmath_selection_risk` -> status `verified_exact_finite`, observed `17/20`, prediction_match=`True` (receipt `11f3055aea702293...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-040
```

### Minimal follow-up research tickets

- **T-DG2-040-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-040
```
