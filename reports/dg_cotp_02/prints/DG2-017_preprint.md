# DG2-017: Characterizing multi-gain laws where threshold gating strictly beats naive hill-climbing

- **Campaign**: `DG-COTP-02` | **Faculty**: `6. Learning theory, data curricula and adaptive computation`
- **Difficulty**: `L3` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

EvalMath multigen v0.6 proved naive acceptance dominates gating for single-step positive gain laws {0, g} but fails for two-value laws {0, 1, 3}. Derive a clean sufficient condition on two-gain curricula under which a DataGoblin hill-climb gate improves limiting true capability, and test on an exact finite Markov chain.

## Scientific question and motivation

EvalMath multigen v0.6 proved naive acceptance dominates gating for single-step positive gain laws {0, g} but fails for two-value laws {0, 1, 3}. Derive a clean sufficient condition on two-gain curricula under which a DataGoblin hill-climb gate improves limiting true capability, and test on an exact finite Markov chain.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `EvalMath@7c9214f128f8:paper/evaluation_feedback_multigen.md` (SHA-256 `ea11d41c08a6e75a...`) — The selection gap across generations, exactly
- `DataGoblin@cce1e070fad5:docs/ldt_gate_first_replication_v14.md` (SHA-256 `c7ec719ebdb817d9...`) — Gate-first exact-array LDT replication v14

## Definitions and assumptions

Scope and provenance. The two anchors (EvalMath paper/evaluation_feedback_multigen.md and DataGoblin docs/ldt_gate_first_replication_v14.md) are identified in the packet by commit and hash only; their text is not in the packet. I therefore take the question's summary as a premise (naive acceptance dominates gating for single-gain laws {0,g}; this fails for {0,1,3}) and do not claim to reproduce the anchors' own definitions. Everything below is my own formalization. No code was run; all numbers are hand-derived exact rationals and no verification result is reported.

Model M (acceptance with commit cost). Generations t=1,2,... . In a search generation, k iid candidates are drawn with true gain from a law pi on {0,a,b}, 0<a<b, with masses (pi_0, pi_a, pi_b). Evaluation is exact (noise-free, matching 'exact-array'), and the best candidate is presented. Its gain law is q_b = 1-(1-pi_b)^k, q_0 = pi_0^k, q_a = (1-pi_b)^k - pi_0^k. A threshold policy accepts iff the presented gain is >= tau. Naive hill-climb means any strict improvement, tau in (0,a]. Gate means tau in (a,b]. Each acceptance locks the pipeline for c >= 0 further generations (re-baselining, retraining, curriculum advance), during which nothing is proposed. True capability X_t is the sum of accepted gains. 'Limiting true capability' is formalized as the almost-sure limit L = lim X_t / t, which is the stationary reward rate of a finite Markov chain on phases {S, I_1..I_c}.

Assumptions to flag. (i) The commit cost c is my proposed mechanism for why two-gain laws differ from single-gain laws; the anchor may use a different one, such as evaluation-feedback inflation (see H4). (ii) The fixture (7 weighted atoms, 3 events, 3 transcript classes, best_of_k=4, revocable_roots=4) is read as a weighted finite probability space, with transcript_labels as the partition an adaptive selector can condition on. (iii) Using the fixture to instantiate the chain (label masses as gain law, k=best_of_k, c=revocable_roots) is my own choice for reproducibility, not something the packet states.

## Main mathematical arguments

A. Exact chain and rate formula (proved in M).
Phase chain: S -> S with probability 1-q, S -> I_1 with probability q, I_j -> I_{j+1}, I_c -> S. Here q is the per-search-generation acceptance probability; for c=0 the chain is the single state S. The chain is finite and irreducible, with stationary law p(S) = 1/(1+c*q) and p(I_j) = q/(1+c*q). Reward is earned only in S, with mean m = E[G*1{accept}]. By the ergodic theorem for finite irreducible chains (Cesaro averages, so periodicity is harmless), almost surely
  L = lim X_t/t = m / (1 + c*q).
This holds for any stationary acceptance rule A that depends only on current-generation observations: L = E[G*A] / (1 + c*E[A]).

B. Two-gain theorem (proved in M).
Naive (accept a and b): L_naive = (a*q_a + b*q_b) / (1 + c*(q_a+q_b)).
Gate (accept b only): L_gate = b*q_b / (1 + c*q_b).
Put both over D = (1+c*q_b)*(1+c*(q_a+q_b)) > 0. The numerator of L_gate - L_naive is
  b*q_b*(1+c*q_a+c*q_b) - (a*q_a+b*q_b)*(1+c*q_b) = q_a*[c*q_b*(b-a) - a].
Hence L_gate - L_naive = q_a*[c*q_b*(b-a) - a] / D.
Theorem. If q_a > 0, the gate strictly improves limiting true capability iff c*q_b*(b-a) > a, equivalently b/a > 1 + 1/(c*q_b), equivalently a < c*L_gate. In words: reject the small gain exactly when it is worth less than the c generations of gated progress it costs. There is a tie iff equality holds.
Since q_b >= pi_b, a k-free sufficient condition is c*pi_b*(b-a) > a.
Randomized rules. Accepting a with probability rho gives a linear-fractional L(rho) whose derivative has the sign of -[c*q_b*(b-a) - a]. So the optimum over rho in [0,1] is at an endpoint and the same inequality decides it.

C. Corollaries (proved in M).
(1) Single-gain law {0,g}: every tau in (0,g] gives the same policy and tau > g gives rate 0, so no gate strictly beats naive. This reproduces the premise.
(2) c = 0: the numerator is -a*q_a < 0, so naive strictly dominates for every two-gain law. A gating advantage needs an opportunity cost of acceptance.
(3) Law {0,1,3}: the gate wins iff c*q_b > 1/2.
(4) Accept-everything (tau <= 0) has rate (a*q_a+b*q_b)/(1+c), which is at most L_naive.
(5) Budget limit: with B acceptance slots and unlimited time, total capability is B*b (gate) vs B*(a*q_a+b*q_b)/(q_a+q_b) (naive). This is the c -> infinity regime, where the gate wins whenever q_a > 0.

D. Exact chain predictions (hand-derived, unverified).
D1. Sign-flip sweep: law (1/2,1/4,1/4) on {0,1,3}, k=1. L_naive = 2/(2+c), L_gate = 3/(4+c).
  c=0: 1 vs 3/4 (naive). c=1: 2/3 vs 3/5 (naive). c=2: 1/2 vs 1/2 (exact tie, since c*q_b = 1/2). c=3: 2/5 vs 3/7 (gate).
D2. Fixture-mapped instance (my mapping): pi = (11/29, 9/29, 9/29) from transcript-class masses, gains (0,1,3), k=4, c=4. With 29^4 = 707281:
  q_b = 547281/707281, q_a = 145359/707281, q_0 = 14641/707281.
  Criterion: c*q_b*(b-a) = 4378248/707281, about 6.19 > 1, so the gate wins.
  L_naive = 1787202/3477841, about 0.51388. L_gate = 1641843/2896405, about 0.56686.
  Difference = 145359*3670967 / (2896405*3477841) = 533608092153/10073236061605, about 0.05297.

E. Fixture selection-risk quantities (exact arithmetic under my definitions).
Weights sum to 29. Event masses: E0 = 17, E1 = 23, E2 = 12. Transcript classes: T0 = atoms {0,3,6} (mass 11), T1 = {1,4} (mass 9), T2 = {2,5} (mass 9).
Joint masses (event x class): E0: (11, 6, 0). E1: (9, 9, 5). E2: (5, 3, 4).
Static (best fixed event): max P(E_i) = 23/29 (E1).
Adaptive (best event per transcript class): (11 + 9 + 5)/29 = 25/29.
Selection gap = 25/29 - 23/29 = 2/29. All of it comes from class T0, where the ranking flips (E0 has 11, E1 has 9). This is the static analogue of the theorem: conditioning or gating adds value exactly where the conditional ranking differs from the global one.
Secondary: best-of-4 iid hit probability for E1 is 1 - (6/29)^4 = 705985/707281. The union of the three events has mass 29/29.

F. Status.
Proved: A, B, C, as statements about model M. Exact arithmetic not independently executed: D, E. Conjectural: (i) that M's commit cost is the mechanism behind the anchor's {0,1,3} counterexample; (ii) that the verifier's 'selection risk' matches my adaptive-minus-static definition; (iii) noisy-evaluation extensions. The general formula L = E[G*A]/(1+c*E[A]) still holds under noise, but no clean threshold condition is claimed there. One untested implication: with noise and c > 0, naive pays c for zero-gain false accepts, so a gate could win even for single-gain laws. That would restrict the premise to exact evaluation or c = 0.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

1. Freeze. The predictions above are fixed before any verifier output is seen. No values are revised afterwards; mismatches are reported as mismatches.
2. Fixture check (confirmatory for H2). From weights, events and transcript_labels, compute in exact rationals: event masses, the 3x3 joint mass table, the static maximum, the per-class adaptive sum and their difference. Compare with 23/29, 25/29, 2/29. Record which operational definition of 'selection risk' the verifier uses. If it differs (for example best-of-k inflation, or a continuation or revocation quantity involving revocable_roots), log a definitional mismatch rather than reinterpreting the frozen prediction.
3. Exact Markov chain (confirmatory for H1; tests H3 and H5). For each instance in D1, D2 and the single-gain control, build the phase chain {S, I_1..I_c} for the naive and gate policies. Solve pi*P = pi with exact rational linear algebra and compute rate = pi(S)*E[G*1{accept}]. Check (a) agreement with the closed forms, (b) agreement of sign(L_gate - L_naive) with sign(c*q_b*(b-a) - a), (c) the exact tie at c=2 in D1.
4. Controls. c=0 must favor naive for every two-gain law tested. The single-gain law must show no strict gate advantage at any c. The accept-everything policy must never exceed naive.
5. Mechanism discrimination (H4, exploratory). Inspect the pinned anchor text at the stated commits to determine whether its {0,1,3} counterexample has an acceptance cost or budget, or relies on evaluation feedback at zero cost. If the latter, report that the M condition is a valid sufficient condition in M but not a characterization of the anchor's phenomenon, and formalize the feedback chain as the next root.
6. Exploratory only, not part of the frozen claim. Add symmetric evaluation noise with finite support and use L = E[G*A]/(1+c*E[A]) to map where the gate wins, including whether single-gain laws flip when c > 0.
7. Decision rules. H1 stands if every sign and the tie match exactly; one exact counterexample rejects it. H3 is rejected by the c=3 instance if it verifies. H5 is rejected by the c=1 instance if it verifies. The primary prediction is scored by exact equality with 2/29.
8. Reporting. Publish all rationals, the definition used by the verifier, and any discrepancy, including failed predictions.

## Findings

- `evalmath_selection_risk` -> status `verified_exact_finite`, observed `25/29`, prediction_match=`False` (receipt `168fde418f067437...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-017
```

### Minimal follow-up research tickets

- **T-DG2-017-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-017
```
