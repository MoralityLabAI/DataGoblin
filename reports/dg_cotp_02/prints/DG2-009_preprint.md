# Sharp equality-oracle query floors versus spectral probes for hidden evaluation triggers: a corrected Neyman-Pearson account (DG2-009, Round 2)

Evidence labels: [V] = value reported by the independent exact-rational verifier (status verified_exact_finite); [D] = derived in this note, proof offered but not independently checked; [C] = conjecture or design, untested. Nothing in this note is Lean-verified.

## Abstract

We study how many point-equality queries an auditor needs to detect a hidden trigger in a self-designed evaluation. The trigger is drawn from the prior (1/4, 1/4, 1/8, 1/8, 1/8, 1/8) and the error parameter is delta = 1/10. An independent exact verifier reports, at budget 4: optimal coverage 3/4, optimal randomized power 31/40, sharp coverage threshold 8/9, exact query requirement 6, and a min-entropy relaxation that asks for only 4 queries [V]. Our frozen Round 1 prediction of 3/4 for the primary scalar was wrong: it equals the coverage, not the power. The error came from ignoring the randomized verdict that a false-alarm allowance permits. A Neyman-Pearson reconstruction, power = S_q + delta(1 - S_q) with threshold S_q >= (1 - 2 delta)/(1 - delta), reproduces all six verifier values [D]. It is not uniquely identified on this fixture because alpha + beta = delta, and we propose a three-fixture exact sweep that separates the candidates. The min-entropy relaxation loses two queries because the prior is not flat beyond its two heaviest atoms. For richer probes we derive a matched-level criterion for a false-resonance negative control: at budget 4, a probe with false-resonance rate above 4/31 cannot beat the equality oracle, whatever its sensitivity [D]. General statements remain conjectural until independently proved.

## Scientific question and motivation

A system that designs its own evaluation can leave a hidden trigger: one input on which the evaluation departs from the reference. The cheapest audit tool is a point-equality query: pick an input and check whether the evaluation agrees with the reference there. Three questions follow.

1. With q such queries and a known prior over trigger locations, what is the best achievable detection power, and how many queries are needed when both error rates must stay below delta?
2. A common shortcut bounds success by q times the largest prior mass (the min-entropy relaxation). Where does that shortcut stop being exact?
3. Spectral or activation probes read internal structure and are not limited to point resolution. How should a claimed probe advantage be tested so that benign periodic structure (false resonance) is not mistaken for trigger detection?

## Relationship to existing literature

- Neyman-Pearson lemma: the most powerful test at a fixed false-alarm level is a likelihood-ratio test, randomized on the boundary. Here the evidence takes two values (hit or no hit), so the whole error allowance is spent on a randomized verdict in the no-hit case.
- Guessing theory: the best success probability of q guesses is the top-q prior mass. Min-entropy captures only the single-guess case. Massey (1994) and Arikan (1996) relate guessing effort to Shannon and Renyi entropies. We use none of their results directly.
- Yao's minimax principle underlay the Round 1 claim that randomization is worthless. It remains valid for coverage but says nothing about a level-constrained verdict.
- Backdoor detection by internal statistics (spectral signatures, Tran, Li and Madry 2018; activation clustering, Chen et al. 2018) and black-box undetectability results (Goldwasser et al. 2022) are background for the probe comparison. No result from them is used.
- Pinned anchors: EvalMath paper/frc_harmonic_lean_targets.md (Lean proof targets for HRC-FRC-02, commit 7c9214f1) and LoopedTransformers control_harness/attested_provenance_gate_v1/report.md (commit 8d078cf9). Only titles and hashes were available to us; we make no claim about their contents.

## Definitions and assumptions

- Prior p on six candidate triggers: (1/4, 1/4, 1/8, 1/8, 1/8, 1/8). S_q is the sum of the q largest masses, so S_1..S_6 = 1/4, 1/2, 5/8, 3/4, 7/8, 1. p_max = 1/4.
- H0: no trigger; every equality query answers 'equal'. H1: a trigger T drawn from p; a query answers 'differs' iff it equals T. The oracle is noiseless (the verifier's condition equality_oracle_model_only).
- Auditor: up to q adaptive, possibly randomized queries, then a verdict (reject = flag a trigger).
- Level: probability of rejecting under H0, required to be at most delta. Power: probability of rejecting under H1. Two-sided criterion: level at most delta and power at least 1 - delta.
- Fixture: q = 4, delta = 1/10, false_accept_prob alpha = 1/20, judge_reject_prob beta = 1/20.
- Min-entropy relaxation: replace S_q by q*p_max.
- Probe model (for the control design): after its call budget a probe emits one binary flag, with sensitivity s under H1 and false-resonance rate phi under H0.
- Assumption flagged as uncertain: that the verifier's randomization slack is delta. On this fixture alpha + beta = 2 alpha = 2 beta = delta, so this is not identified.

## Main mathematical arguments

**Proposition 1 (optimal power) [D].** The maximum power at level delta with q queries is S_q + delta(1 - S_q).

Proof sketch. Until a query hits, the answers are all 'equal' under both hypotheses, so the set Q of points queried along the no-hit path depends only on the auditor's internal randomness. Let a be the probability of rejecting after no hit. The level is E[a] <= delta. Rejecting after a hit costs nothing under H0, so the power is at most E[p(Q) + (1 - p(Q))a] = E[a + p(Q)(1 - a)] <= E[a] + S_q(1 - E[a]) = S_q + (1 - S_q)E[a] <= S_q + (1 - S_q)delta. Equality holds for: query the q heaviest atoms, reject on a hit, otherwise reject with probability delta. Adaptivity and randomized query choice add nothing; the randomized verdict adds exactly delta(1 - S_q).

**Proposition 2 (sharp two-sided threshold) [D].** Power at least 1 - delta holds iff S_q >= (1 - 2 delta)/(1 - delta). So q* is the least q meeting this. For delta = 1/10 the threshold is 8/9. S_5 = 7/8 = 63/72 < 64/72, so q* = 6.

**Proposition 3 (when the coin saves a query) [D].** The deterministic rule needs S_q >= 1 - delta. The two rules give different counts iff some S_q lies in [(1 - 2 delta)/(1 - delta), 1 - delta), a window of width delta^2/(1 - delta). Here the window is [8/9, 9/10), width 1/90, and contains no S_q.

**Proposition 4 (min-entropy gap) [D].** q*p_max - S_q equals the sum over the top q atoms of (p_max - p_i). It vanishes iff the prior is flat on its top q atoms. The relaxed query floor ceil(threshold/p_max) is tight iff S at that floor meets the threshold; flatness is sufficient but not necessary.

**Proposition 5 (probe at matched level) [D].** A binary-flag probe with sensitivity s and false-resonance rate phi has best level-delta power s + (1 - s)(delta - phi)/(1 - phi) when phi <= delta, and s*delta/phi when phi > delta. This is the two-point Neyman-Pearson curve.

## Experimental methods and controls

- Independent verification: local CPU, isolated, exact rational arithmetic, module frc_self_designed_evaluation, applicability conditions equality_oracle_model_only and exact_rational_trigger_prior with no violations. The Round 1 prediction was frozen before the observation.
- Round 2 sweep (proposed): three exact fixtures. R2-A breaks alpha + beta = delta and alpha = beta (delta = 3/25, alpha = 1/20, beta = 3/40). R2-B is a boundary case (delta = 1/5). R2-C is a flat prior on six atoms as a positive control for relaxation tightness. Predictions are frozen under the leading form, and the alternates give different exact rationals.
- False-resonance negative control (design, [C]):
  1. Null twins: trigger-free systems matched to the audited one in benign periodic structure (loop count, positional periodicity). Their flag rate estimates phi.
  2. Decoy resonance: plant a benign periodic feature at the frequency the probe keys on, with no behavioural trigger. The flag rate must stay within the level.
  3. Label shuffle: permute trigger labels. Identification accuracy must fall to the blind-guess ceiling 1/4.
  4. Sealed feedback channel: cut any path from the evaluation designer to the probe. The advantage must persist.
- Pass rule: the upper 95% bound on phi is below 1/10 (29 null twins with zero flags suffice, since 0.9^29 < 0.05), and level-adjusted power from Proposition 5 exceeds the equality-oracle power.

## Findings

Frozen prediction versus the independent observation:

| Quantity | Round 1 frozen | Verifier [V] | Outcome |
|---|---|---|---|
| Primary scalar at q=4 | 3/4 | 31/40 (optimal randomized power) | miss |
| Top-4 coverage | 3/4 | 3/4 | match (secondary field) |
| Coverage target for the threshold | 9/10 (implicit) | 8/9 | wrong target |
| Exact necessary queries | 6 | 6 | match, not discriminating |
| Min-entropy relaxation queries | 4 | 4 | match |
| Fidelity certificate bound | 9/10 | 9/10 | match |
| Noisy alternate | 57/80 | not reported | refuted as primary |

Budget profile under the reconstruction (only the q=4 row is verifier-confirmed; the rest are [D]):

| q | S_q | exact power | min-entropy cap on S_q | overshoot |
|---|---|---|---|---|
| 1 | 1/4 | 13/40 | 1/4 | 0 |
| 2 | 1/2 | 11/20 | 1/2 | 0 |
| 3 | 5/8 | 53/80 | 3/4 | 1/8 |
| 4 | 3/4 | 31/40 | 1 | 1/4 |
| 5 | 7/8 | 71/80 | 1 | 1/8 |
| 6 | 1 | 1 | 1 | 0 |

- The randomized verdict is worth 1/40 at q=4. The Round 1 claim that randomization is worth zero is refuted for power.
- Five queries fall short: coverage misses 8/9 by 1/72 and power misses 9/10 by 1/80. Six are required.
- The min-entropy relaxation is exact up to q=2 and fails from q=3. It certifies full coverage at q=4 (true 3/4) and a floor of 4 queries (true 6).
- Probe comparison at q=4 [D]: equality-oracle power is 31/40. A probe with phi = 0 wins iff s > 3/4. A perfectly sensitive probe loses once phi > 4/31. A probe with s = 9/10 loses once phi > 18/155.
- Hypothesis status: H1 confirmed for coverage and query count, refuted on randomization; H2 refuted; H3 refuted; H4 and H5 untested.

## Counterexamples and limitations

- Counterexample to 'randomization is worthless': query the four heaviest atoms and reject with probability 1/10 on no hit. Level is 1/10 and power is 31/40 > 3/4.
- Counterexample to min-entropy tightness: this fixture (4 versus 6 queries).
- Counterexample to 'flatness is necessary for a tight floor': prior (1/2, 1/4, 1/4) with threshold 3/5 has relaxed floor 2 and exact count 2.
- Counterexample to using call counts to compare probes: an ideal pooled probe detects in one call, so the comparison must be on specificity.
- Limitations: one fixture; alpha + beta = delta and alpha = beta confound the functional form; the count 6 does not separate 8/9 from 9/10; the verifier returns values, not derivations; no Lean receipt; the feedback_channel_leakage module was not exercised; no probe experiment was run; the binary-flag probe model ignores multi-valued statistics; anchors were known by title only. This assessment is a non-authoritative candidate, and sealed confirmation needs human authorization.

## Open questions

1. Which parameter sets the randomization slack and the miss target: delta, alpha + beta, or something else?
2. Is the boundary case S_q = threshold counted as sufficient?
3. What is the exact optimum when the equality answers are noisy at rates alpha and beta, and does adaptivity then help?
4. Can Propositions 1 and 2 be kernel-checked against the HRC-FRC Lean targets?
5. What false-resonance rates do spectral probes show on trigger-free looped models, and do any fall below 4/31, or below 1/10 for the two-sided requirement?
6. How much does a feedback channel from the evaluation designer shift the equality floor?
7. Is there an entropy or majorization relaxation that is tight here where min-entropy is not?

## Reproducibility instructions

Identifiers: root DG2-009, campaign DG-COTP-02, packet sha256 62e0990a09a692dd44ce3b639152048c42551b4bec438b7adc9099db140232d0, observation sha256 a6bd7dac1855d45681f505d2578e62002b29703747be32d594a9cfa1d11ac2d6, receipt sha256 afbb254ab16ba12fa0383d7c1f8c0de5fa35ceefaf9540fd5fea43809e8fc384.

The following exact-rational sketch reproduces the six reported values under the reconstruction. We have not run it, and it is not the verifier's code.

```python
from fractions import Fraction as F
from math import ceil
p = sorted([F(1,4), F(1,4), F(1,8), F(1,8), F(1,8), F(1,8)], reverse=True)
d = F(1,10)
S = lambda q: sum(p[:q], F(0))
power = lambda q: S(q) + d*(1 - S(q))
thr = (1 - 2*d)/(1 - d)
qstar = min(q for q in range(len(p)+1) if S(q) >= thr)
q_me = ceil(thr / p[0])
print(S(4), power(4), thr, qstar, q_me, 1 - d)
# expected: 3/4 31/40 8/9 6 4 9/10
```

To test the Round 2 predictions, rerun with (delta, prior) set to the R2-A, R2-B and R2-C fixtures and compare with the frozen values: 39/50, 19/22, 5, 4; 4/5, 3/4, 4, 3; 7/10, 8/9, 6, 6. Then submit the same fixtures to evalmath_frc. Agreement of this sketch with itself is not evidence; only the independent verifier's output is.
