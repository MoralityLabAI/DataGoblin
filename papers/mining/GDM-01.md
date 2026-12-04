# GDM-01: Greedy discovery, complementary evidence and search depth

Status: finite CPU reference probe; 2026-12-03. Companion to [research intake](README.md). This is original synthetic data and an independently implemented baseline, rather than a reproduction of FISHGRAM or MOSES.

## Motivation

Goertzel's early pattern theory treats reusable descriptions as a building material for further induction. The [2008 perceptual mining proposal](https://opencog.org/pub/OpenCog_Prime_WikiBook_Snapshot.pdf#page=151) adds mined conjunctions back into the graph, making them available for later search. [FISHGRAM/SUSHIGRAM and MOSES](https://goertzel.org/DeSTIN_OpenCog_paper_v1.pdf#page=5) provide complementary local and global search mechanisms. Our proposed DataGoblin controller uses a bounded pattern frontier and escalates when local scores cease to predict useful combinations.

Let f(S) denote utility of a selected feature set. Greedy chooses an available i maximizing f(S union {i}) - f(S). For normalized monotone submodular f under a cardinality budget, greedy obtains at least 1-1/e of optimal. Adaptive variants need additional assumptions. XOR supplies an exact violation: I(Y; X1)=I(Y; X2)=0, I(Y; X1,X2)=1 bit, with independent uniform inputs and Y=X1 XOR X2. The marginal gain of X2 rises from zero to one bit after conditioning on X1. A noisy decoy with error probability 1/4 has I(Y;D)=1-H2(1/4)=0.1887218755 bits. Greedy can spend a scarce acquisition on the decoy and foreclose a perfect joint description.

## Reproduce

From repository root, using Python 3.10+ and only the standard library:

    python papers/mining/gdm01.py --self-test --seeds 32
    python papers/mining/gdm01.py --seeds 32 --records > gdm01-rollouts.json

The self-test checks the exact MI identities, positive synergy witness, greedy failure, exhaustive recovery, deterministic output and the coverage approximation lower bound on 12 seeds. The full sweep generates 128 family/seed cases, each evaluated by four policies, for 512 records. The exhaustive oracle enumerates every set of size at most the budget.

Families:

- coverage: eight random sets drawn from 24 elements, cardinality budget three; normalized coverage utility.
- xor2: two parity inputs, noisy target-correlated decoy and two independent distractors; budget two.
- xor2_duplicate: same but an exact duplicate of the decoy; budget two.
- xor3: three parity inputs, noisy decoy and two distractors; budget three.

Parity populations are fully enumerated (64 or 128 rows) and feature order is permuted per seed. These permutations are repeated views of the same underlying parity distribution, not 32 independent latent-world draws.

Policies: random; one-step greedy; two-step receding-horizon exhaustive lookahead; full remaining-horizon exhaustive search. Each caches exact set scores independently. The random policy pays one final score evaluation; other policies also count their final score if not cached. Oracle work for assessment is excluded from every policy. Each policy sees an exact set-score oracle and can make hypothetical queries before committing. This is a planning probe, not a realistic hidden-data or online acquisition environment.

## Measured local results

Python standard-library run, --self-test --seeds 32. Self-test completed with exit code 0. Exact = score within 1e-9 of oracle. Mean regret uses the family's native score unit (coverage fraction or information bits); comparisons across families should use exact rates or normalized regret. Calls are mean distinct set evaluations per policy, not wall time, tokens, or acquired items.

| Family | Policy | Exact / 32 | Mean regret | Mean calls |
| --- | --- | ---: | ---: | ---: |
| coverage | random | 1 | 0.173177 | 1 |
| coverage | greedy | 29 | 0.005208 | 21 |
| coverage | lookahead2 | 32 | 0 | 49 |
| coverage | full | 32 | 0 | 56 |
| xor2 | random | 2 | 0.872627 | 1 |
| xor2 | greedy | 0 | 0.811278 | 9 |
| xor2 | lookahead2 | 32 | 0 | 10 |
| xor2 | full | 32 | 0 | 10 |
| xor2_duplicate | random | 1 | 0.874389 | 1 |
| xor2_duplicate | greedy | 0 | 0.811278 | 11 |
| xor2_duplicate | lookahead2 | 32 | 0 | 15 |
| xor2_duplicate | full | 32 | 0 | 15 |
| xor3 | random | 0 | 0.911537 | 1 |
| xor3 | greedy | 0 | 0.811278 | 15 |
| xor3 | lookahead2 | 15 | 0.430992 | 25 |
| xor3 | full | 32 | 0 | 20 |

Interpretation: coverage validates the cheap greedy default in the observed small worlds. In the parity families greedy spends one slot on a decoy and cannot recover all latent inputs. Two-step search is sufficient for budget-two worlds. In xor3 it can select a true feature as the first element of a tied best pair, permitting later recovery, but success depends on feature ordering. Full lookahead costs fewer distinct queries than depth-two receding search in this tiny family because evaluating all triples at the root caches subsequent scores. This matters: deeper search is not monotonically more expensive under this accounting. Do not generalize those costs to larger pools.

## GDM-02: from an exact-score probe to a data-seeking controller

Pre-register before implementing:

1. World generator produces distinct latent rule graphs, distractors, noisy labels, duplicate evidence sources, unequal costs, nonstationary utility and conjunctions with orders 2–5. Split by latent rule structure and data provenance, not permutations. Include null worlds where the best action is to stop.
2. Agent receives only evidence already acquired and public acquisition metadata. Hypothetical score estimators are fit on visible data; they cannot query the hidden confirm set. Charge mining operations, simulated data acquisition, evaluation calls, elapsed CPU time and peak RSS separately.
3. Implement greedy support, greedy information, MDL gain, lazy coverage (when assumptions hold), beam 2/4/8, bounded joint probes, random, and exact tiny-world oracle. Introduce a learned escalation policy only after deterministic baselines and a leakage audit pass.
4. Mine typed predicates (conjunction, temporal sequence, graph motif, rule antecedent), canonicalize their AST, keep support and source provenance, and promote a discovered predicate only if it earns positive held-out compression or predictive utility. Reuse the predicate as a new candidate with its complexity and evidence lineage intact.
5. Score each episode on regret to an exact small-instance oracle, held-out prediction/log-loss, recovered planted rules, false-discovery rate on null worlds, utility per acquisition cost, mining compute and number of avoided redundant requests. Use paired evaluation and bootstrap intervals over independent root worlds. Reserve confirm sets and avoid optimizing against them.
6. Add a budgeted decision record to DataGoblin's existing learner snapshot / hypothesis / recipe / verification pipeline. Record visible state hash, candidate IDs and costs, policy, reason for escalation, chosen action, observed result, score estimate, verified outcome, and artifact hash. Keep exact oracle labels in a separate evaluator sidecar. Train the selector on observed trajectories and verified decisions only. Do not leak the hidden target or future reward into policy input.

A candidate selector can maintain both an ordinary greedy frontier and a joint-probe frontier. A bounded probe budget should be chosen on development worlds; spend it where redundancy, residual prediction error or estimated positive interaction suggests the local score is misleading. The central hypothesis is that escalation recovers complementary evidence at lower average cost than always searching deeply. This remains untested. Compare against cost-matched policies and report failures where no cheap observable signal can predict synergy.

## Research integrity

No external source code was imported, no upstream implementation has been benchmarked, no training run has occurred, and the finite pilot has not established a learned-controller benefit. Repository CI has not yet been run for this probe. Avoid copying full papers into the training corpus until rights, version and provenance are documented.
