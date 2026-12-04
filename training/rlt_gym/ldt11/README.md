# LDT-COMP-11: adaptive computation curriculum

Companion [EvalMath PR #126](https://github.com/MoralityLabAI/EvalMath/pull/126) and [GPTStoryworld PR #24](https://github.com/MoralityLabAI/GPTStoryworld/pull/24).

## Research question

Can a bounded investigator learn to continue when a sequence of probes has positive joint value but no individual step has positive net information value? Model a uniform latent bit assignment, an explicit payoff table, additive positive probe costs, and a terminal C/D decision. A probe reveals one bit. The oracle computes unnormalized integer expected utility sums over compatible latent assignments with memoized backward induction. Independent exhaustive two-bit policy-tree enumeration agrees on 32 cases.

The pilot is preserved, including the negative result. Train/development/heldout use 36/12/32 roots. High probe costs relative to potential payoff cause only six heldout root oracles to continue. A logistic controller (3,970 training states) loses to greedy. The revised, explicitly pilot-informed panel uses fresh 48/24/48 roots, varied payoff-to-cost ratios, three-to-five-bit training worlds, six-to-seven-bit heldout worlds, and gated parity absent from training/development. Logistic regression uses 4,236 exact continuation labels (49.41% continue), gradient descent with 400 fixed epochs and L2 penalty, and a threshold selected on development utility (0.65). The learned stop controller delegates probe choice to the shared net-value/spread/cost heuristic. It is a small trained classifier, not a learned neural mechanism model.

| Balanced heldout (48 roots) | Net utility | Regret | Mean probe cost | Mean probes |
|---|---:|---:|---:|---:|
| Stop | 3.85319 | 10.04655 | 0 | 0 |
| Fixed all | 6.48047 | 7.41927 | 14.91667 | 6.10417 |
| Greedy | 10.89421 | 3.00553 | 1.89974 | 1.07227 |
| Two-step | 11.65299 | 2.24674 | 2.53776 | 1.36263 |
| Learned stopping | 13.52311 | 0.37663 | 5.23893 | 2.42969 |
| Full-reveal bundle | 12.13965 | 1.76009 | 3.60872 | 1.58659 |
| Macro + two-step | 13.89616 | 0.00358 | 5.09961 | 2.39388 |
| Exact oracle | 13.89974 | 0 | n/a | n/a |

Forty of 48 balanced heldout oracle roots continue. Macro lookahead equals the oracle on parity, conjunction and gated parity groups, with residual regret on majority. The table includes unequal numbers of probes; values subtract actual declared probe costs. Feature construction scans known gain tables, and search/feature CPU costs are uncharged. Therefore these are net decision-value comparisons under the toy cost contract, not evidence of faster transformer decoding, equal-compute neural transfer, or a general advantage over greedy. The first panel's unfavorable result motivated the new generator; both panels are public and reproducible, not independent blind tests.

## Macro continuation certificate

For a state with remaining probes R, mass m, unnormalized gain sum S and positive gain sum P, the stop value is max(0,S) and the feasible full-reveal value is P - m*sum(c_i for i in R). A macro-aware lower bound is their maximum. Two-step search with this lower bound at the leaves considers an explicitly feasible continuation even when immediate net information gain is zero.

Induct on remaining probes: if the chosen first action implements a full-reveal macro, each child can retain at least its corresponding full-reveal plan. If it implements a lookahead plan, the re-planned child has at least the prior plan's lower bound (lookahead values monotone in depth, because the feasible macro/stop actions remain available). Thus receding-horizon execution attains at least the computed feasible lower bound, under the exact deterministic probe contract. It never has lower value than stopping immediately. Verified in every evaluated balanced and pilot root. This is a lower-bound certificate, not a guarantee of near-optimality for arbitrary task distributions.

## Offline export and verification

Requires Node 22; no dependencies or API calls. The vendored EvalMath generator has byte-identical Git blob 9145954e6635dcdfe259e56e5418263515748936. All files can be generated without external access.

    node training/rlt_gym/ldt11/gym.mjs verify
    node training/rlt_gym/ldt11/gym.mjs freeze /tmp/ldt-corpus
    node training/rlt_gym/ldt11/gym.mjs score heldout /tmp/predictions.jsonl

The freeze emits 432 upstream diagnostic packets plus 2,632 LDT11 oracle-policy states (606 train, 338 dev, 1,688 heldout) with separate public/evaluator-only folders and SHA-256 manifests. The training folder has 606 LDT11 SFT examples with explicit per-action exact values as oracle certificates and 216 upstream answer-only examples. The certificates summarize an oracle result and are not independently validated explanatory proofs. No dev/heldout rows enter the training outputs. Each root contributes multiple dependent states: aggregate first by root for uncertainty intervals, and do not count states as independent observations.

LDT11 response: {"id":"...","action":"probe_0","explanation":"..."}; C and D are terminal actions. The scorer accepts ties, rejects duplicate/unknown ids, separately counts missing/illegal actions and reports regret of the chosen action with optimal continuation (not end-to-end rollout regret). Explanation presence is tracked; semantic fidelity remains unscored. An agent must never receive evaluator-only files, source code gold, or future hidden outcomes during a live evaluation. Since the deterministic corpus is public, regenerate private roots before a prospective neural claim.

The campaign functions were executed and their source blob confirmed after upload. Scorer core was executed on four fixtures. The Node CLI wrapper has not yet been replayed on a checked-out repo. No DataGoblin, Inky Mini or other neural checkpoint was loaded. No actual BPD allocator implementation changed.

## Neural follow-up

Use equal checkpoint, tokenizer, decoding and root conditions. Compare fixed inference depth, learned stop, greedy local evidence, and macro lookahead with a charged planning budget. Train on exact action-value margins and continuation labels rather than a raw continue/stop ratio. The macro teacher provides safe feasible plans in the toy simulator; learned approximations must be independently checked. Record tokens, loops, memory, wall-clock, query costs, calibration, root-level regret and terminal accuracy. Include low-payoff negative controls and matched sham probe bundles. Do not infer mechanistic dependence from response agreement.
