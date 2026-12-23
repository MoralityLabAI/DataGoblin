# Bet-2B: nested Loop Schedule Algebra and a BPD meta-coda

**Research note — 2026-12-23. Status: proposed architecture tournament, not a trained model or a promotion decision.**

## 1. Motivation and evidence

BabyGoblin's 100M-position screen gives a reason to evaluate architectures by learning responsiveness as well as raw pretraining loss. Direct and A2 reached nearly indistinguishable raw held-out losses; A2 subsequently won 40/40 paired GoblinBench likelihood comparisons after matched SFT, with approximately 36% more task-document NLL improvement. Neither model completed the behavioral tasks. On the SFT validation distribution, A2's initial advantage narrowed from 0.028818 to 0.004158 nats. This is one seed with a shared 10M Direct warm start, not proof of universal plasticity.

The follow-up read-only diagnostics showed stronger cross-visit gradient agreement and less representational drift for A2. The **BPD-specific** effect relative to matched shuffled gates was much smaller (typically 10^-4 to 10^-3 nats); AdamW normalization is a plausible explanation, not a proven causal explanation. We should not fund a full 11B-token reproduction solely on these screens.

Evidence:
- [100M Direct/A2 verdict and BPD follow-up](https://github.com/MoralityLabAI/DataGoblin/blob/a61bf51c92c8f2493a320cb085defb3bc4766715/research/babygoblin-a2-100m/VERDICT.md)
- [BPD 2x2 results](https://github.com/MoralityLabAI/DataGoblin/blob/a61bf51c92c8f2493a320cb085defb3bc4766715/research/babygoblin-a2-100m/bpd_sft_2x2/RESULTS_2X2.md)
- [Aleph actual pretraining geometry](https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/papers/pretraining/ALEPH_1B_PRETRAINING.md)
- [Existing LSA tournament proposal](https://github.com/MoralityLabAI/DataGoblin/tree/ab5089e298eafe426923621c19e51f64d3acd82f/papers/pretraining/bet_lsa)

Nested recurrence has prior art: [HRM-Text](https://arxiv.org/abs/2605.20613) and [Hierarchical vs. Flat Iteration](https://arxiv.org/abs/2604.14442). The proposed novelty to test is a visit-resolved BPD-informed interface between fast and slow computation, not nested recurrence itself. [Beyond the Training Horizon](https://arxiv.org/abs/2609.33144) motivates measuring the transport and persistence of task state under shifted depth.

## 2. Exact budget and notation

Retain Aleph width 2048, vocabulary 49,152, tied input/output embeddings, 16 query heads, 4 KV heads, head dimension 128 and the established FFN geometries. Each physical block has two RMSNorms. The final RMSNorm is counted with the lexical parameters.

- Shell/meta-coda FFN width 8192: 60,821,504 parameters per block.
- Wide core FFN width 8960: 65,540,096 parameters per block.
- Tied lexical matrix and terminal RMSNorm: 100,665,344 parameters.
- 15 core blocks + 15 shell blocks: **1,996,089,344 unique parameters**.

A block subscript denotes physical depth. A superscript denotes ordered reuse of the same physical weights, not copies. P is prelude, A and B are core stacks, M is a meta-coda implemented using the shell geometry, and C is terminal coda. Every emitted token follows a fixed schedule in the initial tournament. The block counts exclude any additional auxiliary head; count such head parameters explicitly and keep them identical across matched supervision arms. No uncounted recurrent controller.

## 3. Ranked proposals (hypotheses, not measured winners)

| Priority | Name | LSA schedule | Unique blocks | Logical visits |
|---|---|---|---:|---:|
| 1 | Nested meta-coda | `P3 ((A5)^2 B10 M1)^2 C11` | 30 | 56 |
| 2 | Prelude-rich nested | `P5 ((A5)^2 B10 M1)^2 C9` | 30 | 56 |
| 3 | Staggered A2 | `P3 A7^2 B8^2 C12` | 30 | 45 |
| 4 | Flat nested control | `P3 A5^4 B10^2 M1^2 C11` | 30 | 56 |
| 5 | Direct reference | `P3 (A7 B8)^2 C12` | 30 | 45 |

All five retain 15 wide and 15 shell blocks. #1 executes 3 + 2(2*5 + 10 + 1) + 11 = 56 visits; the flat control executes 3 + 4*5 + 2*10 + 2*1 + 11 = 56. They share physical blocks and their visit multiplicities; only ordering differs. #2 reallocates two terminal layers to the prelude, testing lexical/context preparation while leaving total budget unchanged. #3 and #5 isolate staggered versus whole-core recurrence at equal visit count. Comparing 45 against 56 visits requires separate matched-token and measured matched-compute analyses.

A smaller 1B screen is also possible with `P1 ((A2)^2 B3 M1)^2 C7` and its flat comparator `P1 A2^4 B3^2 M1^2 C7`: 14 physical blocks and 24 logical visits. This is a proposed schedule-count match to Aleph, not an assertion of exact per-block parameter parity; calculate the actual core/shell distribution before running.

## 4. Meaning of the meta-coda

The inner loop performs repeated local refinement. The B stack integrates the result; M produces an explicit small interface at the outer-loop boundary, recording task-relevant progress and uncertainty. For the first experiment the outer loop executes a fixed schedule. M is not an unconstrained controller, does not modify weights at inference time, and is not a substitute for external authorization and safety checks.

Separate architecture from supervision:
1. Identical nested architecture with ordinary CE.
2. Identical architecture with generic auxiliary supervision, matched in target count, weight and compute.
3. Identical architecture with independently fitted shuffled/wrong-visit supervision.
4. Identical architecture with BPD-informed, visit-resolved supervision on benign verified task-state observables.

Keep Floodgates initially read-only, verify instrumentation parity, and report intervention results separately from observation. Do not infer causal mechanism from correlations or reconstruction loss alone. FUSE remains a separate efficiency comparison. The [mature BPD preregistration](https://github.com/MoralityLabAI/BPD/pull/438) provides useful controls; the developmental model needs its own non-saturated cohorts.

## 5. 100M-token tournament protocol

- Lock exact source corpus, tokenizer, masks, ordering, context length, optimizer ownership, schedule, initialization seeds and resource cap. Start all architectural arms from step zero rather than sharing an architecture-specific warm start. Count actual unique parameters, activated visits, forward/backward work and valid target bytes.
- Start with matched ordinary CE on all five. Preserve the nested-vs-flat ordering contrast and the A2-vs-Direct contrast. For the nested winner, compare the four supervision arms with the same initial checkpoint and data budget. Report both 100M positions and matched actual wall-clock/effective compute. Use a short hardware qualification before planning any cost.
- Reuse the matched SFT protocol as a point on a learning curve, not the only test. Evaluate raw checkpoints and at 250K, approximately 1M, and 3M supervised SFT tokens on identical disjoint data. Compare equal adapter and full-weight update budgets separately if both are run.
- Keep developmental evaluation appropriate to 100M-token models: [BabyLM](https://github.com/babylm-org/babylm-eval), [BLiMP](https://arxiv.org/abs/1912.00582), [EWoK](https://ewok-core.github.io/), answer-only likelihood and contrastive verified answers, short state-tracking and dependency tasks, counterfactual evidence flips with matched no-ops, and held-out pretraining bytes. Keep the original full GoblinBench as a diagnostic; a saturated zero behavioral floor cannot rank these architectures.
- Measure actual learning gain, transfer to unseen task templates, retention, calibration, degeneration, and depth-shift performance separately. Record safety/collateral failures on non-operational labeled tasks independently of utility; no composite score can erase a regression.
- Use fit-only diagnostic atlases, dev selection, and fresh independent confirmation roots and initialization seeds. Predeclare minimum meaningful effect sizes and multiple-comparison treatment using [EvalMath's confirmation/planning separation](https://github.com/MoralityLabAI/EvalMath/pull/148). Treat the first seed as a screen. A generic or shuffled-control tie is a negative result for BPD specificity.

## 6. Cross-scale LSA/BPD hypothesis

A possible organizing abstraction is a base space of architecture/schedule, size, training exposure and task distribution; each point has a fiber of functional response observables. Genuine within-model reparameterization symmetries can be tested for invariant functional outcomes when an intervention is transported consistently. Between architectures or model scales there is no presumed gauge equivalence: transition maps, their composition, and failure of path independence must be demonstrated. Similar normalized behavior is a hypothesis about a shared functional structure, not evidence that proprietary frontier networks have the same path decomposition.

The Sudoku TRM experiment provides an empirical caution about global geometry: [step-balanced projection and compactification receipts](https://github.com/MoralityLabAI/Compactification-Theory/blob/cd40f50006362efd2272168256b7d111f2543bb3/environments/compactification_bench/experiments/sudoku_trm/REPORT.md). Preserving energy globally need not preserve important early-visit information. Track comparable task-state behavior and local visit roles rather than assuming a common latent basis.

## 7. Decision rule

Bank reproducible checkpoints and receipts, including negative results. Advance a credible architecture to an independent 1B-token confirmation only if it improves prespecified functional learning/retention metrics at meaningful margins. The mature-model BPD intervention research remains a separate line. A full Bet-2B training campaign is a subsequent decision, not authorized by this note. No compute has been launched by this document.
