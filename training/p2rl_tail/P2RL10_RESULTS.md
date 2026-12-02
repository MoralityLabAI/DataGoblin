# P2RL-10+ | What transferred from pretraining to verified decisions?

2 December 2026. **Decision: stop the native binary-readout repair campaign at its registered budget.** Later Direct-A checkpoints put substantially more probability on legal answers. On the balanced held-out comparison task, ordinary RL, extra supervised training and shuffled reward all produced 50% greedy accuracy. Moving probability toward the right answer was measurable. It did not change a single confirmation decision relative to the frozen post-SFT readout.

## Three native checkpoints

All three exports have 999,352,320 parameters. The checkpoint labels count processed nonpadding positions. The training ledger, corpus indexes, export manifests, preceding training-manifest links, physical weight bytes, shared tokenizer and configuration were checked locally. The immutable LFS weight IDs agreed with the exports. The registered Baby Goblin 10M native binding names the first model in the table.

| Step | Positions | Supervised labels through step | Historical general-dev NLL | Fresh eight-root NLL | BF02 correct / 24 | Mean full-vocabulary optimal-token mass |
|---:|---:|---:|---:|---:|---:|---:|
| 39 | 10,000,000 | 4,825,552 | 8.6833 | 9.2877 | 5 | 0.00178% |
| 383 | 100,000,000 | 94,616,534 | 4.5471 | 4.8228 | 4 | 0.27872% |
| 1528 | 400,000,000 | 394,427,903 | 3.7631 | 4.8967 | 3 | 1.08254% |

The historical column recomputes label-weighted NLL over 1,003,191 labels in 1,006,090 positions. The fresh column uses BF16 native weights at trained depth on 64 shifted positions per root, two roots per lane, with all 512 target masks active. It has a different sampling scheme and shorter context. The exact-overlap audit rehashed the indexed manifests and shards for 2,411 dev records and 238,281 corpus records. We found zero matches by root ID and zero matches by complete token-ID sequence. Substring, source-family and semantic overlap remain possible.

The 100M-to-400M difference on the eight prefixes was +0.0740 nats per label. A follow-up used the next eight independently ordered roots in each of four lanes, with zero overlap with the first slice. On these 32 roots and 2,048 labels, NLL was 4.5375 at 100M and 4.6399 at 400M. The paired difference was +0.1024 nats with a lane-stratified root-bootstrap 95% interval of [−0.0782, +0.2744]. Code and educational-reference prefixes worsened by +0.7231 and +0.5790. Math and scientific-paper prefixes improved by −0.5564 and −0.3360. Reweighting the four differences by the historical lane label counts gives +0.1045, so lane weights alone cannot explain the sign difference. The full historical panel favored 400M in all four lanes. Prefix position, document selection, context length and runtime precision remain possible explanations.

Each BF02 run scores **three independent roots**, one each for resource allocation, acquisition and artifact choice. Two option permutations, two serializations and two depths produce the 24 presentations. All 72 presentations across checkpoints fit the context. We regraded actions and rational regret, and independently recomputed the resource optimum with integer arithmetic. Uniform menu choice would average 10.09% across these three roots. Legal-token mass averaged 0.01829%, 2.15317% and 12.60857% by checkpoint. At trained depth and original serialization, the checkpoints got 0, 1 and 1 of six presentations correct. These repeated presentations cannot establish a population ranking. Each checkpoint used exactly 358,036 scheduled block-token visits on this panel. Changing depth changes actual work.

[10M immutable export](https://huggingface.co/AlephFunk/aleph-direct-a-10m-v2/tree/9ac6fe2e1fe422431303969a2a2fc141e08b1efe) · [100M immutable export](https://huggingface.co/AlephFunk/aleph-direct-a-100m-v1/tree/da5e806be9f47f47aa9f8079387a365fcfde5d50) · [400M immutable export](https://huggingface.co/AlephFunk/aleph-direct-a-400m-gold-v1/tree/1ed128261e16f774ae7bd8e5663adf7e4ec9bc74)

**Step 1179.** Its pointer names `group_1179_d7eb335d4097` and training-manifest SHA-256 `f18cab7d42cd7935080cbf6f0b334c86b6d38aea6c4b13eb5ba572f2bb695912`. The cumulative ledger independently gives 308,666,624 positions and 303,153,207 labels. The group was absent from the visible pruned revision, whose main history contained a single squash commit, and from the inspected local export stores. The located 400M model descends from step 383 through the Gold continuation. It supplies a third measured exposure under its own identity. [Immutable step-1179 pointer](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/fbc086db545c1e2ec80053fe90edbbe60fe0277e/runs/stage_400m_gold_tpu_v5e1/CHECKPOINT_1179.json)

## What RL actually changed

The train, dev and confirmation partitions contained 32, 16 and 16 unordered number pairs, each shown in both orders. The frozen native feature extractor ran at the trained recurrence depth. Its reference implementation and BF02 scorer agreed exactly on all first-prompt logits at each checkpoint. A separate untied 2,048-parameter output adapter modified one letter logit. Train-only centering and scaling were shared across arms. One 64-example supervised update established a common starting point. Each learning arm then took 32 steps of 16 examples with four paired seeds. The ordinary RL arm sampled its binary actions, received verified correctness reward and used REINFORCE. The shuffled control rotated rewards within each sampled batch.

| Position mark | Frozen correct-letter probability | RL | Extra supervised | Shuffled | RL unrestricted greedy |
|---:|---:|---:|---:|---:|---:|
| 10M | 49.95% | 51.52% | 53.42% | 49.77% | 0 / 32 |
| 100M | 50.06% | 50.14% | 50.97% | 50.04% | 0 / 32 |
| 400M | 50.04% | 50.21% | 51.34% | 50.01% | 0 / 32 |

Probabilities condition on the two registered letters and average over confirmation presentations and seeds. Greedy restricted accuracy was 16/32 for every arm and seed. The 400M paired RL contrasts against frozen and shuffled each had a root-bootstrap interval of [0, 0] percentage points on this panel. The controls made identical decisions, so this degenerate interval gives no bound on an unobserved task population. Full-vocabulary mean correct-token mass at 400M moved from 4.1124% frozen to 4.1214% with RL. There were 1,005 verified successes and 1,043 failed action draws in that RL arm across four seeds. Reward was available. Learning produced too little movement to change the chosen letter.

A descriptive order-swap check compares the model's probability of selecting B when B is larger with its probability of selecting B after the same numbers swap places. At 400M the mean gap was 0.072 percentage points frozen, 0.423 with RL and 2.688 with supervised training. This diagnoses sensitivity to swapping inputs. The prespecified endpoint remains greedy success. No production adapter or native BPD/replay promotion follows from these data.

## Token value under controlled composition

The synthetic factorial used 1,098- and 4,442-parameter recurrent models, 384 or 1,536 pretraining target positions, uniform or rare-transition-enriched sampling, one or two recurrences, terminal or prefix reward, and 0, 3,072 or 9,216 post-training action positions. Four paired initializations and disjoint operator motifs yielded 384 metric records. The high-enrichment sampler roughly doubled the frequency of the historically missing `1 XOR 1` transition. Pretraining was supervised on Boolean traces. These position counts measure synthetic exposure.

| Pretraining positions | Uniform corpus, final trace accuracy | Enriched corpus | Paired mixture effect |
|---:|---:|---:|---:|
| 384 | 17.38% | 18.62% | +1.24 pp |
| 1,536 | 38.02% | 20.78% | −17.24 pp |

Values average widths, depths, controllers and seeds at the same final action budget. At 1,536 positions all four seed-level differences favored uniform sampling. Increasing exposure by 1,152 positions bought 20.64 percentage points under uniform sampling and 2.16 under enrichment, about 17.9 and 1.9 points per thousand additional synthetic positions over this interval. Capacity and recurrence change the cost of those positions. These are finite differences between two doses.

We predicted *expected exact-trace success* at the final budget while withholding both the target mixture and the target seed from each fit. Ridge regression with common size, depth, exposure and controller covariates gave RMSE 0.07213 using pretraining NLL. Adding dev mean success probability and the tenth percentile gave 0.07342. The proposed tail predictors did not improve this discriminator. The equal-loss counterexample in the theory note still rules out universal sufficiency of mean loss. Along the native lineage, token count, curriculum and training schedule move together, and parameter count is fixed. A six-variable native fit would be unidentified.

## Retention and causal selection

Stages 05–09 previously found a missing Boolean transition, substantial benefit from success-conditioned replay, and intermittent regressions after modular transfer. The tested margin penalty rescued one retrospective seed and performed worse on fresh seeds. This campaign reused the 75-transition modular machine with new seeds and froze its features. For a proposed head-gradient direction we computed the exact feasible step interval and verified every transition after acceptance. All accepted updates preserved previously correct transitions. [Historical stage receipts](README.md) · [Derivations and Lean scope](LEARNABILITY.md)

| Target selector | Additional verified transitions, eight seeds | Exploratory draws | Rejected attempts | Candidate screening rows |
|---|---:|---:|---:|---:|
| Random failed state | 7 | 1,536 | 89 | 3,600 |
| Entropy | 7 | 1,536 | 89 | 3,600 |
| Retained margin after unit gradient step | 7 | 1,536 | 89 | 61,800 |
| Readout coordinate intervention | 1 | 1,536 | 95 | 2,250 |
| Shuffled intervention score | 10 | 1,536 | 86 | 3,600 |
| Feasible target with greatest discovery probability | 10 | 240 | 5 | 15,000 |

Baseline coverage was 530 of 600 seed-state combinations. The last controller also charged 750 final state checks and stopped when no candidate ray qualified. It made 16 successful exploratory draws out of 240. It saves exploration by spending more on screening. The intervention and shuffled arms also used 1,664 and 1,580 perturbed readout evaluations. These counts distinguish costs that a single update counter hides.

On eight further seeds, a lazy verifier remembered up to four counterexamples, considered targets by discovery probability, and screened until the first failed constraint. Its entire sequence of attempted targets matched exhaustive screening on every seed. Both gained 17 transitions, made 528 queries, rejected 16 attempts, and spent 1,275 state checks on final verification. Screening rows fell from 23,850 to 4,336 (81.8%). The Python loop took 0.060 s versus 0.053 s for the vectorized exhaustive controller on this run. Fewer obligations did not yield a measured wall-time win. The result applies to these fixed readout rays. A separate Lean 4.19 check proved the closure and witness implications used in the argument.

The separate parameter intervention experiment perturbed a rank-one factor of the physical GRU hidden-to-hidden matrix at both visits. It selected among eight SVD factors using 65 calibration states per seed. On 65 failed omitted states across eight new seeds, 29 admitted a feasible ordinary verified head step. We compared a fixed 0.25 Frobenius dose with random, shuffled and equal-norm signed-task-Jacobian-matched controls. Choosing the top predicted state yielded a feasible repair on 5/8 seeds for the selected component, 6/8 for random direction, 5/8 for signed sham, 3/8 for component minus sham, 3/8 for shuffled score and 8/8 for entropy or gradient screening. The finite intervention is causal for its perturbed readout. It failed to establish added predictive value for recoverability. The SVD factorization is a BPD-inspired control experiment. A learned behavioral decomposition on Aleph remains unqualified.

## Costs, outputs and next decisions

Fourteen capped local native workers used 2,086.4 wall seconds in total (34.8 minutes). The largest measured working set was 6.30 GB under an 8 GiB per-process ceiling. This includes model hashing and loading, reference checks, the two NLL panels and failed action draws. The independent export-parity pass reproduced all 12 published first-token argmax IDs and all 12 tokenizer sequences. Parity is limited to these prompts. There were no accelerator allocations, paid inference calls or teacher rollouts.

Each native readout shared 65,016 block-token visits across its arms, including the extra reference prefill. Each active arm used 2,048 post-training examples per checkpoint across the four seeds. Frozen used zero post-training steps. A fresh hash-and-feature extraction took 113–163 seconds per checkpoint, whereas fitting and evaluating all cached heads took less than a second per checkpoint. Reporting head-only time would substantially underprice the experiment. The separate corpus scan took 65.4 seconds. The matched corpus factorial, primary repair, fresh repair and parameter-intervention runs took 22.9, 14.2, 14.5 and 9.1 seconds. These are wall-time measurements on this host; logical action counts remain the more reproducible comparison.

The candidate export contains 256 BF02 resource actions independently verified against an integer utility calculation and 64 comparison prompts checked by a separate fixed-width decimal verifier. All 320 are generated training examples. All eval roots were excluded. The BF02 pack contained 768 train roots, 192 dev roots and 192 OOD roots with no duplicate exact IDs. Action validity and downstream training value are separate claims. The local reproducibility bundle contains per-root receipts, negative trials, verified candidates, source and SHA-256 manifest.

| Priority | Falsifiable follow-up | First discriminating measurement |
|---:|---|---|
| 1 | A train-only verbalizer calibration can expose order information masked by a constant letter preference. | New balanced roots, two verbalizers, an intercept-only control and a fixed decision endpoint. Stop if ordinary RL cannot beat both controls. |
| 2 | The negative enrichment effect persists across independent motif partitions at high exposure. | Repeat the two matched doses with a new partition, plus a uniform replacement control. Measure gain per position and verifier cost. |
| 3 | Cheap counterexamples improve end-to-end cost only when grading an obligation is expensive relative to batching. | Replay identical accepted rays with measured verifier costs and a vectorized shortlist. Require a wall-time win at equal correctness. |
| 4 | A learned BPD component predicts a safe repair beyond entropy and gradient alignment. | Freeze a signed, dose-matched comparison on a qualified native interface. Reject promotion if the lower-cost controls tie it. |

Priorities rank the cost of obtaining a result that would change a training decision. The first experiment requires a newly registered interface and fresh roots. A fourth native checkpoint requires the missing step-1179 group. Current evidence supports a training-value framework and a validated negative native result. It does not identify a universal optimal corpus or RL schedule. [Local-agent execution prompt](NEXT_NATIVE.md) · [Native endpoint registration](READOUT_PROTOCOL.md) · [Source paper](https://arxiv.org/abs/2607.16097v3)
