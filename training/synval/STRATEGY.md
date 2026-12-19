# SYNVAL-14: strategic-decision token valuation

Public CPU development study, 29 November 2026. Two finite-horizon branching resource games; three initial and two fresh paired initialization seeds per family, five curricula, 50 independent training trajectories, 100 audited budget measurements. Each measurement evaluates four test horizons. PyTorch 2.10.0+cpu, no GPU, paid teacher, external rollout, production data change or real Lean verification.

## Research premise and verifier

Does spending a fixed next-token training budget on verified trajectories, counterfactual action outcomes, state values or recovery targets improve closed-loop decisions relative to spending it entirely on optimal actions? The tempting surface cue is the immediate reward of an affordable offer. A one-unit change in available budget can reverse the unique optimal first action while all offers remain unchanged. The verifier computes optimal cumulative reward and both first-action values with Bellman recursion and independently enumerates every possible binary action sequence; the two implementations must agree on both action values, optimum and lexicographically tie-broken optimal path. Recovery suffixes are independently checked in the final source. Budget: local CPU, one thread per worker, 50 small models; no teacher-generation or paid-provider budget.

Mechanics: initial resource b in 0..5, observed ordered sequence of offers (cost in 1..3, reward in 1..5), actions skip or take. Take requires b >= cost, subtracts cost and earns reward. Skip earns zero and leaves the resource unchanged in consume, or replenishes one unit up to 5 in recharge. Both games maximize undiscounted reward over the known finite horizon. No stochastic outcomes, hidden state or language narrative. Both families share the offer representation and closely related mechanics; these are original executable development fixtures, not independently validated real Storyworld games or AGN-01 teacher proposals. All production admission remains disabled.

The Agonist skill informed the one-prerequisite flip and environment-owned labels. No live teacher was staged or called. For an actual Agonist world, apply its existing taste intake, independent pair verifier, source-family split and promotion protocol separately.

## Data and model

Per horizon, sample distinct complete offer words from the 15 possible cost/reward pairs at each position, with deterministic public RNG. L1 exhaustive 15 worlds; L2 exhaustive 225; L3 and L4 1024 worlds each. L2–4 partition 75% train, approximately 12.5% calibration and the remainder test; exact disjoint sets asserted by whole offer word. All six initial budgets per world remain together. L6 256 worlds, no training, equal calibration/test partition. Per family: 15,264 checked world/budget contexts across these pools, of which 2,478 are test contexts (174 at L2, 768 each at L3/4/6). Both games share the same offer pools but different mechanics. 152,640 repeated full oracle checks over ten worker jobs, 30,528 family-specific full contexts before seed repetition. Longer held-out words can contain shorter training subwords; suffixes encountered during closed-loop play can overlap shorter training contexts. Evaluation sets are public development, not sealed external benchmarks.

Causal GRU LM: 51-token symbolic vocabulary, embedding 32, hidden width 64, 23,763 trainable parameters. A record begins BOS, resource, explicit length, then cost/reward tokens for every remaining offer. A mode marker precedes its answer. Actions use separate tokens and every answer ends EOS. Full shifted-token cross-entropy on all positions, including prompt tokens, without padding. AdamW .003, batch 64, deterministic CPU, cycle horizons 1,2,3,4. Same initial parameters and paired sample-stream prefixes per family/seed across curricula. Training draws with replacement; no teacher trace generation cost measured.

At L1 all 64 examples are direct action queries. At L2–4, 32 are general direct-action examples, the other 32 draw from a common eligible pool where both first actions are legal and their exact values differ. The decision-only control uses direct action targets on that same eligible pool. Four alternative curricula replace its eligible direct examples with:

| Format | Target |
| --- | --- |
| trajectory | Complete optimal action sequence |
| counterfactual | Both first-action values under optimal subsequent play |
| value | Optimal cumulative state value |
| repair | Prompt includes the unique suboptimal legal first action; output an optimal suffix from the state after that action |

Every auxiliary target is independently checked through the world oracle; the recovery target maximizes attainable reward after the irreversible mistake and may not recover the lost opportunity. Auxiliary prompts and base prompts share source distribution; all arms retain common direct mode. This compares whole curricula, including direct-query exposure, sequence length, format and optimization updates. It does not isolate the intrinsic value of semantic information at equal direct-target counts. All evaluations use DIRECT mode; the trajectory/value/repair decoders themselves were not evaluated. A planning controller using predicted values or trajectories is a follow-up, not part of this result.

Initial seeds 1000–1002 in each family, caps 262144 and 786432 processed positions. After observing initial results, run fresh seeds 1100–1101 per family at the shared cap and extend to 1572864. Same prespecified five curricula and budget arithmetic; extension/replication are exploratory because the larger cap was chosen after initial outcomes. Test roots reused across seed groups, so this is seed replication rather than fresh-world-family confirmation. No excluded runs. At each cap train to the last complete batch that fits. Actual counts at the shared and largest cap:

| Arm | 786k processed / steps / direct examples / auxiliary examples / completion tokens | 1.57M processed / steps / direct examples / auxiliary examples / completion tokens |
| --- | --- | --- |
| decision | 786368 / 1229 / 78656 / 0 / 157312 | 1572864 / 2458 / 157312 / 0 / 314624 |
| trajectory | 786144 / 1143 / 45728 / 27424 / 201120 | 1572448 / 2286 / 91456 / 54848 / 402272 |
| counterfactual | 786176 / 1184 / 47360 / 28416 / 179968 | 1572800 / 2369 / 94784 / 56832 / 360064 |
| value | 786368 / 1229 / 49184 / 29472 / 157312 | 1572864 / 2458 / 98336 / 58976 / 314624 |
| repair | 786144 / 1143 / 45728 / 27424 / 173696 | 1572448 / 2286 / 91456 / 54848 / 347424 |

Completion counts include EOS; repair's given bad action is part of the prompt rather than completion. All positions receive the LM loss. Input positions equal shifted targets; no claim of matched FLOPs or elapsed time. Across 50 trajectories, final marks account for 55,040,896 processed positions and 12,172,480 completion targets.

## Outcome definitions and controls

First-action accuracy accepts either legal optimal action on ties and requires the generated action token and EOS. Hard accuracy restricts to both actions legal, with unequal optimal-continuation values. Opportunity regret uses the exact Q of the chosen first action, or zero for invalid output, normalized by summed optimal values. Counterfactual pairs are adjacent budgets on one world, both actions feasible and unique optima opposite; score both variants correct. There are 42 consume and 41 recharge pairs at L6 (419 hard contexts in each); paired variants can cluster by world, and counts are small.

Closed-loop evaluation queries the model again with the remaining offers and actual updated resource at every stage. Execute the model's generated action and enforce legality. Invalid format or unaffordable take ends reward accumulation; no corrected oracle action is substituted. For accounting, issue all scheduled queries even after an invalid action. Realized reward fraction = sum of earned rewards / sum of exact optimal rewards (within each family/seed); report equal checkpoint/family mean percentages. Full-episode optimality additionally requires every action legal. At L6, rollout charges 72 recurrent input positions and 12 generated tokens per episode, excluding the separate initial-action diagnostic call. All arms use the same rollout interface and query count.

The deterministic no-training controls are always skip; take whenever affordable (greedy); receding-horizon exact planning over the next two or three offers; full horizon planner. Short-horizon planners have access only to the indicated prefix of remaining offers and replan after each executed action. Added stronger controls after initial weak learning was observed; they require the environment mechanics and are not compute-matched to LM inference.

## Results

All numbers percentages. Equal mean across three initial seeds per family (six checkpoints) or two fresh seeds per family (four checkpoints). L6 is beyond the training horizon. R = realized reward fraction; A = strict first-action optimum; H = hard first-action optimum; P = both action-flip variants; O = full episode optimality; L = all rollout actions legal.

| Curriculum | Initial 262k R | Initial 786k A | H | P | R | O | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision | 48.62 | 69.21 | 53.18 | 3.65 | 75.26 | 34.46 | 88.80 |
| trajectory | 38.34 | 77.08 | 58.00 | 6.84 | 72.64 | 33.33 | 99.50 |
| counterfactual | 46.17 | 76.52 | 57.08 | 6.39 | 75.76 | 37.00 | 98.85 |
| value | 45.54 | 76.69 | 58.75 | 12.88 | 72.10 | 32.94 | 97.74 |
| repair | 51.65 | 75.48 | 55.05 | 4.07 | 69.44 | 29.49 | 97.87 |

| Curriculum | Fresh 786k A | Fresh 786k R | Fresh 1.57M A | H | P | R | O | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision | 81.58 | 79.30 | 82.75 | 68.38 | 8.51 | 86.29 | 54.98 | 98.54 |
| trajectory | 73.96 | 68.90 | 74.38 | 53.04 | 1.20 | 79.04 | 41.83 | 100.00 |
| counterfactual | 74.87 | 75.01 | 75.78 | 55.61 | 3.05 | 80.24 | 43.29 | 99.97 |
| value | 74.06 | 70.54 | 77.67 | 59.07 | 6.66 | 78.30 | 39.39 | 99.87 |
| repair | 74.38 | 68.93 | 69.17 | 46.90 | 1.19 | 73.03 | 34.24 | 97.98 |

L6 realized reward by family:

| Arm | Initial 786k consume | recharge | Fresh 786k consume | recharge | Fresh 1.57M consume | recharge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decision | 68.629 | 81.899 | 75.426 | 83.175 | 85.056 | 87.516 |
| trajectory | 67.311 | 77.974 | 63.218 | 74.580 | 75.988 | 82.099 |
| counterfactual | 71.527 | 79.990 | 70.778 | 79.248 | 76.882 | 83.608 |
| value | 70.119 | 74.079 | 66.785 | 74.295 | 74.345 | 82.247 |
| repair | 65.183 | 73.704 | 65.859 | 71.995 | 66.379 | 79.687 |

At initial 786k counterfactual beats decision by .495 pp macro (2/6 wins). At fresh 786k counterfactual loses by 4.29 pp (1/4 wins). At fresh 1.57M, every auxiliary arm loses to decision on all four family/seed pairs. L6 paired reward differences vs decision in seed order consume 1100/1101, recharge 1100/1101 (pp):
trajectory -12.687/-5.449/-8.484/-2.350; counterfactual -15.578/-.770/-2.708/-5.108; value -14.039/-7.384/-3.574/-6.963; repair -18.698/-18.656/-8.645/-7.012. These are descriptive small-sample comparisons; no claim of significance.

L4 (trained length but held-out world) realized reward: initial 786k decision 88.26, trajectory 82.39, counterfactual 86.04, value 79.47, repair 80.65. Fresh 786k decision 89.40, trajectory 80.67, counterfactual 87.46, value 81.75, repair 80.05. Fresh 1.57M decision 95.00, trajectory 92.93, counterfactual 92.48, value 88.01, repair 87.45.

## Competence against nonlearned planners

L6 by family, first-action accuracy / realized reward:

| Control | Consume | Recharge | Macro realized reward |
| --- | --- | --- | ---: |
| Always skip | 78.78 / 0 | 69.14 / 0 | 0 |
| Greedy / depth 1 | 66.67 / 72.23 | 76.30 / 80.99 | 76.61 |
| Depth 2 | 80.34 / 82.28 | 88.67 / 92.36 | 87.32 |
| Depth 3 | 87.11 / 91.29 | 90.49 / 95.39 | 93.34 |
| Full | 100 / 100 | 100 / 100 | 100 |

L4 reward greedy 83.84/85.88, depth2 92.78/94.68, depth3 98.16/98.44. At L6 always-skip scores 73.96% first-action accuracy across families despite zero reward; skip is frequently one optimal first action when the opportunity to take occurs later. This is why single decision accuracy alone can give a very misleading ranking. Best fresh decision curriculum beats greedy on macro reward and depth2 on consume, but not depth2 on recharge or in macro average. The larger-cap direct model's 8.51% complete action-flip pair score remains weak (depth2 macro 16.87%). No robust strategic competence beyond the stronger nonlearned heuristic, or stable premium for extra trace formats, is established.

## Interpretation and next gate

Under this model, format and budget, repeated optimal-decision training is the most effective of the five at the larger cap. The auxiliary arms receive far fewer direct examples. Do not conclude counterfactual reasoning, state values or repair targets are intrinsically inferior. To isolate value, first establish a competence-gated direct checkpoint, train all required query interfaces before branching, then compare matched **direct-action exposures**, matched total tokens and a same-length corrupted control. Try format-neutral counterfactual queries or a verified policy-improvement loop in which predicted Q values select actual actions; evaluate each inference mode, return, regret and calibration. Reserve new world families, not only new seeds. Meter inference/verification work and evaluate under both token and update budgets. Include recovery from actual learner mistakes rather than only optimal recovery from a forced legal suboptimal move. Strong algorithmic baselines are essential. Keep these public toy games outside production until source-family and real-model generalization gates are met.

## Reproduce and verify

```sh
for f in consume recharge; do
  for s in 1000 1001 1002; do
    python training/synval/strategy.py --family "$f" --seed "$s"
  done
  for s in 1100 1101; do
    python training/synval/strategy.py --family "$f" --seed "$s" --caps 786432 1572864
  done
done
python training/synval/strategy_baselines.py
python training/synval/strategy.py --family consume --seed 90 --caps 2048
python training/synval/strategy.py --family recharge --seed 90 --caps 2048
```

All ten full worker jobs exited zero; 100/100 measurement rows audited again with the refactored runner, 10/10 final-source smoke rows, compile and deterministic baseline controls passed. Independent exhaustive oracle and split-disjointness checks run during dataset generation. Final-source consume smoke replay reproduced every non-timing value exactly; baseline output also matched exactly. Refactor separated the original executed monolithic script (blob e8a71018b91ecd9db0d91950efa63441b42cfdd6), added independent recovery-suffix checks, explicit cap audit, and equivalent lint-oriented list unpacking; training semantics unchanged. Published source blobs strategy_world.py 4b22d99ec7a9985ccb3e9a15877ab5756481cb4e, strategy.py 9452d1118e4ad59bcce43e2e027cd32ce6a05494 and strategy_baselines.py daf96d5862c831b9ef1aaffc45736d046d968efe match local files. Initial workers elapsed 28.34–29.19 seconds; extension 60.55–61.82 seconds, up to four concurrent one-thread processes. No raw outputs, weights or production data committed. Previous SYNVAL-13 hosted general CI and dedicated smoke passed. Local Ruff unavailable, full repository pytest not run locally; new hosted checks pending.

Limitations: two related public resource games, same test worlds across seeds, symbolic vocabulary, small model, different direct-mode exposure, no same-length sham, post-hoc larger cap and stronger heuristic control, no actual game narrative/Lean or general-language retention evaluation, no evaluation of auxiliary query inference itself. Findings concern the entire tested curricula and common direct policy, not universal value per synthetic token.
