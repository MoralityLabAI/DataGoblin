# SYNVAL-18: budgeted sequential data valuation

Public CPU development study, 29 November 2026. Six new pilot checkpoints (consume/recharge, seeds 1500–1502), six policy outcomes per checkpoint, 36 audited final assessments. Both six-row smoke runs passed. No paid inference, external teachers, GPU work or production model changes.

## Protocol

Reuse SYNVAL-14 through 17's two related finite resource games, independently checked Bellman and exhaustive action enumeration, 23,763-parameter symbolic autoregressive GRU and original length-1–4 training pools. Train each decision-only pilot to 1,572,864 processed positions with AdamW lr .003; retain optimizer state. Require original development L4 reward >=85% of optimum and L6 reward >= greedy. All six pilots pass:

| Family/seed | Gate L4 reward % | Gate L6 reward % |
| --- | ---: | ---: |
| consume 1500 | 91.3912 | 75.1401 |
| consume 1501 | 93.0192 | 84.6234 |
| consume 1502 | 93.8826 | 89.5829 |
| recharge 1500 | 96.3597 | 81.6992 |
| recharge 1501 | 97.1346 | 91.7306 |
| recharge 1502 | 96.3237 | 93.7193 |

The prior results motivated a fixed continuation recipe: carried AdamW, lr .0003, uniform or nominal 6.25% actual-error replay (four examples per batch of 64). These design settings are fixed for the new seeds, not selected from their final test. Cycle training lengths 1–4 from length 1, use paired original-example and error-index streams, same full next-token loss and direct-action serialization. Every branch starts from identical pilot weights and a deep copy of the pilot optimizer. Subsequent blocks preserve that branch's optimizer and RNG state. An empty error pool falls back to uniform examples. No L1 errors were found in these full pilots; actual low-dose replacement is approximately 4.68% of records over full length cycles.

The small collector samples 64 original L4 training offer words and all six budgets per word. Execute actual pilot actions, terminating on invalid outputs. For each visited prompt independently check both action values and optimum; admit a corrected error only if its complete prompt exists in the original designated training pool. All contexts excluded from the pool remain outside training. Deduplicate admitted errors. This reduces collection costs but also narrows the selected pool; it does not enforce real-corpus per-root presentation caps. Per-seed error support L2/L3/L4: consume 9/3/59, 10/9/32, 10/6/34; recharge 1/5/39, 3/4/22, 6/5/37. No externally generated repairs.

## Budgets and controller

One processed training position, including its forward/backward work, and one recurrent inference input position each count as one symbolic accounting unit. Hard continuation cap 262,144 units per policy, excluding the common pilot, original qualification gate, offline dataset construction and final evaluation. This is a model-position cap, not matched FLOPs, backward-weighted compute, latency or money. Exact oracle verification contexts are reported separately; solver work and time are not converted into model positions.

Screening uses 16 L4 development offer words and 16 new L6 development offer words, all six budgets per word. Each complete score includes first-action and rollout evaluation, charging 96*(13+40) + 96*(17+72) = 13,632 recurrent positions, 1,152 model queries and 2,304 generated tokens. Selection sees L4 and L6 development reward only. L6 final assessment has 128 different new worlds; L8 final assessment has 64 new worlds; all six budgets each. The L6 pools exclude SYNVAL-14's original L6 partitions and the previously used L6 dev/test worlds in SYNVAL-15 through 17. L8 excludes previously assessed L8 worlds in SYNVAL-15 through 17. L4 uses the original disjoint assessment. New words and their budgets remain grouped by complete offer word; smaller suffixes may overlap training. All new labels checked independently. These are fresh public worlds and seeds within two existing related families, not independent-family confirmation.

Compare:
- no_update: unchanged pilot, no continuation cost.
- fixed_uniform: fill the cap with uniform updates at lr .0003, no extra development scoring.
- fixed_repair: pay small-collector positions, fill remaining cap with low-dose replay.
- seq_uniform: charge initial screen, train and score a 32-step uniform probe. Accept only if L4 development reward remains within 1 pp of original and L6 reward improves by >=0.2 pp over incumbent. If accepted, continue in 64-update blocks, charging the entire block and its screen. Retain the last accepted model; reject/stop at the first failed block. If even the probe fails, return the original.
- seq_dual: additionally pay collection cost and evaluate both uniform and low-dose 32-step probes. Choose the eligible higher L6 development reward (uniform on ties). Extend only the chosen branch in scored 64-update blocks, applying the same rollback rule. If both probes fail, return the original. Charge the discarded branch and rejected blocks. Do not start a complete probe set or block unless training plus its score fits the cap.
- uniform_at_dual_cost: fill as much as possible of the actual seq_dual charged expenditure with fixed uniform training; this retrospective cost-matching control has no access to final test outcomes.

Baseline scores and collection are physically shared across policies where applicable, but each applicable policy pays their full charge, as if deployed alone. All selection and stopping decisions are frozen before final-test scoring. No final score participates in rollback. The retained snapshot contains weights; the live branch carries its moments forward across accepted blocks. On stopping the runner returns the last retained weights and does not resume from the rejected optimizer state.

## Results

Percent of exact optimum realized reward, equal means across six checkpoints. Cost is training plus screen plus collection positions. A no-update model has zero additional policy cost, though common pretraining and final assessment are real work.

| Policy | Mean train positions | Mean screen positions | Mean collection positions | Mean total | L4 reward | L6 reward | L8 reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no_update | 0 | 0 | 0 | 0 | 94.3646 | 85.4635 | 80.9961 |
| fixed_uniform | 262144 | 0 | 0 | 262144 | 94.5936 | 84.6568 | 79.6002 |
| fixed_repair | 246784 | 0 | 15355.5 | 262139.5 | 95.4771 | 84.5620 | 78.8346 |
| seq_uniform | 47786.7 | 36352 | 0 | 84138.7 | 94.5360 | 85.4715 | 80.8370 |
| seq_dual | 68266.7 | 49984 | 15355.5 | 133606.2 | 95.2472 | 85.8882 | 81.0855 |
| uniform_at_dual_cost | 133024 | 0 | 0 | 133024 | 94.6597 | 84.3428 | 78.8723 |

The dual policy spends 50.97% of its cap on average. Compared with the full-cap uniform policy, L6 +1.2314 pp and L8 +1.4853 pp. Compared with uniform at its actual expenditure, L6 +1.5454 pp (6/6 wins), L8 +2.2132 pp (5/6 wins). Compared with the unchanged pilot, L6 +.4246 pp (3 wins, 3 ties), L8 +.0893 pp (1 win, 2 losses, 3 ties). The zero-update control remains especially economical. At these horizons no-update outperforms both fixed full-budget continuations on mean reward. L4 retention is maintained on average for every policy, and fixed repair leads L4; the ranking depends on which horizon is valued.

Paired dual minus cost-matched uniform (pp), seed order consume then recharge 1500–1502:
- L6: +.060, +.719, +6.915, +.697, +.184, +.697.
- L8: -.187, +1.909, +9.510, +.273, +.370, +1.404.

Dual minus original pilot:
- L6: +1.619, +.440, 0, 0, +.489, 0.
- L8: +1.161, -.449, 0, 0, -.176, 0.

The largest cost-matched advantage is an unchanged checkpoint avoiding a bad continuation (consume 1502), rather than improved competence from error data. All three selected nonzero branches use low-dose repair; the other three retain the original. Uniform sequential accepts nonzero continuation in only two cases. Every accepted checkpoint meets the development retention criterion; this design does not isolate the constraint's own contribution.

| Family/seed | Seq uniform retained steps | Seq uniform stop | Seq dual retained dose/steps | Seq dual stop | Dual total positions |
| --- | ---: | --- | --- | --- | ---: |
| consume 1500 | 0 | probe rejected | 4 / 32 | rollback | 151808 |
| consume 1501 | 160 | rollback | 4 / 32 | rollback | 151808 |
| consume 1502 | 0 | probe rejected | 0 / 0 | probe rejected | 97216 |
| recharge 1500 | 0 | probe rejected | 0 / 0 | probe rejected | 97189 |
| recharge 1501 | 32 | rollback | 4 / 96 | rollback | 206400 |
| recharge 1502 | 0 | probe rejected | 0 / 0 | probe rejected | 97216 |

Retained dual training totals 102400 positions across six checkpoints; total charged training 409600, plus 299904 screen and 92133 collection positions. Mean retained steps 26.67, mean retained selected error examples 80. The controller spends substantial work to decide whether to train. Its conservative early stopping can miss later recoveries, and 16-world screens can be noisy and repeatedly adapted to. No significance claim with six seeds and two related task families.

## Stronger controls and costs

Receding-horizon exact planners on the new assessment pools, mean reward percent, L4/L6/L8: greedy 84.8595/76.7553/70.6245; depth two 93.7282/86.8221/81.3934; depth three 98.2963/93.4578/88.4442; full planner 100/100/100. The dual controller remains below depth two at L6 and L8. These nonlearned planners use exact environment mechanics and are not inference-compute matched to the LM.

Actual error collection across pilots: 9213 model queries, 92133 recurrent input positions, 18426 generated tokens, 9213 dual-oracle contexts, 498 erroneous visits, one invalid visit, 2411 excluded suffix visits. All compared policy costs are incremental relative to the pilot. Physical training across the experiment: pilot 9437184 plus continuation 4548032 positions, total 13985216. Charged sequential screen counts: 16 uniform-policy screens and 22 dual-policy screens across all pilots; physical baseline reuse gives 32 screens (436224 positions) across both policies. Physical final test scoring: 36 policies * 160128 positions = 5764608, excluded from the selection cap and performed only after all choices are frozen. Other shared dataset construction, qualification, oracle solver work, actual time and memory also remain outside the cap. This is substantially smaller exploration in model-position accounting than the earlier 18-arm factorial search, but the different seeds and evaluation pools prevent an equal-performance savings claim across campaigns.

## Decision and next gate

The low-cost controller mostly avoids harmful updates, with a very small observed improvement over the untouched checkpoint. A useful curriculum selector should compare the marginal return of further training with stopping at zero additional training cost. Do not infer that low-dose repair is universally better than tuned uniform. For future work preregister uncertainty-aware acceptance and use repeated or fresh screens, presentation limits, and held-out independent generators. Test the same policy with cost-weighted backward/forward work and additional ordinary-language retention. Move beyond repeated small public resource-game families, particularly toward verified proof-state and real game-decision interfaces. No production curriculum weights or checkpoint updates authorized by this proxy.

## Reproduction and audit

From repository root with CPU PyTorch:
```sh
for f in consume recharge; do
  for s in 1500 1501 1502; do
    python training/synval/sequential.py --family "$f" --seed "$s"
  done
  python training/synval/sequential.py --family "$f" --seed 90 --pilot-cap 2048 --budget 8192 \
    --dev-roots 2 --collect-roots 2 --probe 2 --block 2
done
```

All six full jobs exited zero, 36/36 policy rows passed the embedded audit, then a separate local audit recomputed initial candidate choice, block acceptance, and identical final scores for no-update rollbacks. 12/12 smoke rows passed; smoke pilots intentionally fail qualification. Python compilation passed. Exact local source Git blob ecd7373ba3755a79be0d124b086f3b7271a6a3c9 equals staged source. Reused local source hashes matched master: retention.py 75c5a7817dc959f98f9673f890ffec4bd6a89e19, diversity.py 9e572444a5ae93b27f17a50883b1bd2173daa264, mistakes.py 7f36fe00c30524af1c4862423f87ff1fdcc78363, strategy.py 9452d1118e4ad59bcce43e2e027cd32ce6a05494, strategy_world.py 4b22d99ec7a9985ccb3e9a15877ab5756481cb4e, strategy_baselines.py daf96d5862c831b9ef1aaffc45736d046d968efe. Main workers elapsed 18.37–20.46 seconds, up to four concurrent one-thread CPU workers. Prior SYNVAL-17 hosted general CI and CPU smoke passed. Full repository pytest/Ruff not run locally; new hosted checks pending. Raw generated runs and weights remain outside git.
