# SYNVAL-17: retention-constrained replay and optimization

29 November 2026. Public CPU development study. Six new pilots (consume/recharge, seeds 1400–1402), 18 continuation settings per pilot, 108 continuation trajectories. 324 continuation development marks plus six unchanged-pilot development measurements; 126 distinct final-assessment measurements after selection. Two 37-row smoke tests. All six main pilots passed the competence gate. No paid inference, external teachers or production checkpoint changes.

## Prespecified design

Reuse the independently checked SYNVAL-14 resource games, exact Bellman and exhaustive enumeration verifiers, symbolic GRU LM and length-1–4 original training pools. Pilot decision training follows the same sampled-record and loss protocol as strategy.train_arm, with the AdamW state retained: 1,572,864 processed positions, 2,458 updates, 314,624 action/EOS completion targets, lr .003 per pilot. Gate uses the original development L4 and L6 rewards: L4 >=85% optimum and L6 >= the one-step greedy heuristic. All six passed. Keep failures in reports, including the intentionally undertrained smoke pilots.

| Family/seed | Gate L4 reward | Gate L6 reward | Greedy L6 |
| --- | ---: | ---: | ---: |
| consume 1400 | 94.031 | 76.945 | 71.592 |
| consume 1401 | 92.255 | 86.180 | 71.592 |
| consume 1402 | 91.860 | 82.673 | 71.592 |
| recharge 1400 | 95.332 | 86.948 | 79.081 |
| recharge 1401 | 96.089 | 91.542 | 79.081 |
| recharge 1402 | 91.836 | 87.237 | 79.081 |

Collect actual frozen-pilot rollout errors using mistakes.collect, all L4 training contexts, actual actions and legality. Terminate collection on illegal actions; exclude suffixes outside the designated training pool. Deduplicate admitted errors by complete prompt, retain independently verified optimal-action labels. No observed L1 errors in full runs. Per-seed L2/L3/L4 error counts: consume 24/51/403, 41/71/538, 43/81/467; recharge 41/59/429, 20/55/349, 55/98/541.

Factorial continuation:
- optimizer: fresh AdamW, or carried pilot AdamW moments and time step with learning rate overwritten;
- learning rate: .003, .001, .0003;
- nominal mistake replay dose: 0, 4 or 32 examples of batch 64 (0%, 6.25%, 50%).

All continuations start from identical weights per pilot, cycle lengths 1–4 from length 1, and use common uniform-record and auxiliary-rank RNG streams. Draw 64 uniform examples; replace the selected tail with sampled original error contexts when nonempty. Otherwise keep uniform examples. With no L1 errors, actual dose is approximately three quarters of nominal; at step 410 there are 307 nonempty-pool steps, so low/high replace 1228/9824 records of 26240. All examples use identical direct-action serialization and the full shifted-token CE objective including prompt. No diversity-expansion arm in this factorial. Carry vs fresh isolates the state initialization under the same subsequent schedule and specified LR; continuation is not a literal uninterrupted pilot because sample stream, length phase and distribution may change.

Every branch has development marks:

| Updates | Processed positions | Completion targets |
| ---: | ---: | ---: |
| 32 | 20480 | 4096 |
| 128 | 81920 | 16384 |
| 410 | 262144 | 52480 |

At a given mark the training work counts match exactly across all arms. They are not exact hardware FLOPs or time. No-update has zero continuation cost and is an eligible selection candidate.

## Evaluation and selection custody

L4 development and test reuse their disjoint original partitions; L4 serves as retention on trained-length problems. L6 stopping development and final assessment each contain 128 complete offer words, with all six initial budgets, sampled with a new public RNG salt and disjoint from each other, all SYNVAL-14 L6 pools and the SYNVAL-15/16 L6 assessment pools. L8 final assessment contains 64 new words with all six budgets, excluding SYNVAL-15/16 L8 assessment. The other 64 sampled L8 words are held aside and never used for selection. No L6/L8 words enter model training. All worlds are public and the two related families and seeds share offer words; shorter suffix overlap remains possible. Independent solver agreement is checked. Evaluate closed-loop reward ratio with actual model actions; no oracle repairs at inference.

For each pilot, before any final-test scoring, select from the 55 candidates (unchanged pilot plus 54 branch marks) using maximum L6 development realized reward, breaking ties by fewer training positions then fixed enumeration order. Retention rule restricts eligibility to L4 development reward >= pilot L4 reward minus .01 absolute. Compare unconstrained development selection and separately constrained selection within each dose (no-update remains eligible in all dose-specific choices). Freeze the chosen indices; score their union and all 18 terminal marks on final test. No L8 development outcomes enter selection. This is a development-selected checkpoint search including stopping and hyperparameter choice; it is not an online early-stopping run or cost-matched to a single fixed setting. It does not estimate the isolated benefit of the constraint when the same candidates are selected.

## Fixed-budget results

Percent of exact optimum realized reward, equal means of six checkpoints, final 410 updates. Pilot test L4/L6/L8: 93.5067 / 86.4277 / 79.5105.

| AdamW | LR | Nominal dose | L4 | L6 | L8 | L6 wins vs pilot | L8 wins vs pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh | .003 | 0 | 90.0504 | 83.8874 | 77.3633 | 2 | 3 |
| fresh | .003 | 6.25 | 93.8546 | 86.9646 | 81.8412 | 3 | 3 |
| fresh | .003 | 50 | 91.0558 | 80.1930 | 72.7535 | 0 | 2 |
| fresh | .001 | 0 | 94.7269 | 87.6196 | 81.4536 | 3 | 3 |
| fresh | .001 | 6.25 | 95.5104 | 87.6858 | 81.8618 | 3 | 3 |
| fresh | .001 | 50 | 92.5015 | 81.5962 | 74.4644 | 1 | 2 |
| fresh | .0003 | 0 | 94.9674 | 87.7393 | 81.4603 | 4 | 4 |
| fresh | .0003 | 6.25 | 95.7815 | 88.2179 | 82.0560 | 5 | 6 |
| fresh | .0003 | 50 | 92.7610 | 84.1954 | 78.2834 | 2 | 2 |
| carry | .003 | 0 | 93.2866 | 86.1227 | 80.5727 | 2 | 3 |
| carry | .003 | 6.25 | 94.0028 | 86.4044 | 80.3670 | 3 | 3 |
| carry | .003 | 50 | 91.2728 | 79.2137 | 71.0348 | 1 | 1 |
| carry | .001 | 0 | 94.8183 | 87.7606 | 81.3265 | 3 | 3 |
| carry | .001 | 6.25 | 95.3643 | 87.6973 | 81.6514 | 4 | 4 |
| carry | .001 | 50 | 92.5370 | 81.7871 | 75.3039 | 2 | 2 |
| carry | .0003 | 0 | 95.1320 | 87.9670 | 81.5775 | 4 | 4 |
| carry | .0003 | 6.25 | 95.7517 | 88.3246 | 82.1359 | 5 | 5 |
| carry | .0003 | 50 | 92.8846 | 84.6254 | 79.0968 | 1 | 2 |

Low dose minus uniform, paired at identical LR/state, percentage points. Seed order consume 1400–1402, recharge 1400–1402:

| AdamW/LR | Mean L6 | Paired L6 | Mean L8 |
| --- | ---: | --- | ---: |
| fresh .003 | +3.0772 | +16.858,+.848,+1.151,-1.834,+.800,+.640 | +4.4779 |
| fresh .001 | +.0661 | +.747,-.545,+.121,-1.206,+.357,+.923 | +.4082 |
| fresh .0003 | +.4786 | +.747,-.202,+1.009,-.628,+.985,+.960 | +.5957 |
| carry .003 | +.2817 | -.020,-.606,-.121,-1.034,+1.514,+1.957 | -.2057 |
| carry .001 | -.0633 | +.464,-1.232,+.141,-.923,+.062,+1.108 | +.3249 |
| carry .0003 | +.3576 | +.464,+.121,+.182,-.074,+.455,+.997 | +.5584 |

Lower LR improves retention and long-horizon means for all tested doses in broad terms; the improvement also occurs for uniform replay. At .0003 low dose gives only ~0.36–0.48 pp L6 advantage over matched uniform, despite ~1.8–1.9 pp gains over no-update. The best fixed setting by retrospective L6 mean is carry .0003 low-dose, not a prospectively selected global recipe. The high-dose arm remains below pilot mean L6 under every setting. Carry improves some comparisons, particularly uniform at .003, but there is no universal advantage for carried state; do not attribute gains exclusively to semantic repair targets or moment retention.

Development retention-eligible branch marks out of 54 per optimizer/LR group (three doses x three marks x six seeds): fresh .003 29, .001 41, .0003 48; carry .003 29, .001 44, .0003 48. At terminal marks, both low rates and low doses generally meet the one-point dev retention criterion; high-dose marks remain less reliable.

## Development-selected checkpoints

Mean percent realized reward on final test. Dose rows are independent constrained searches restricted to that dose plus no-update. The selected-position column is the mean number of positions along the retained branch, not total search expenditure.

| Selection | Dev L4 | Dev L6 | Test L4 | Test L6 | Test L8 | Mean retained positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no update | 93.5672 | 85.9701 | 93.5067 | 86.4277 | 79.5105 | 0 |
| unconstrained | 94.8725 | 88.5282 | 95.4334 | 88.6974 | 83.1621 | 101717.3 |
| retention-constrained | 94.8725 | 88.5282 | 95.4334 | 88.6974 | 83.1621 | 101717.3 |
| uniform-only search | 94.7069 | 88.2929 | 94.8048 | 88.5453 | 82.3808 | 77824 |
| low-dose-only search | 94.8083 | 88.4337 | 95.1946 | 88.6282 | 83.3592 | 101717.3 |
| high-dose-only search | 94.0206 | 87.5709 | 94.3228 | 87.1297 | 81.1835 | 53930.7 |

Unconstrained and constrained select exactly the same candidates in all six pilots. The constraint is nonbinding for the selected maxima; this experiment cannot establish its incremental value. Final-test L6 difference selected vs pilot: -0.202,+1.958,+2.039,+3.471,+.677,+5.675 pp (5/6 wins); L8 +.353,+1.943,+3.993,+6.592,+.185,+8.844 pp (6/6). Mean +2.270 and +3.652 pp respectively. Selected low-dose-only search improves only .083 pp L6 over the uniform-only search, and .978 pp L8, while retaining more training positions. Neither search is an equal-end-to-end-cost comparison to the pilot. High-dose-only search selects unchanged pilot twice and small-LR settings on the other four; do not interpret its aggregate as high-dose fixed-budget benefit.

Selected global configurations (same constrained/unconstrained):
| Family/seed | AdamW | LR | Nominal dose | Updates |
| --- | --- | ---: | ---: | ---: |
| consume 1400 | fresh | .0003 | 6.25 | 410 |
| consume 1401 | fresh | .001 | 6.25 | 32 |
| consume 1402 | fresh | .003 | 0 | 128 |
| recharge 1400 | carry | .003 | 0 | 128 |
| recharge 1401 | carry | .0003 | 6.25 | 128 |
| recharge 1402 | fresh | .003 | 6.25 | 128 |

Four of six choose low-dose errors; two choose uniform. None choose high-dose. The optimal dose/rate/state/stopping mark is not constant across checkpoints. Six seeds and two related public games do not establish statistical generality; the global selections are made on development data but the experimental hyperparameter grid itself reflects the earlier public SYNVAL findings.

## Cost and limitations

Pilot training: 9,437,184 positions. All continuation branches: 28,311,552, total training 37,748,736. The full grid costs 4,718,592 continuation positions per pilot; retained global branches total 610,304, but the search actually incurs every branch. Error collection: 110,291 direct queries, 1,103,437 input positions, 6,771 error visits, 161 invalid visits and 28,375 out-of-pool suffix visits. All labels are independently checked; simulator work not separately metered. Development and final scoring also consume model compute. From explicit query lengths and context counts, the 330 development scores cost 35,988,480 model positions including the separate first-action query; the 126 distinct final assessments cost 20,176,128. These counts exclude original pilot-gate scoring and data construction. This is therefore not a demonstrated compute-saving stopping method. The study reports an offline selection experiment and the possible savings on the retained branch, not actual early stopping of exploration.

Local full workers elapsed 47.99–58.58 seconds, up to four concurrent one-thread full workers; one short smoke ran concurrently at launch. Python compilation passed. All six full jobs completed and a separate local aggregate audit recomputed 330 development row keys and costs, 126 final-assessment keys, score ranges, and each frozen selection rule. Two 37-row smoke tests passed with deliberately failed gates. Final source blob 75c5a7817dc959f98f9673f890ffec4bd6a89e19 differs from executed blob e91611cd80bc9e9b6f382c4690f3c6a02f87b047 only by a shortened comment. Reused local sources verified against master: diversity, mistakes, strategy, strategy_world and strategy_baselines. Prior general hosted CI passed; prior dedicated smoke still in progress at publication check. No local repository-wide pytest or Ruff run. New hosted checks pending. No raw reports, checkpoints, secrets, private roots or production data committed.

## Decision and next gate

Do not assign intrinsic positive value to mistake replay from improvement against a weak, high-LR control. Compare against an optimization-tuned uniform arm, no-update and a carried-state arm. In this fixture a small dose and smaller LR are promising, but the marginal advantage over tuned uniform remains small; high-dose errors are consistently unattractive at full budget. The same policy must also be tested on new independent families and a real model with actual subword tokens, per-root repetition limits and general-language retention.

Next: use these 18-setting trajectories to predefine a cheaper sequential policy (e.g. start low LR, 32-step check, compare uniform and low-dose only, stop or roll back on held-out retention/utility). Freeze it before new seeds/families, limit exploration cost, and score its full-cost gain against fixed low-LR uniform and no-update. Include a stronger strategic control and independent replay/custody. No production weighting changes.
 
## Reproduce

```sh
for f in consume recharge; do
  for s in 1400 1401 1402; do
    python training/synval/retention.py --family "$f" --seed "$s" > "/tmp/synval17-$f-$s.json"
  done
  python training/synval/retention.py --family "$f" --seed 90 --pilot-cap 2048 --marks 2 4
done
```
