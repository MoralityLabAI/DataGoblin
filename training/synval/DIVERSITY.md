# SYNVAL-16: error-replay dose and diversity

29 November 2026. Public offline development study; six new pilot checkpoints, consume and recharge seeds 1300–1302, thirteen continuation policies per checkpoint, 78 continuation trajectories and 156 measurement rows. All six pilots pass the prespecified development gate, and all measurement rows pass budget and repetition audits. Separate two-family smoke: 26 rows. CPU PyTorch 2.10.0+cpu, no paid inference or production checkpoint changes.

## Question and frozen design

SYNVAL-15 found that 50% actual-mistake replay harmed closed-loop reward, but its selected-context distribution was much narrower than uniform replay. Test whether smaller doses help, whether selection of erroneous contexts is harmful even at identical repetition, and whether independently verified novel analogues alleviate the harm.

Use the exact SYNVAL-14 environment, independent Bellman/exhaustive solver agreement, symbolic GRU next-token interface and original length-1–4 training partition. Same two related resource-game families (consume and recharge). Every pilot trains only on verified optimal actions to 1,572,864 processed positions. Gate: L4 development reward >=85% of optimum and L6 development reward >= one-step greedy. Run all seeds, record gate failures rather than silently dropping them. All six pass; L4/L6 development reward (%):

| Family | Seed 1300 | Seed 1301 | Seed 1302 |
| --- | --- | --- | --- |
| consume | 92.99 / 79.35 | 94.20 / 89.52 | 94.67 / 86.82 |
| recharge | 96.40 / 94.19 | 97.26 / 92.49 | 96.14 / 92.76 |

Collect frozen-pilot errors via actual legal-action rollouts on every L4 training world and all initial budgets, exactly as in SYNVAL-15. Invalid actions terminate collection. Only actual visited prompts whose remaining complete offer words are present in the designated original train pool are eligible for original error replay. Oracle verifies labels, not a teacher. No actual errors at L1 in the six full runs. Original deduplicated error pool sizes by length L2/L3/L4:

| Family | Seed 1300 | Seed 1301 | Seed 1302 |
| --- | --- | --- | --- |
| consume | 44 / 47 / 415 | 40 / 58 / 436 | 32 / 61 / 396 |
| recharge | 13 / 54 / 335 | 11 / 55 / 308 | 15 / 47 / 331 |

Each continuation copies the same pilot weights and starts a fresh AdamW (.003), preserving the original full next-token loss, batch 64 and cyclic training length 1–4. At every update draw 64 uniform original training records with a common paired RNG. In the nonuniform arms replace the final d records by selected examples with replacement; d=4,8,16,32 (nominal 6.25%,12.5%,25%,50%). If a selected pool is empty, retain the corresponding uniform examples instead. This fallback differs from SYNVAL-15's visited-state fallback. Same optimizer step count, input tokens, examples, completion targets and query syntax across every arm; no auxiliary rationale tokens.

## Selection controls

- Uniform: all 64 uniform, no replacements.
- Mistake: uniformly sample the frozen, deduplicated original error pool at the current length.
- Matched: for each original-error index, draw a distinct original training context matched on deterministic optimal action token and whether take is immediately affordable. Prefer non-error contexts; if the stratum is exhausted, allow overlap and log it. All full runs have zero overlap in every length. A non-error-pool record need not have been visited by the pilot, so this is not a certified correct-prediction control. It is a size-, action-, immediate-legality- and repetition-matched random subset. The shared auxiliary RNG draws the exact same rank sequence as mistake replay at a given dose. The audit requires identical selected-rank histogram, distinct count, max repetitions and sum of squared counts; the common uniform portion can still overlap either pool and is not included in these statistics.
- Analogue: mix the original error pool with verified novel errors. For every L3/L4 error, propose at most 16 single-offer mutations of a later offer while preserving the initial budget and first offer. Accept at most four per source error, requiring same first-action feasibility, set of optimal first actions and tie-broken oracle action; independent exhaustive enumeration must agree with Bellman recursion. Candidate complete words must be absent from all original train/calibration/test pools at that length. Deduplicate by new word and initial budget. Query the frozen pilot on candidates and retain only actual errors (including invalid outputs). No new L1/L2 worlds because these smaller finite spaces were already exhaustively partitioned. All L2 replay in this arm is original mistakes. This is an expanded *error-conditioned* training distribution, not a pure intervention on diversity; the new examples are close local mutations of prior errors. Distinct context counts are per checkpoint, not independently generated world-family counts.

The selected tail receives exactly the same number of examples at each dose across the three selectors, including the same empty-pool fallback. At 262144 cap there are 410 updates, 26240 records and 52480 completion targets. L1 occurs 103 updates, so 307 updates have nonempty selected pools in all full runs: realized selected counts 1228/2456/4912/9824; effective fractions 4.68/9.36/18.72/37.44% of training records, rather than the nominal doses. At 131072 cap, actual 131008 tokens, 205 updates, 13120 records and 26240 completion targets; 153 nonempty-pool updates. Each run observes both marks on the same trajectory. Training quotas intentionally permit repeated presentations as an experimental treatment on public toy data; do not treat them as satisfying the real curriculum's presentation limits.

## Assessment and collection cost

Reuse original L4 assessment as a retention diagnostic. L6 uses 128 distinct new worlds excluded from all SYNVAL-14 L6 partitions and SYNVAL-15 L6 assessment. L8 uses 64 distinct new worlds excluded from SYNVAL-15 L8 assessment. Include all six budgets per world; long test contexts 768 and 384 per family/checkpoint. Whole words at long assessment lengths never enter training. All worlds are public deterministic fixtures; shorter suffix overlap is possible. No independent-world-family or private benchmark claim. Score closed-loop reward using the model's actual actions, resource update and format/legality checks. Invalid actions terminate reward, while accounting retains scheduled query costs. Sum reward divided by summed exact optimal reward within each checkpoint, then average checkpoints equally. Every inference policy uses the same direct interface. First-action, action-flip and legality diagnostics are retained in raw local reports; primary outcome here is realized reward.

Collection across six pilots: 110432 model queries, 1104602 recurrent input positions, 5111 error visits, 87 invalid visits, 28414 out-of-pool suffix visits excluded. Analogue generation: 26769 candidate proposals, 22308 candidate dual-oracle checks (excluding source-error rechecks), 8967 eligible model queries and 114645 model positions; 6143 retained novel error contexts (520 L3 and 5623 L4 across checkpoints, 68.51% of eligible candidates). Total model queries for collection and analogue filtering 119399, total recurrent positions 1219247; generated tokens 238798. Costs are extra to training; no teacher token cost, no separately measured simulator FLOPs or cost normalization. Uniform does not need the collection. The matched arm is a diagnostic control that uses the observed error pool to match counts. Total pilot training 9437184 processed positions, continuations 20447232, total 29884416 (not including collection, generation, verification or evaluation). All comparisons match training counts, not total campaign cost.

## Results

Percentage of optimum reward, equal mean across six paired checkpoints. Pilot L4/L6/L8 = 95.626/87.859/86.348.

| Selector | Nominal dose | 131k L4 | L6 | L8 | 262k L4 | L6 | L8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 0 | 92.184 | 84.514 | 83.372 | 92.348 | 84.878 | 83.588 |
| mistake | 6.25 | 93.829 | 86.359 | 85.619 | 94.219 | 86.272 | 85.299 |
| mistake | 12.5 | 94.050 | 86.771 | 86.246 | 92.970 | 85.535 | 83.853 |
| mistake | 25 | 91.738 | 84.672 | 82.791 | 92.172 | 84.517 | 82.913 |
| mistake | 50 | 87.993 | 80.593 | 77.547 | 88.445 | 80.323 | 76.269 |
| matched | 6.25 | 92.808 | 85.956 | 84.435 | 93.182 | 85.751 | 84.681 |
| matched | 12.5 | 93.051 | 85.742 | 85.003 | 93.290 | 85.070 | 83.585 |
| matched | 25 | 90.617 | 84.465 | 83.792 | 91.615 | 85.173 | 85.068 |
| matched | 50 | 91.492 | 84.787 | 83.935 | 92.706 | 85.445 | 83.252 |
| analogue | 6.25 | 93.442 | 86.970 | 86.409 | 91.880 | 84.031 | 82.562 |
| analogue | 12.5 | 93.174 | 86.019 | 84.184 | 92.191 | 84.968 | 83.995 |
| analogue | 25 | 91.533 | 84.124 | 82.767 | 89.323 | 81.698 | 78.769 |
| analogue | 50 | 86.381 | 79.183 | 76.980 | 87.891 | 78.417 | 75.066 |

Final-cap L6 by family:

| Selector/dose | Consume | Recharge |
| --- | ---: | ---: |
| pilot | 83.446 | 92.272 |
| uniform | 81.623 | 88.132 |
| mistake 6.25 | 81.084 | 91.459 |
| mistake 12.5 | 80.395 | 90.676 |
| mistake 25 | 79.391 | 89.643 |
| mistake 50 | 72.558 | 88.087 |
| matched 6.25 | 82.791 | 88.712 |
| matched 12.5 | 80.449 | 89.692 |
| matched 25 | 81.855 | 88.492 |
| matched 50 | 81.023 | 89.867 |
| analogue 6.25 | 77.521 | 90.541 |
| analogue 12.5 | 78.770 | 91.166 |
| analogue 25 | 75.835 | 87.561 |
| analogue 50 | 71.158 | 85.675 |

At final cap, 6.25% mistake beats uniform macro L6 by 1.394 pp (4/6 wins) and matched by .520 pp (4/6 wins). Its L8 gain vs matched is .618 pp (4/6 wins). The low-dose advantage over uniform is concentrated in recharge; consume mean falls. Every L6 continuation mean is below the original pilot at both budget marks. Best observed L8 at 131k (analogue 6.25) is only .061 pp above pilot. Do not select a production dose from this public grid or treat relative improvement over a degraded uniform comparator as net learning.

Final cap mistake minus repetition-matched control (pp), seed order consume 1300–1302 then recharge 1300–1302:

| Dose | L6 | L8 |
| --- | --- | --- |
| 6.25 | -1.97,-3.60,+.45,+2.30,+4.83,+1.11 | -4.86,-1.55,+.43,+1.45,+7.69,+.55 |
| 12.5 | -2.05,+2.72,-.84,+1.90,+1.97,-.92 | -2.63,+2.05,-2.49,+2.02,+4.71,-2.05 |
| 25 | 0.00,-7.47,+.08,+2.77,-.02,+.71 | -.58,-9.12,-2.16,+2.43,-2.60,-.90 |
| 50 | -10.22,-5.92,-9.26,-.23,-5.02,-.09 | -9.91,-5.44,-14.59,-.23,-6.71,-5.01 |

At 50% nominal dose, mistake loses to matched on every pair for L6 and L8: mean -5.122/-6.982 pp. Thus high selected-record repetition alone does not explain the difference between those two arms. Matching does not equalize all prompt features or task difficulty. Novel-error expansion does not rescue high-dose performance, but changes the error distribution and leaves L2 unchanged.

## Repetition diagnostic

At final cap, per-checkpoint mean selected-context counts, max presentations of one selected context, and effective support ESS=(sum counts)^2/sum(counts^2). Excludes the common uniform portion and empty-pool fallback.

| Selector | Dose | Selected | Distinct | Max | ESS | Novel selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mistake or matched | 6.25 | 1228 | 323.2 | 29.5 | 124.6 | 0 |
| mistake or matched | 12.5 | 2456 | 404.3 | 56.5 | 131.2 | 0 |
| mistake or matched | 25 | 4912 | 444.8 | 104.5 | 135.7 | 0 |
| mistake or matched | 50 | 9824 | 449.7 | 197.7 | 137.9 | 0 |
| analogue | 6.25 | 1228 | 510.7 | 29.5 | 157.8 | 543.3 |
| analogue | 12.5 | 2456 | 766.5 | 56.5 | 169.1 | 1076.7 |
| analogue | 25 | 4912 | 1082.2 | 104.5 | 176.6 | 2163.5 |
| analogue | 50 | 9824 | 1348.8 | 197.7 | 181.1 | 4358.5 |

At dose 50, L2 uses 3296 selected presentations for only 25.83 distinct contexts per checkpoint (ESS 25.59), identical in all three selector arms. Original error L3/L4 support 53.67/370.17 versus expanded 140.33/1182.67. Expansion improves L3/L4 coverage, but the most concentrated L2 pool still dominates overall repetition. No pure isolation of the effect of increased diversity or independent novel world families. No statistical significance claim with three seeds per closely related family.

## Planner controls

Re-evaluate nonlearned receding-horizon planners on the new long pools. Reward (% optimum):

| Control | Consume L6 | Recharge L6 | Mean L6 | Consume L8 | Recharge L8 | Mean L8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| depth1 | 70.5304 | 80.3062 | 75.4183 | 66.3784 | 80.2865 | 73.3325 |
| depth2 | 81.3844 | 91.2676 | 86.3260 | 75.0991 | 90.5579 | 82.8285 |
| depth3 | 90.5386 | 94.3907 | 92.4647 | 84.0000 | 92.9891 | 88.4946 |
| exact | 100 | 100 | 100 | 100 | 100 | 100 |

Pilot beats depth2 macro on both lengths but trails depth3. No continuation beats depth3; the best final-cap L6 continuation is just below depth2. Planner controls have exact world mechanics and are not matched to neural inference FLOPs.

## Decision

Preserve a uniform base, include a no-update checkpoint comparator and evaluate retention before selecting more training data. Low-dose repair is a plausible experimental candidate; high doses are contraindicated in these public fixtures. The matched control weakens a repetition-only explanation. Diversify beyond local error mutations, cap per-context and per-root presentations, and separate benefits of changed optimizer state, learning rate and supervision. In the next study freeze candidate selection on training-only errors, tune stop/step size on a separate development set and test once on disjoint long words; compare fresh AdamW, smaller learning rates, retained optimizer state if available, and no-update or rollback controls under a fixed budget. Test new independently generated world families before any production change. Real DataGoblin admission needs source/rights custody, actual tokenizer counts, real checkpoints, independent verifiers and general-language retention.

## Reproduce

From repository root:
```sh
for f in consume recharge; do
  for s in 1300 1301 1302; do
    python training/synval/diversity.py --family "$f" --seed "$s" > "/tmp/synval16-$f-$s.json"
  done
  python training/synval/diversity.py --family "$f" --seed 90 --pilot-cap 2048 --caps 2048
done
```

Planner controls reproduced locally with diversity.new_test and strategy_baselines.assess at depths 1/2/3/8. All six full jobs exited zero, 156/156 rows independently re-audited, including exact step/processed/completion counts, matched selected-rank histogram and metric range checks. Both smoke runs passed 13 rows each; their tiny pilots failed competence explicitly and some smoke matched-control strata required logged overlap. No full-run overlap. Python compilation passed. Final local source blob 9e572444a5ae93b27f17a50883b1bd2173daa264 equals staged Git source. Prior sources verified against master by blob hash: mistakes.py 7f36fe00c30524af1c4862423f87ff1fdcc78363; strategy.py 9452d1118e4ad59bcce43e2e027cd32ce6a05494; strategy_world.py 4b22d99ec7a9985ccb3e9a15877ab5756481cb4e; strategy_baselines.py daf96d5862c831b9ef1aaffc45736d046d968efe. Main workers elapsed 35.00–38.21 s, up to four concurrently, not CPU time. Previous hosted general CI and SYNVAL smoke passed. Full repo pytest and Ruff not run locally; new hosted checks pending. No weights, raw generated runs, private roots or production configuration committed.
