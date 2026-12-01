# SYNVAL-15: student-error replay versus uniform optimal-action replay

29 November 2026. Public offline development campaign. Two existing resource-game families, six new pilot checkpoints (three seeds 1200–1202 per family), seven continuation curricula and two measurement budgets. All six pilots qualified. 42 continuation trajectories, 84 audited measurement rows, 14 final-source smoke rows. CPU PyTorch 2.10.0+cpu, up to four one-thread workers; no paid or external model calls.

## Protocol

Reuse SYNVAL-14's consume and recharge resource games, exact Bellman solver, independent exhaustive action enumeration, symbolic direct-query LM (23,763 parameters), and original training and development partitions. The original generator validates its world contexts and recovery suffixes; this campaign additionally checks every candidate training query, every new assessment context, and excluded rollout suffixes against both solvers. No teacher-proposed outputs or externally generated narrative games. Apply the repository Agonist-02 selection protocol separately for actual worlds, including source-family holdouts and full-cost controls. No production admission.

Each seed/family trains the original decision-only curriculum to 1,572,864 processed tokens. Before examining continuation outcomes, require realized reward fraction >= .85 on L4 development worlds and >= the greedy baseline on L6 development worlds. All six passed. This gate establishes basic performance relative to a weak heuristic; it does not require beating two-step planning. The runner retains every seed, even failed gates in smoke or future sweeps. Pilot development L4 / L6 reward (% optimum) and L6 greedy:

| Family/seed | L4 | L6 | Greedy |
| --- | ---: | ---: | ---: |
| consume 1200 | 94.425 | 76.945 | 71.592 |
| consume 1201 | 94.993 | 86.512 | 71.592 |
| consume 1202 | 92.970 | 75.659 | 71.592 |
| recharge 1200 | 95.549 | 81.787 | 79.081 |
| recharge 1201 | 96.270 | 92.851 | 79.081 |
| recharge 1202 | 95.098 | 79.723 | 79.081 |

Use the frozen pilot to play every L4 training context (768 offer words × six budgets = 4608 starting states per model). Issue a DIRECT query at each actual visited state, execute its legal action, stop at invalid action/format. No oracle-corrected actions during collection. Classify an error if the emitted action is illegal, the output format invalid, or the exact action value below optimal value. The correction target is the deterministic oracle-optimal action. Deduplicate visited contexts by the complete serialized prompt. Admit a visited suffix only if its complete offer word and initial budget appear in the designated training pool for its remaining length. Contexts outside the pool are checked for collection accounting only; their records cannot enter selected replay. Recovery contexts are subsequently visited following a legal suboptimal action. Invalid actions terminate, so they have no post-error recovery examples. All candidate selection is frozen at the pilot; it is not adaptive DAgger or online RL.

Test pools: old disjoint L4 test worlds, fresh L6 128 distinct words explicitly excluded from all SYNVAL-14 L6 pools, fresh L8 64 words. Every word includes all six initial budgets (768,768,384 test contexts respectively). New worlds generated with separate fixed public salt; no words of lengths 6/8 in pilot or continuation training. Same test worlds across seeds/families; shorter suffixes may overlap training. Repeated budget variants and related game families are clustered evidence, not independent trial count. No hidden-family holdout.

## Replay policies

All seven arms branch from identical pilot weights within each seed/family with fresh AdamW .003. Same cyclic length schedule 1–4, batch size 64, identical 32 uniform base examples per step via paired RNG, 32 selected examples with replacement. Every example uses exactly the same DIRECT serialization and two completion targets (optimal action plus EOS). Full shifted-token LM loss including prompt. No trace-mode or Q-value-token exposure difference.

- uniform: remaining 32 also sampled uniformly from all training contexts at the current length.
- visited: remaining 32 sampled from the unique contexts actually visited in frozen-pilot rollouts.
- hard: sample all training contexts where both actions are legal and exact action values unequal. No model-error selection.
- mistake: sample observed erroneous contexts, corrected by oracle.
- regret: sample the same observed errors weighted by max(1, optimum minus chosen action value); invalid choices assigned zero value for this weighting.
- recovery: sample actual visited contexts following a legal mistake.
- counterfactual: sample 16 pairs with replacement, including both members. One member was an actual error with two legal actions and a unique optimum; the adjacent budget variant retains the same offers, both actions legal and opposite unique optimum. Both records must be in the train pool.

If a selected pool is empty, fall back to visited, then uniform; counterfactual first tries mistake. Actual fallback is counted. Every full pilot learns all L1 contexts sufficiently that no L1 error remains in collection. Counterfactual/mistake/regret consequently use visited at L1. Recovery has no L4 post-error contexts, so uses visited at L4. At final mark each arm sees 13,120 base and 13,120 selected examples. Mistake/regret/counterfactual select 9,824 actual policy examples and 3,296 visited fallback; recovery selects 9,856 recovery and 3,264 visited fallback. Uniform, visited and hard have no fallback. Some counterfactual pairs can recur or have both members in the error pool. The selected-example counts are not independent roots.

| Additional cap | Actual processed/shifted tokens | Updates | Examples | Completion targets |
| --- | ---: | ---: | ---: | ---: |
| 131072 | 131008 | 205 | 13120 | 26240 |
| 262144 | 262144 | 410 | 26240 | 52480 |

All compared arms match exactly on those quantities, including length exposure (the two marks are on one trajectory). Pilot total across six seeds 9,437,184 processed tokens; continuation total at final marks 11,010,048. Separate collection costs: 110,297 direct queries, 1,103,439 recurrent input positions, 220,594 generated tokens, 5,976 erroneous visits including 149 invalid visits, 28,370 suffix visits excluded from admission. Oracle labels are checked offline; exact simulator operation count and elapsed verification cost are not separately profiled. All arms have equal training counts, not equal end-to-end cost: uniform requires no collection, hard requires checked Q values, model-selected policies need additional rollouts. No FLOP or real-LLM equivalence claimed.

## Results

Equal checkpoint weighting, percentage of optimal realized closed-loop reward. All rollouts use the same direct query protocol, current actual budget, and remaining offers. Invalid output stops reward accumulation. First-action optimum allows legal ties. Total reward ratio is summed reward divided by summed exact optimum per checkpoint. Strong controls use receding-horizon exact planning, with mechanics supplied, and are not inference-compute matched.

| Policy | L4 initial/131k/262k | L6 initial/131k/262k | L8 initial/131k/262k |
| --- | --- | --- | --- |
| pilot | 94.895 / — / — | 82.118 / — / — | 73.148 / — / — |
| uniform | — / 94.279 / 94.679 | — / 82.804 / 83.097 | — / 75.697 / 74.875 |
| visited | — / 93.957 / 93.675 | — / 81.383 / 81.250 | — / 73.674 / 73.110 |
| hard | — / 94.939 / 94.397 | — / 82.702 / 83.895 | — / 74.553 / 77.259 |
| mistake | — / 89.792 / 90.284 | — / 74.531 / 76.037 | — / 65.800 / 66.932 |
| regret | — / 82.986 / 87.188 | — / 70.596 / 75.206 | — / 64.671 / 66.476 |
| recovery | — / 94.413 / 93.128 | — / 81.138 / 80.135 | — / 72.714 / 71.088 |
| counterfactual | — / 92.530 / 91.770 | — / 80.328 / 79.987 | — / 71.757 / 74.901 |
| greedy | 84.860 | 75.417 | 73.294 |
| depth 2 | 93.728 | 86.873 | 83.802 |
| depth 3 | 98.296 | 93.852 | 89.518 |
| exact | 100 | 100 | 100 |

Final-cap paired reward differences vs uniform, pp, ordered consume 1200–1202 then recharge 1200–1202:

| Policy | L6 | L8 |
| --- | --- | --- |
| visited | -1.526,-6.470,+1.546,+.099,-2.157,-2.576 | -2.525,-11.285,+2.219,+1.377,-.299,-.080 |
| hard | -3.174,+.407,+.427,+4.240,+.530,+2.354 | -2.563,-2.907,-3.060,+15.709,+2.016,+5.110 |
| mistake | -6.185,-13.713,-3.520,-3.587,-9.294,-6.064 | -5.853,-18.516,-3.711,-1.357,-11.697,-6.527 |
| regret | -4.761,-11.414,-18.759,-3.636,-10.699,+1.923 | -7.383,-10.252,-16.412,-.399,-18.463,+2.515 |
| recovery | -.834,-8.973,+.081,-3.525,+.296,-4.819 | -.268,-12.701,-6.542,-3.054,+4.571,-4.731 |
| counterfactual | -1.648,-6.734,-1.221,+.320,-4.092,-5.288 | -1.836,-12.586,+.344,+6.707,-4.930,+12.455 |

Mistake loses all six pairs at both long horizons and both measurement caps. Regret is usually worse; weighting does not rescue it. Oracle hard replay +.798 pp at L6, +2.384 at L8 (5/6 and 3/6 wins respectively). L8 hard benefit is concentrated in recharge: consume uniform 75.453 vs hard 72.609, recharge uniform 74.298 vs hard 81.910. No significance claim. No learned policy beats depth2 macro at either long horizon.

Final L6 behavior (%):
| Policy | Optimal first action | Hard first action | Both flip variants | Full optimal episodes | All actions legal |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 78.299 | 62.083 | 4.292 | 48.112 | 98.025 |
| visited | 75.781 | 57.319 | 4.157 | 43.294 | 99.371 |
| hard | 78.212 | 62.875 | 4.512 | 49.045 | 97.244 |
| mistake | 71.528 | 52.978 | 1.284 | 37.478 | 96.115 |
| regret | 73.524 | 55.160 | 3.277 | 38.021 | 96.766 |
| recovery | 74.240 | 56.486 | 1.859 | 41.688 | 98.372 |
| counterfactual | 77.387 | 60.153 | 8.315 | 42.860 | 97.374 |

Counterfactual replay approximately doubles paired flip success relative to uniform at L6; at L8 15.625 vs 6.25%, while reward is almost identical (74.901 vs 74.875). Pair sample counts L6 consume/recharge 47/29, L8 16/16; small and correlated. Pair metric may respond to targeted paired supervision without improving aggregate reward. It is not evidence of robust general counterfactual reasoning.

## Concentration diagnostic

Distinct selected contexts (not counting the identical uniform base), mean across seeds at 262144 cap:

| Policy | Selected records | Distinct contexts |
| --- | ---: | ---: |
| uniform | 13120 | 5733.3 |
| visited | 13120 | 3933.3 |
| hard | 13120 | 4441.3 |
| mistake | 13120 | 579.7 |
| regret | 13120 | 578.2 |
| recovery | 13120 | 2762.8 |
| counterfactual | 13120 | 752.3 |

The actual error pool is only 20–48 L2 contexts, 47–85 L3, and 355–480 L4; L1 empty in all seeds. Recovery L1/2/3 pools have 62–76 /257–291 /66–86 contexts respectively; L4 empty. Severe repeated-example concentration is a plausible explanation for the failure of mistake replay, but the design does not isolate concentration from conditional distribution, semantic difficulty, or label frequency. The chosen 50% quota is high. No conclusion that failure data is inherently harmful. This is selection from a finite pool with replacement, not newly generated diverse repairs.

Next predeclare a dose × diversity test: compare low mistake replay fractions (e.g. 6.25/12.5/25/50%), random training subsets matched to error-pool sizes and presentation histograms, and verified novel analogues of the errors with train-only world custody. Preserve uniform base, exact token/step/target counts, actual replay repetitions, collection cost, and independent world-family assessment. Test dynamically refreshed error pools and predicted Q policy improvement separately, including actual controller costs. No production weighting changes warranted.

## Reproduction and audit

```sh
for f in consume recharge; do
  for s in 1200 1201 1202; do
    python training/synval/mistakes.py --family "$f" --seed "$s" > "/tmp/mistakes-$f-$s.json"
  done
  python training/synval/mistakes.py --family "$f" --seed 90 --pilot-cap 2048 --caps 2048
done
```

All six full workers exited zero, 84/84 measurement rows passed coverage and exact matched budget assertions; 14/14 final-source smoke rows. Smoke reports gate failure explicitly because the training cap is tiny. Consume smoke replay matched all non-timing values exactly after whitespace-only cleanup and splitting the long audit assertion into two lines. Local executed original blob cc4974217008d6424c319096c70ea369bc293be2; final source 7f36fe00c30524af1c4862423f87ff1fdcc78363. Reused exact strategy.py / strategy_world.py / strategy_baselines.py blobs 9452d1118e4ad59bcce43e2e027cd32ce6a05494 / 4b22d99ec7a9985ccb3e9a15877ab5756481cb4e / daf96d5862c831b9ef1aaffc45736d046d968efe. Python compilation passed. Full workers elapsed 24.89–27.47 s, summed worker elapsed 157.54 s, up to four concurrently; not CPU-time or total wall-clock measurements. Previous hosted CI and smoke passed. Full repository pytest/Ruff not rerun locally; new hosted checks pending. No generated runs or checkpoints committed.

Limitations: two closely related synthetic public environments, six pilot seeds, modest model, fixed high selection quota, frozen errors, no matched-diversity control, no new independently generated repairs, no hidden-family holdout, no Lean or production model evidence. Do not treat these numbers as a universal value multiplier or actual training-corpus admission decision.
