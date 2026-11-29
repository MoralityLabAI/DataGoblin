# SYNVAL-03: Screening the value of verified synthetic traces

Public procedural development campaign, 29 November 2026. CPU PyTorch 2.10.0+cpu. 16 predeclared task specifications, 3 paired initialization seeds each, 48 endpoint pilot checkpoints, 192 audited continuation rows. Four concurrent one-thread workers took 83.09 / 54.52 / 78.65 / 60.81 seconds elapsed respectively (277.07 seconds summed elapsed, not CPU utilization); longest worker 83.09 seconds, excluding launch and aggregation. No GPU, paid APIs, external teacher generation or production checkpoints.

## Design and estimand

A task family is four deterministic functions on seven states. Use the original 5,319-parameter shared GRU architecture with 32-dimensional state and 16-dimensional operation embedding, batch 64, AdamW .003. Four blocks of four families (affine, permutation, lossy, mixed/relabelled); first two within each block calibrate the ridge model, last two assess it. The fixed family definitions and split appear in family_screen.py. A conjugate family relabels the states of a related calibration family; assessment specifications are unseen by the ridge fit, but algebraically related tasks are not independent. No claim of generalization to an unseen problem domain or private task family.

For each specification, split all 256 length-four operation skeletons by a common SHA256 ordering: 192 training, 32 diagnostic screen, 32 final assessment. Train on every starting state for each training skeleton. Both evaluation sets have 224 length-four examples and 7,168 length-eight examples (all ordered pairs of that set's 32 skeletons, seven starts each). Thus the two evaluation sets use disjoint length-four blocks; both use known operation rules, and can contain algebraically equivalent compositions. Direct scalar table iteration checked against separately implemented composition of maps at every prefix. Both implementations share the declared map definitions; this is a consistency check, not independent proof of the task specification.

For each family/seed train endpoint-only for 480 batches, then measure screening diagnostics without changing weights. Branch with fresh AdamW and a matched sample-stream prefix into 320 additional batches for each arm:
- endpoint: final answer only;
- full: all four correct state targets;
- uniform: endpoint on all rows, three prefix labels on a random half of rows in each batch;
- restart: all four correct labels from original same-seed initialization, discarding endpoint pilot weights. Restart is an additional-compute comparison, not a recommendation to reset a language model.

Warmup costs 30,720 labels, 153,600 input symbols, 122,880 recurrent visits per family/seed. Every continuation sees 20,480 examples, 102,400 input symbols and 81,920 visits; endpoint/full/uniform receive 20,480/81,920/51,200 labels respectively. These are state targets and input symbols, not LM tokenizer counts. Loss is mean over selected labels. Exact FLOPs not matched or profiled; loss selection and masking incur different overhead.

Primary target: family-mean length-eight final accuracy on the assessment skeletons. Gain = full minus endpoint continuation accuracy. Restart advantage = restart minus inherited full continuation at the same additional budget; it is a fixed-budget performance gap, not the censored first-passage recovery debt in 02c.

## Routing policies

Freeze the following before the campaign: select four of eight assessment families for full supervision, use endpoints for the remaining four. Rank either by diagnostic L4 minus L8 final accuracy (gap), or ascending diagnostic L8 accuracy (low_l8), or ridge predicted gain. Ridge uses p4, p8, first-state accuracy and L8 endpoint Brier score from the screening split; center/scale on eight calibration-family means, fit intercept and ridge penalty 4, target full-minus-endpoint gain on calibration-family assessment skeletons. No tuning on assessment-family outcomes. Each policy uses means from the three paired seeds to route at the family level; it is not an evaluation on fresh model seeds. Selection is simulated from measured counterfactual branches with independently trained family-specific models rather than a jointly trained mixed corpus. Compare a uniform mix at every family, exact expected accuracy across all 70 possible four-of-eight allocations, and a retrospective oracle with knowledge of assessment gains. Endpoint-all and full-all are different-budget references.

All routed/mixture policies spend per seed across eight assessment families 819,200 input symbols, 655,360 visits, 409,600 labels (163,840 endpoints + 245,760 prefixes). Endpoint-all uses 163,840 labels; full-all 655,360. The common diagnostic pilot is additional: across eight families per seed 1,228,800 symbols and 245,760 endpoint labels. The pilot is not free, and the study does not establish end-to-end savings over training with no pilot.

## Results

All numbers percentages (except noted). Pilot L4 and L8 use screening skeletons; base and branch accuracy use disjoint assessment skeletons, L8. Gain and restart gap in percentage points. C = calibrate, A = assess. Averages over three paired seeds.

| Family | Split | Pilot L4 | Pilot L8 | Gap | Base L8 | Endpoint | Full | Uniform | Restart | Gain | Restart gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| additive | C | 99.26 | 1.11 | 98.15 | 0.58 | 0.17 | 19.36 | 10.88 | 84.99 | 19.20 | 65.62 |
| affine_original | C | 47.77 | 16.40 | 31.37 | 15.23 | 15.35 | 38.84 | 21.63 | 89.55 | 23.49 | 50.71 |
| multiplicative | A | 51.49 | 14.29 | 37.20 | 14.29 | 14.29 | 41.58 | 20.69 | 96.16 | 27.30 | 54.58 |
| affine_mixed | A | 92.26 | 15.80 | 76.46 | 16.19 | 16.61 | 64.16 | 37.26 | 94.95 | 47.55 | 30.79 |
| swap_cycle | C | 100.00 | 97.16 | 2.84 | 95.41 | 99.89 | 99.73 | 99.81 | 98.64 | -0.16 | -1.10 |
| random_perm_a | C | 25.15 | 13.90 | 11.24 | 14.73 | 14.83 | 76.22 | 68.25 | 95.23 | 61.38 | 19.01 |
| dihedral | A | 99.26 | 92.87 | 6.39 | 88.90 | 90.76 | 57.31 | 75.39 | 98.27 | -33.44 | 40.96 |
| random_perm_b | A | 25.45 | 15.61 | 9.84 | 15.63 | 24.70 | 85.87 | 85.42 | 98.62 | 61.17 | 12.75 |
| clamp | C | 100.00 | 99.87 | 0.13 | 99.94 | 100.00 | 99.98 | 99.98 | 99.98 | -0.02 | 0.00 |
| reset_mix | C | 92.86 | 94.96 | -2.11 | 98.63 | 98.39 | 99.54 | 99.44 | 99.45 | 1.16 | -0.10 |
| fold | A | 99.85 | 94.75 | 5.10 | 94.92 | 98.98 | 99.67 | 99.78 | 99.75 | 0.70 | 0.07 |
| random_maps | A | 99.55 | 99.67 | -0.11 | 99.25 | 99.77 | 100.00 | 100.00 | 99.92 | 0.22 | -0.07 |
| conjugate_affine | C | 44.35 | 14.99 | 29.35 | 15.23 | 15.38 | 36.73 | 22.17 | 91.29 | 21.35 | 54.56 |
| conditional | C | 99.85 | 98.89 | 0.96 | 98.19 | 99.63 | 99.91 | 99.89 | 98.90 | 0.28 | -1.01 |
| conjugate_add | A | 99.70 | 0.34 | 99.36 | 1.19 | 1.36 | 13.96 | 0.21 | 72.69 | 12.60 | 58.73 |
| mixed_maps | A | 100.00 | 91.56 | 8.44 | 92.22 | 96.77 | 96.97 | 97.31 | 98.77 | 0.20 | 1.80 |

Rounding the displayed components can differ by 0.01 pp from separately rounded differences.

## Allocation results

| Policy | L8 family mean | Labels per seed | Selected families (full) |
| --- | ---: | ---: | --- |
| Gap | 73.98% | 409600 | conjugate_add, affine_mixed, multiplicative, random_perm_b |
| Low L8 | 73.98% | 409600 | same four, different ranking |
| Retrospective oracle | 73.98% | 409600 | same four |
| Uniform | 64.51% | 409600 | half prefix exposure within each |
| Ridge | 63.86% | 409600 | random_perm_b, multiplicative, conjugate_add, dihedral |
| Random expected | 62.67% | 409600 | uniformly sampled four-of-eight |
| Endpoint-all | 55.40% | 163840 | none |
| Full-all | 69.94% | 655360 | all eight |

Gap/low-L8 policy vs uniform by seed: +8.82, +9.31, +10.30 pp. Ridge vs uniform: -2.77, +2.54, -1.72 pp. These are descriptive paired differences using the same selected families for each seed; selection uses seed-averaged pilot diagnostics. Across all 70 random allocation combinations, mean 62.67%, range 51.36–73.98%, population SD 5.32 pp (computed from family means). The four-family screening rule reaches the retrospective best in this small suite. It outperforms full-all by 4.04 pp while using 37.5% fewer continuation targets because full supervision damages the dihedral family in this checkpoint/optimization regime. Do not imply this oracle match generalizes to larger suites.

Pearson correlations on eight assessment families:

| Diagnostic | Trace gain | Restart advantage |
| --- | ---: | ---: |
| Gap | .348 | .702 |
| Pilot L8 accuracy | -.750 | -.667 |
| Ridge predicted gain | .603 | .561 |

Large gap measures inability to generalize from apparently successful short sequences, but low absolute L8 catches the weak random permutation student too. The gap and low-L8 rankings coincide only at the top-four cutoff in this suite. The learned model misses affine_mixed and allocates to dihedral, which has a negative marginal trace gain. A complex predictor should earn its cost on new families rather than being tuned on these eight outcomes.

## Implications

- Trace supervision can be valuable, neutral, or harmful after endpoint training. Both the marginal trace gain and restart advantage are checkpoint- and family-dependent.
- A large extrapolation gap is a candidate diagnostic for recovery difficulty, not a sufficient statistic. Conjugate_add has a very large gap and relatively small marginal trace gain at the tested repair budget, while random_perm_b has a small gap because familiar-length performance is also weak, yet a large trace gain. Distinguish capacity to benefit from additional traces from ability to repair an already entrenched representation.
- Use a simple low-L8 or gap screen as the provisional routing baseline; preserve uniform mixed supervision as a comparator. In a real LM, costs include generating and independently verifying reasoning, sequence length, recurrence and the shared-model interaction between families. This experiment does not measure those.
- Next: predeclare additional transition systems with different state counts, sequence alphabets and algebraic classes, split whole algebraic equivalence groups (including conjugates) before fitting, and use new model seeds. Compare screening at 40/80/160/320 batches, include screening cost in the allocation objective, and run a real joint-corpus experiment rather than routing independent models. Reserve an external holdout for any final policy claim. Compare trace-density and label budget under an actual autoregressive token format before applying to Aleph.

## Reproduction and audit

```sh
python training/synval/family_screen.py --seeds 3 --warmup 480 --repair 320 > /tmp/synval03.json
```

The local run used four workers with --indices 0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15, then --combine on the resulting JSONs. 192/192 rows passed exact family/seed/arm coverage and input/label/visit budgets. Each dataset builder checked disjoint skeleton blocks and direct/composition replay agreement. Local Python compilation and a fresh 64-row smoke run (--seeds 1 --warmup 8 --repair 8) passed. The published source differs from the original executed source only in passing the aggregation subset explicitly to a helper for lint safety; reaggregation reproduced the full result object exactly excluding runtime. Git blob SHA of published version ee07cd9fdb9791f1c40b9cb8391a2e872ba05b56. Raw generated outputs remain outside git.

Previous dedicated SYNVAL and general pytest passed; previous repository-wide CI failed on an unused score import in localization.py, removed by this commit. Full repository pytest and Ruff not run locally; hosted CI needs to verify the update. Limits: only three seeds and eight assessment specifications, public development sets, common training split and related task families, shared source map definitions, no external replication, no formal inference, one proxy architecture, no mixed-family training, no actual language-model tokenization or paid-generation measurement.
