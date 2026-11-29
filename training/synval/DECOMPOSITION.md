# SYNVAL-12: budgeted composition and calibrated inference routing

29 November 2026. Public CPU development experiment. Nine new checkpoints (S3 seeds 800–802, D5 seeds 810–812, D7 seeds 820–822), all pass the competence gate. 612 audited policy measurements, 68 per checkpoint. Two final-source smoke tests, 136 rows total, plus an exact non-timing replay of the 68-row S3 seed-800 report. No external teacher calls, GPU, production checkpoints or paid inference.

## Design

Use the SYNVAL-11 format-neutral direct-query LM, width 64, 24-dimensional embeddings, AdamW and uniform length-1–6 endpoint pretraining. S3 and D5 retain their prior operations. D7 is a new seven-state dihedral instance, cyclic addition and reflection mod 7; it shares the D5 algebraic construction but has a larger state space. Each family has independently trained models, not a shared cross-family LM or zero-shot rule transfer.

Pilot processed-token caps: S3 and D5 1,572,864 (actual 1,572,800 each); D7 3,145,728 (actual 3,145,664 each). The D7 larger pilot was chosen to accommodate its larger state space; cross-family pilot efficiency is not matched. Total pilot shifted input positions 18,873,792. Gate uses the existing prefix.py development-only L6/L8 strict accuracy thresholds and train-only suffix shortcut. All nine models achieve 100% L6 development strict accuracy. L8 by seed: S3 98.96/94.27/99.74%; D5 93.44/99.22/100%; D7 97.21/94.75/99.78%. No failed gate was omitted.

Calibration and test:
- Risk fit for lengths 1–2 uses known training queries; lengths 3–6 use train and development queries only.
- For lengths 7–24, deterministically sample up to 256 distinct binary operation words with a family/length-specific public RNG seed. First quarter fits risk, second quarter calibrates thresholds, remaining half assesses policy at lengths 8/12/16/24. All initial states are included. Fit, threshold and test words are disjoint within each length.
- L8 gate development comes from an older partition of the same finite 256 words and can overlap the new L8 policy test set. Treat L8 as a secondary public diagnostic, not an independently held-out gate assessment. L12, L16 and L24 words were absent from pilot training and gate qualification. All splits are public; algebraically equivalent words and shorter subwords can appear in multiple partitions.
- Test rows per length/checkpoint: 384 S3, 640 D5, 896 D7. Across nine checkpoints and four lengths this is 23,040 examples for a given common policy. Macro results average checkpoint means equally, then family means equally (three seeds each); do not treat correlated state variants as independent evidence.
- Oracle outputs are used for calibration correctness and final measurement only. Every inference query produces a state followed by EOS using unrestricted greedy next-token prediction; subsequent chunks receive the predicted state, never the verified one. Invalid intermediate format causes strict failure. The model executes all scheduled queries even on an invalid state, preserving the charged budget.

## Policies and accounting

For a problem of length L, a partition into k nonempty consecutive chunks consumes exactly L+4k recurrent input positions and generates 2k tokens, including EOS. Direct is k=1. Each new chunk reruns a query from scratch. The cost is a model-input accounting measure, not measured accelerator FLOPs, latency or end-to-end compute.

At each k=2,3,4 compare:
- balanced: chunk lengths differ by at most one, with earlier chunks taking the remainder;
- random: uniformly sampled distinct cut points for each example;
- length_dp: dynamic programming using a smoothed empirical direct-query correctness rate for each length;
- feature_dp: regularized logistic reliability prediction from input length, start state, operation ratio, switches, first/last operation and simple interactions. Fit on labeled query-correctness observations. No algebraic transition table or target state enters the selector features. At each chunk, condition on the actual predicted current state, choose a split maximizing estimated product of chunk success probabilities with exactly the remaining number of queries, and approximate future state uncertainty by averaging per-state predicted reliability. This is an external controller, not a learned LM planning head.

For a separate variable-query comparison, fallback uses balanced chunks with k=ceil(L/6) (2/2/3/4 at measured lengths). Fit per-length thresholds on the disjoint threshold-calibration sample to maximize direct acceptance subject to empirical strict correctness >=95% and at least 20 accepted examples; no acceptance if that criterion cannot be met. This is an empirical threshold, not a statistical guarantee.
- risk_pre: predict direct-query success from input features before model inference; choose direct or fallback. Hard per-example cap L+4k.
- confidence_post: always query directly, accept if valid and the product of state-token and EOS probabilities meets calibrated threshold; otherwise additionally execute fallback. Worst-case positions 2L+4(k+1).
- random controls accept the same number of test inputs, using no target labels; post-query random acceptance is restricted to valid direct outputs. These controls match the selected policy's realized cost, not a deployable independently fixed acceptance fraction.

Selective policies are scored by selecting between cached deterministic direct and fallback outputs, with exact counterfactual query and token charges; not measured as separate online executions. The fixed-query policies run all model queries. Scoring and routing cost are separate; the same model-position budget does not imply equal total computation.

## Main results

Strict accuracy in percent, mean across all nine checkpoints. Every fixed-k comparison has identical recurrent positions and generated token counts.

| Policy | L8* | L12 | L16 | L24 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 97.557 | 78.744 | 65.599 | 54.020 |
| Balanced 2 | 99.340 | 99.735 | 94.354 | 67.054 |
| Random 2 | 99.627 | 92.464 | 80.021 | 62.912 |
| Length DP 2 | 100.000 | 99.822 | 93.610 | 67.228 |
| Feature DP 2 | 99.893 | 99.602 | 94.530 | 70.297 |
| Balanced 3 | 100.000 | 98.791 | 99.884 | 92.677 |
| Random 3 | 99.878 | 98.095 | 90.146 | 70.722 |
| Length DP 3 | 100.000 | 100.000 | 99.777 | 91.839 |
| Feature DP 3 | 99.756 | 99.585 | 99.100 | 93.146 |
| Balanced 4 | 100.000 | 100.000 | 98.640 | 99.310 |
| Random 4 | 99.855 | 99.206 | 95.389 | 79.564 |
| Length DP 4 | 100.000 | 100.000 | 100.000 | 99.541 |
| Feature DP 4 | 99.971 | 99.625 | 99.325 | 99.024 |

*L8 overlaps pilot gate development as noted above.

L24 family means:

| Policy | S3 | D5 | D7 |
| --- | ---: | ---: | ---: |
| Direct | 53.385 | 56.667 | 52.009 |
| Balanced 2 | 58.854 | 74.635 | 67.671 |
| Feature DP 2 | 63.889 | 77.396 | 69.606 |
| Balanced 3 | 93.924 | 90.990 | 93.118 |
| Feature DP 3 | 94.444 | 92.135 | 92.857 |
| Balanced 4 | 98.524 | 100.000 | 99.405 |
| Length DP 4 | 99.219 | 100.000 | 99.405 |
| Feature DP 4 | 98.090 | 99.688 | 99.293 |

Feature DP minus balanced at L24/k2, in seed order S3 800–802, D5 810–812, D7 820–822: +5.469, -2.083, +11.719, +3.906, +3.281, +1.094, +1.004, +4.129, +0.670 pp. Mean +3.243 pp, 8/9 strict wins. At k3 mean +0.469 pp (3 wins, 4 ties); k4 -0.286 pp (0 wins, 3 ties). At L12 and L16 the adaptive improvements are small and inconsistent; the simpler fixed partition is a strong comparator. No inferential significance claim across these related public tasks.

## Stopping and cost

Each cell is mean strict accuracy (%) / mean recurrent positions per example. The random controls have exactly the corresponding selective policy's realized position count.

| Policy | L8* | L12 | L16 | L24 |
| --- | --- | --- | --- | --- |
| Direct | 97.557 / 12 | 78.744 / 16 | 65.599 / 20 | 54.020 / 28 |
| Balanced fallback | 99.340 / 16 | 99.735 / 20 | 99.884 / 28 | 99.310 / 40 |
| Risk pre | 98.462 / 12.470 | 98.238 / 18.938 | 99.248 / 27.140 | 98.392 / 38.666 |
| Risk pre random | 98.156 / 12.470 | 97.965 / 18.938 | 98.760 / 27.140 | 98.123 / 38.666 |
| Confidence post | 98.213 / 12.295 | 97.561 / 26.645 | 97.843 / 38.806 | 99.020 / 64.956 |
| Confidence post random | 97.644 / 12.295 | 95.732 / 26.645 | 94.945 / 38.806 | 98.297 / 64.956 |

Risk pre acceptance at L12/16/24: 26.55/10.76/11.12%; confidence post 46.77/32.83/7.61%. At L24 risk pre uses 3.667 queries (7.333 generated tokens) on average versus 4 queries (8 tokens) for always-four-chunks, with a -0.918 pp accuracy difference and 3.34% fewer model input positions. Post confidence averages 4.696 queries (9.391 generated tokens) and uses 62.39% more model positions than balanced fallback, with slightly lower accuracy. The observed 95% calibration criterion does not guarantee 95% accuracy or coverage on every test subgroup.

Calibration overhead: 66,915 model queries and 1,259,235 recurrent input positions across all nine models, including fitting and threshold calibration, excluding pilot and gate. Per checkpoint by family: S3 4,461 queries / 83,949 positions, D5 7,435 /139,915, D7 10,409 /195,881. Calibration elapsed .117–.325 seconds on the local CPU workers. The risk-based controller needs calibration data and its overhead must be amortized. At L24/k2, mean measured batched execution time across checkpoints is .0212 seconds balanced, .0311 feature DP, plus .1978 seconds for building the feature-risk table (shared across k in the actual sweep); length-only DP .0232 seconds. These are local batch timings at different family batch sizes with concurrent workers, not single-query latency or precise FLOP estimates. The learned two-chunk benefit therefore comes at an additional routing cost, not an established end-to-end efficiency gain.

## Decision

SYNVAL-11's composition result extends to new seeds and a larger dihedral state space: independently trained competent primitive-query LMs can reach high long-horizon accuracy via externally selected chunks. Length-only calibration and balanced chunking are strong simple baselines. Learned input-dependent segmentation improves tight-budget 24-operation accuracy on this suite, but does not dominate at higher query budgets and is more expensive to route. Pre-query risk routing offers modest input-position savings at a small accuracy cost on long problems; post-query fallback is unattractive at this regime. Keep primitive retention, actual generated tokens, model positions, calibration and controller costs separate. The study neither establishes autonomous planning nor a value multiplier for natural-language reasoning tokens.

Next: test compute-aware planning on actual task interfaces beyond related permutation groups, including bounded register machines, procedural games and verified proof subgoals. Compare a cheap length-aware fixed decomposition, adaptive search and a trained policy on disjoint task families. Meter real wall-clock/compute and include failure handling, amortized calibration and general-language retention before Aleph experiments.

## Reproduce and audit

Run from repository root with CPU PyTorch/NumPy:
```sh
for s in 800 801 802; do
  python training/synval/decompose.py --family s3 --seed "$s"
done
for s in 810 811 812; do
  python training/synval/decompose.py --family d5 --seed "$s"
done
for s in 820 821 822; do
  python training/synval/decompose.py --family d7 --seed "$s" --pilot-cap 3145728
done
python training/synval/decompose.py --family s3 --seed 90 --pilot-cap 2048 --smoke
python training/synval/decompose.py --family d7 --seed 90 --pilot-cap 2048 --smoke
```
Smoke explicitly bypasses competence qualification for accounting only. Full sweep completed with all nine gate passes, 612/612 policy rows and no worker errors. Original executed monolithic blob 8df8e25f4d22f73ef38740e68412a7c0ac4a126b; refactored final scripts decompose.py f45670f81235c367b8da625dc2e446d114589e53 and decompose_risk.py eb4d3e7cafa065b7dc62151d6033a56309bf459b. Final-source py_compile and two 68-row smoke tests passed. Re-ran full S3 seed 800 with final sources, reproducing every non-timing value exactly. Longest original worker elapsed 22.32 seconds, four concurrent single-thread CPU workers; not total wall time or aggregate CPU time. Audit checks policy coverage, input positions, generated tokens, query count, selected-route count, worst-case aggregate cap and chunk coverage. Raw generated reports and weights remain outside git. Previous SYNVAL-11 hosted CI and smoke passed; updated hosted checks must be checked independently. Full repository pytest and Ruff not rerun locally.
