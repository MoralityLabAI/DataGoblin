# PKM-21 through PKM-30: CPU research receipt

This adds bounded, synthetic research mechanisms to the PKM campaign, with exact source hashes checked against the executed files. The cumulative raw archive `dg-pkm01-30-receipts.zip` has SHA-256 `09a497943cdcb1e1be397aa87f9409071be4eea6c943d6b4e0d66d4adff2ba16` (32 manifest entries). Raw generated runs are retained outside git.

Run from repository root using fresh output paths:
```sh
python -m Agonist.pkm_next --out runs/pkm21-30/next.json
python -m Agonist.pkm_capacity --out runs/pkm21-30/capacity.json
python -m Agonist.pkm_simd --out runs/pkm21-30/simd.json
python -m pytest -q tests/test_pkm01.py tests/test_pkm_campaign.py tests/test_pkm_overlay.py tests/test_pkm_frontier.py tests/test_pkm_next.py
```

47 targeted local tests passed (36 prior + 11 new). 1,096 cells: 964 initial mechanism cells, 72 native cells, 60 extra capacity fits. Includes 96 neural training endpoints and 24 separate quadratic update trajectories. The initial campaign used 9.249626 process CPU seconds; additional capacity fits sum to 7.708502 CPU seconds excluding orchestration. No GPU, paid service, real checkpoint, or corpus mutation.

## Results and scope

- PKM-21/22: 576 alignment cells. With 8 correct anchors and blind operator permutation, entity accuracy is 99.80%, 92.97%, 82.62% at corruption rates 0, .1, .2 with complete graphs; 91.21%, 79.10%, 63.87% with .2 missingness. All 3 operator permutations correct across the eight roots in each of these conditions. At .1 corruption and .2 missingness the shuffled-anchor control falls to .98% entity and 12.5% operator accuracy. Held-out fourth-relation edges correct/checked: 510/510, 424/424, 442/460, 327/367, 350/410, 206/310 respectively in increasing corruption with alternating missingness. Conditional on mapped endpoints. Supplied correct anchors and exhaustive 3! operator search; no calibrated abstention.
- PKM-23: all 96 multi-domain allocation cells reconstruct exactly. Eight domains, 7/8 shared relations: modeled 23.1132% of separate 64-wide FP32 vector banks including sparse directory metadata. Actual stored values are scalar; modeled codec is not benchmarked.
- PKM-24: eight 128-state deterministic worlds refine to 15 or 16 classes under permitted actions 0,1, with zero congruence violations. Action 2 exposes replica identity; all 128 states distinguishable with full action alphabet. Exact finite-state partition refinement, not learned neural quotient.
- PKM-25: 192 cost-allocation cells. 32/128 slots, stable demand: random 27.14%, frequency 63.25%, frequency x cost 67.12%, oracle 68.32% of verifier cost saved. With .5 shift: 25.71%, 41.63%, 47.47%, 62.90%; complete shift: 23.84%, 20.70%, 28.79%, 67.98%. Static equal-size rows and synthetic costs.
- PKM-26: 24 quadratic trajectories; 512 selected row updates per arm. Loss random .135133, sampled EMA .060216, full ranking .056146. Additional scores 0/2048/8192 respectively; all arms compute selected gradients. Separable objective, not equal-compute neural gradients.
- PKM-27: 12 trained fits; KL dense hard .366376/soft .170610, PKM hard .400485/soft .195539. Soft targets supply much more label information. Fixed-step arms share sampled contexts and labels. Synthetic additive teacher.
- PKM-28: 72 AVX2 cells, 65,536 rows, 256 queries x16 rows, widths 64/67/256, uniform/clustered, FP32/INT8, baseline/explicit AVX2, 60 interleaved repetitions. Max numerical reference error 2.3842e-7, INT8 argmax agreement .993707. Width 64 uniform median-of-seed-median-style reported as mean seed medians: baseline FP32 74.75 us, baseline INT8 82.80 us, AVX2 FP32 44.76 us, AVX2 INT8 44.56 us. INT8 packed storage 26.5625% of FP32 at width 64. Warm mmap reads with validation, one Linux host; Windows/cold-cache/physical bandwidth remain open. Baseline may auto-vectorize.
- PKM-29: 32 cells, 8x1024 episodes and three separate calibration roots. Fixed wide accuracy 1/cost 16; fixed narrow .501099/12; adaptive 1/9.006042; shuffled cue 1/9.681335. Threshold .65 at nonterminal score upper bound, so false stops impossible by construction. Simulated costs, not CPU seconds.
- PKM-30: 84 fits, widths 16/32, passes 1/2, PKM axes 4/8/16, 75/150 x64 examples (axis 8 only 150; dense both). Width 32, 150 steps: dense 1/2 passes CE 2.9261/2.9563; PKM 4x4 2.9026/2.9370; 8x8 2.9188/2.9953; 16x16 2.9245/3.0276. Parameter counts 6592/4096/5760/12160. Fixed-step arms match labels; streams across budgets are not nested. Two-token conditional grammar, not a full autoregressive scaling law. No claim of superiority at matched active FLOPs or real model transfer.

Promotion requires sealed generator-family confirmation, true checkpoint qualification, longer token sequences, matched measured compute and bytes, alignment abstention, genuine learned evidence and device-specific kernel qualification. Existing PKM-20 gate remains in force.
