# SYNVAL-05: budget-neutral cross-family transfer and soft allocation

29 November 2026. Public CPU development campaign. PyTorch 2.10.0+cpu, NumPy 2.3.5. Three calibration seeds (0–2) and four fresh assessment seeds (100–103). 51 calibration continuations, 28 assessment continuations with two measurement points each; 107 audited rows. 31 additional smoke rows. No paid generation, GPU, or production checkpoint changes.

## Design and estimand

Reuse the SYNVAL-04 GRU, the 16 procedural families, exact public train/screen/test skeleton splits and verified transition-map generator in joint.py. The family names and order below match that script. The model predicts states from causal symbolic prefixes without feeding correct state targets into subsequent inputs. This is not standard autoregressive LM training. All models share parameters across families. Each batch includes eight examples from each family, 128 total. Warmup: 960 endpoint-only batches with AdamW .003. All continuation branches use fresh optimizers, identical example stream prefixes, and paired mask RNG streams. Every example has a correct endpoint target.

Uniform supervision supplies all three additional prefix labels to four examples per family per batch. A single calibration probe for recipient i increases this to eight examples in family i, and reduces coverage to three examples in four other families, rotating donors equally over a 15-step cycle. Each probe runs 120 steps; each of the 15 donors relinquishes 96 prefix labels, and the recipient gains 1,440. Exact endpoint and prefix totals per probe: 15,360 and 23,040; 92,160 input symbols. No change in denominator of the per-batch mean loss. The training batch has 320 supervised labels in every compared continuation.

Let A_j be screening L8 accuracy in percentage points. Define the finite directional transfer estimate:

    M_ij = 1000 [A_j(probe_i) - A_j(uniform)] / 1440.

Units: change in percentage points per 1,000 prefix labels **reallocated** to family i from equally distributed donors. This is a fixed-budget directional contrast, not an unconstrained Jacobian, a pure direct causal effect from i to j, or a guaranteed linear response at other budgets. Donor changes contribute to all entries. Average across three paired calibration seeds. Screen only; no test outcomes used in fitting. No extra tuning after seeing assessment. Compare diagonal scores (own-family gain) with row means (macro gain including all families).

Frozen assessment policies:
- uniform: 4/8 full trace coverage per family;
- gap_soft: 6/8 for eight families ranked by fresh pilot L4−L8 gap, 2/8 for the rest;
- low_soft: same quotas, lowest pilot L8 accuracy first;
- random_soft: same quotas, random eight selected once per seed;
- self_soft: same quotas, top eight diagonal entries from calibration matrix;
- transfer_soft: same quotas, top eight row means from calibration matrix;
- gap_hard: 8/8 for the eight largest-gap families, 0/8 for the rest.

"Soft" here means a fixed two-level quota with a 25% floor, not continuously optimized probabilities. All policy masks preserve exactly 64 trace-bearing examples and 192 prefix targets per batch. At 640 steps, every continuation sees 81,920 examples, 491,520 input symbols, 204,800 supervised labels (81,920 endpoints +122,880 prefixes). At 320, all counts are halved. The two checkpoints are along one trajectory per arm, not independent trials. All assessment models have new initialization seeds, but the same public families and root splits as calibration. Thus this is seed transfer and disjoint screen/test skeleton evaluation, not held-out family or domain transfer.

## Measured directional transfer matrix

Row = recipient family, column = evaluated family. Values in pp/1000 reallocated prefix labels, rounded to two decimals. Full matrix shown so the macro ranking and failure cases can be inspected.

```text
ID  family
00  additive
01  affine_original
02  multiplicative
03  affine_mixed
04  swap_cycle
05  random_perm_a
06  dihedral
07  random_perm_b
08  clamp
09  reset_mix
10  fold
11  random_maps
12  conjugate_affine
13  conditional
14  conjugate_add
15  mixed_maps

       00    01    02    03    04    05    06    07    08    09    10    11    12    13    14    15
00  +0.17 -0.21 -0.28 +0.04 -0.12 -0.19 -0.21 +0.25 -1.11 -0.06 +0.31 +0.67 +0.00 +0.16 +0.08 +0.39
01  -0.12 -0.62 +0.27 -0.12 -0.17 +0.40 -0.03 -0.12 -0.78 -0.21 -0.70 +0.65 +0.00 -0.36 -0.01 +0.00
02  -0.26 -0.26 +0.06 +0.19 -0.16 +0.18 +0.01 +0.16 -0.61 +0.06 +0.18 +0.85 +0.00 +0.16 -0.19 +0.36
03  -0.30 -0.09 +0.03 +0.59 -0.00 +0.26 +0.08 -0.10 -1.03 -0.00 -0.36 -0.00 -0.08 +0.04 -0.40 +0.35
04  -0.16 -0.40 -0.14 -0.18 +0.30 +0.05 +0.08 +0.27 -0.67 -0.37 -1.55 +0.71 +0.16 -0.58 -0.10 -0.49
05  +0.12 -0.35 +0.08 -0.09 -0.28 +0.36 -0.08 +0.09 -0.66 +0.06 +0.19 +0.21 -0.17 -0.04 -0.09 +0.37
06  +0.18 -0.06 -0.23 -0.01 -0.26 -0.13 +0.08 +0.17 -0.43 -0.25 +0.34 +0.52 -0.19 +0.08 -0.23 +0.35
07  -0.23 -0.30 -0.04 +0.16 -0.09 +0.41 +0.03 +0.31 +0.39 -0.10 -0.10 -0.44 +0.41 +0.54 -0.22 +0.36
08  -0.19 -0.10 -0.22 -0.01 -0.19 +0.09 +0.13 +0.23 +2.38 -0.45 +0.13 -0.36 +0.01 -0.03 -0.05 +0.28
09  -0.52 -0.18 -0.16 +0.04 +0.01 +0.35 +0.16 -0.08 +0.94 +0.25 +0.19 -0.26 -0.05 +0.68 -0.27 +0.45
10  -0.19 -0.23 +0.57 +0.06 -0.13 +0.28 +0.12 +0.16 -0.57 -0.50 +0.80 +0.62 +0.31 -0.18 -0.17 -0.25
11  -0.23 -0.32 +0.74 +0.22 -0.13 +0.26 +0.21 -0.21 -0.10 +0.03 +0.35 +0.94 +0.23 +0.26 -0.28 -0.37
12  +0.00 +0.14 -0.04 -0.03 -0.12 -0.13 +0.10 +0.04 +0.13 -0.01 -0.47 +0.05 +0.35 +0.66 -0.18 +0.36
13  +0.05 -0.22 +0.19 -0.14 +0.12 +0.12 +0.13 -0.08 -0.08 +0.10 -0.31 -0.25 -0.01 +0.90 -0.05 +0.14
14  -0.19 -0.13 +0.30 +0.14 -0.31 +0.03 +0.04 +0.03 +0.23 -0.04 -0.08 +0.16 +0.12 +0.28 -0.17 +0.53
15  -0.22 -0.10 -0.05 -0.09 -0.35 +0.16 +0.10 +0.09 +0.50 +0.05 -0.06 -0.57 +0.22 +0.54 -0.23 +1.32
```

Row summaries, mean across seeds, units as above.

| Recipient | Own | Off-diagonal mean | Macro mean |
| --- | ---: | ---: | ---: |
| additive | .168 | -.020 | -.008 |
| affine_original | -.620 | -.085 | -.119 |
| multiplicative | .065 | .046 | .047 |
| affine_mixed | .594 | -.108 | -.064 |
| swap_cycle | .297 | -.226 | -.193 |
| random_perm_a | .362 | -.042 | -.017 |
| dihedral | .078 | -.011 | -.006 |
| random_perm_b | .310 | .052 | .068 |
| clamp | 2.377 | -.049 | .103 |
| reset_mix | .245 | .088 | .098 |
| fold | .801 | -.007 | .044 |
| random_maps | .943 | .042 | .098 |
| conjugate_affine | .349 | .034 | .054 |
| conditional | .904 | -.019 | .039 |
| conjugate_add | -.168 | .073 | .058 |
| mixed_maps | 1.318 | -.001 | .082 |

The 256 averaged cells include 123 positive, 128 negative and five exactly zero (unrounded); 109 positive off-diagonal cells. Pairwise flattened-matrix Pearson correlations between seeds 0/1, 0/2, 1/2: .019, .007, .182. Row-mean correlations: .276, .001, .149. Diagonal correlations: .497, .187, -.379. The matrix is extremely noisy across seeds. The top macro scores are close together. Do not interpret individual entries as reliable transfer coefficients. Own and off-diagonal averages distinguish e.g. affine_mixed (positive own, negative macro) and conjugate_add (negative own, positive macro); these are descriptive directional differences, not stable mechanisms.

Transfer soft selects clamp, random_maps, reset_mix, mixed_maps, random_perm_b, conjugate_add, conjugate_affine, multiplicative. Self soft selects clamp, mixed_maps, random_maps, conditional, fold, affine_mixed, random_perm_a, conjugate_affine. Both selected lists were frozen before assessment. Four common families: clamp, random_maps, mixed_maps and conjugate_affine.

## Assessment results

Mean accuracy (%), macro over all 16 families and four new seeds. Pilot assessment L4 38.665%, L8 31.610%.

| Policy | L4 at 320 | L8 at 320 | L4 at 640 | L8 at 640 | L8 gain over uniform at 640 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 44.092 | 33.983 | 48.940 | 36.649 | 0 |
| gap_soft | 44.099 | 34.207 | 49.149 | 37.128 | +.479 |
| low_soft | 42.948 | 33.609 | 47.454 | 34.602 | -2.047 |
| random_soft | 43.729 | 34.057 | 48.263 | 35.690 | -.959 |
| self_soft | 44.573 | 34.732 | 48.584 | 37.416 | +.767 |
| transfer_soft | 43.576 | 34.500 | 48.026 | 37.618 | +.969 |
| gap_hard | 44.873 | 34.443 | 48.884 | 36.716 | +.067 |

Paired L8 difference vs uniform in pp (seeds 100,101,102,103):

| Policy | 320 | 640 |
| --- | --- | --- |
| gap_soft | +.223, -.129, +.080, +.722 | +.823, +.255, +.052, +.785 |
| low_soft | -.558, -.286, -.788, +.140 | -1.845, -2.954, -2.640, -.750 |
| random_soft | -.279, +.185, +.562, -.171 | -1.528, -1.740, -.687, +.119 |
| self_soft | +.635, +.942, +.984, +.439 | +.677, -.017, +.432, +1.978 |
| transfer_soft | +.628, +.171, +1.057, +.213 | +.966, -.317, +.834, +2.393 |
| gap_hard | +.063, +.387, -.279, +1.671 | -.209, -.509, -.718, +1.705 |

At 320, self and transfer beat uniform in all four seeds; at 640 each wins 3/4. Soft gap wins all four at 640. Transfer beats self by only .202 pp in mean L8 at 640, while self leads at 320. No formal significance claims; seeds share task families. No evidence that off-diagonal estimation provides a reliable benefit beyond self-gain.

Per-family L8 at 640 (percent), same four seeds:

| Family | Uniform | Gap soft | Low soft | Random soft | Self soft | Transfer soft | Gap hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| additive | 14.01 | 14.22 | 14.82 | 14.33 | 13.87 | 14.23 | 13.95 |
| affine_original | 14.09 | 14.36 | 14.27 | 14.40 | 14.13 | 14.08 | 14.45 |
| multiplicative | 29.83 | 33.48 | 28.40 | 31.60 | 28.29 | 36.16 | 34.33 |
| affine_mixed | 22.00 | 23.74 | 19.43 | 21.82 | 23.35 | 21.58 | 22.96 |
| swap_cycle | 18.61 | 21.67 | 20.37 | 20.51 | 16.31 | 16.67 | 23.80 |
| random_perm_a | 14.34 | 14.73 | 14.76 | 13.92 | 13.91 | 14.16 | 14.29 |
| dihedral | 14.65 | 15.29 | 14.66 | 15.30 | 15.22 | 14.69 | 14.89 |
| random_perm_b | 13.98 | 14.16 | 13.90 | 13.94 | 14.06 | 14.26 | 14.20 |
| clamp | 68.55 | 72.29 | 68.42 | 68.50 | 72.73 | 76.58 | 70.59 |
| reset_mix | 92.97 | 93.11 | 86.29 | 91.16 | 90.44 | 95.91 | 93.35 |
| fold | 46.96 | 41.99 | 40.86 | 41.49 | 49.94 | 40.04 | 40.15 |
| random_maps | 73.02 | 71.37 | 62.11 | 67.31 | 81.05 | 82.09 | 66.07 |
| conjugate_affine | 14.76 | 14.47 | 14.65 | 14.61 | 14.48 | 14.48 | 14.31 |
| conditional | 64.55 | 65.86 | 59.95 | 60.59 | 66.35 | 62.12 | 66.02 |
| conjugate_add | 14.65 | 13.41 | 14.52 | 13.95 | 13.94 | 13.90 | 13.42 |
| mixed_maps | 69.42 | 69.89 | 66.22 | 67.62 | 70.58 | 70.94 | 70.68 |

Many families remain at chance. The macro improvement is concentrated in already learnable families; e.g. random_maps +9.07 pp, clamp +8.03 pp and multiplicative +6.33 pp for transfer vs uniform, at the expense of fold -6.92 pp. A minimum training quota does not guarantee minimum performance. Evaluate worst-family and general-language objectives separately before adopting an allocator.

## Cost and decision

The 3 calibration pilots cost 2,211,840 input symbols and 368,640 endpoint labels. The 51 calibration continuations cost 4,700,160 input symbols and 1,958,400 targets; total calibration cost 6,912,000 symbols and 2,327,040 targets. Assessment pilot cost per seed is 737,280 input symbols and 122,880 targets; shared across arms. The calibration work alone equals about 14.06 of the 640-batch continuation input budgets. No exact FLOP, generation or wall-time efficiency claim; these symbolic targets are not language-model tokens. The small performance gain does not demonstrate amortized end-to-end savings. Keep uniform as the production default comparator; soft gap is cheap when pilot diagnostics already exist, and transfer estimation needs to earn its calibration cost.

A practical next experiment is to compare one-step gradient alignment or low-rank grouped perturbations against this full 16-probe matrix. Evaluate calibration cost including verification and actual text tokens. Predeclare independent algebraic groups and new task families before fitting, add repeated masks and seed stability intervals, and test an actual symbolic autoregressive LM with matched inference rules. Include a uniform-from-initialization baseline to measure the opportunity cost of the endpoint pilot. Use a shared model and compare uniform, soft gap, own-family gain, transfer-aware and cost-penalized selection. Freeze routing before opening assessment outcomes. Avoid treating the matrix as a universal ranking of Lean, gameplay and research tokens.

## Reproduction and verification

```sh
for s in 0 1 2; do
  python training/synval/transfer.py calibration --seed "$s" > "/tmp/cal-$s.json"
done
python training/synval/transfer.py fit --reports /tmp/cal-{0,1,2}.json > /tmp/fitted.json
for s in 100 101 102 103; do
  python training/synval/transfer.py assessment --seed "$s" --fitted /tmp/fitted.json > "/tmp/assess-$s.json"
done
python training/synval/transfer.py audit --reports /tmp/cal-{0,1,2}.json /tmp/assess-{100,101,102,103}.json
```

Calibration workers elapsed 17.57/17.86/17.10s; assessment 27.37/27.77/27.62/26.79s. Local runs used up to four concurrent one-thread processes; approximately 45.63s sum of longest worker times in the two sequential stages, excluding fit, launch and audit overhead. 107/107 audit rows passed (51 calibration + 56 assessment marks), 31/31 smoke rows passed, py_compile passed. Fit additionally checks equal donor quotas. Published script Git blob 0e2ce6604871f4e763a7f2801cfb6d1ce8d5ca81 matches local source; joint.py blob 5ffad0441f2bfff1e1ff7f16b3febe4397bb58d7 matches master. Raw runs remain outside Git. Previous hosted dedicated and general CI both passed. New hosted CI must be checked separately.

Limits: three calibration and four assessment seeds, same public family suite, noisy directional estimates, one architecture and optimizer, finite shifts and potential nonlinear interactions, no private holdout or language-model evidence, no independent replication. The chosen quotas and probe budget are design choices. No production training altered.
