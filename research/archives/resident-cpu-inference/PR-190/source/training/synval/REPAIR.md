# SYNVAL-02b: Can verified traces repair endpoint-trained students?

Public CPU development campaign, 2026-11-29. Local run: PyTorch 2.10.0+cpu, 173.02 s, one CPU thread (process RSS observed around 325 MB), 176 continuation trials, 16 paired starting checkpoint cases. All trial-accounting checks passed. No Baby Goblin training, external teacher calls, or private evaluation.

## Design

Use the original shared GRU state predictor and independent affine-composition oracle in proxy.py. 192 training and 64 public held-out four-operation skeletons; all seven initial residues per skeleton. Length-six evaluation extends each held-out skeleton with all 16 two-operation suffixes. Length-eight evaluation concatenates each held-out skeleton with 16 other held-out skeletons chosen by deterministic hash. Each longer set has 1,024 distinct skeletons and 7,168 examples. These test compositions over the same four operation rules, not unseen operator types or private test families.

Discovery: four paired initialization seeds (0–3), each with 240, 480 and 960 endpoint-only warmup batches. Replication: four additional seeds (10000–10003) at 480 batches; they reuse the public data splits. Within each checkpoint, reset AdamW, preserve weights and match the sample stream prefix for every continuation. Batch size 64, learning rate 0.003, 32-state GRU, 16-dimensional operation embedding, all deterministic CPU operations. This campaign uses a torch RNG stream, unlike SYNVAL-01/02's Python sampling, so baseline values need not match the earlier experiment.

Seven treatments match **both** input exposure and label count: 320 continuation batches, 20,480 examples, 102,400 input symbols, 81,920 recurrent visits, 51,200 supervised targets (20,480 endpoints + 30,720 verified or sham intermediates). Symbols are not LM tokens. In every arm, supervise the endpoint on every example.

| Arm | Prefix-label schedule |
| --- | --- |
| Front | All three prefixes on all examples in first half, then endpoint only. |
| Back | Endpoint only first half, then all prefixes. |
| Ramp up | Increase fraction of fully supervised examples from zero to one, symmetric rounding preserves quota. |
| Ramp down | Reverse ramp up. |
| Uniform | Random half of each batch receives all three prefix labels. |
| Spread | Half the examples receive one uniformly selected prefix, half receive two distinct uniformly selected prefixes. |
| Sham | Uniform mask with cyclically shifted intermediate targets across batch; final target unchanged. Accidental true prefix matches are possible. |

Additional controls: endpoint-context and full-context get 320 batches and 20,480 or 81,920 labels respectively; endpoint-labels gets 800 batches and full-labels 200 batches, both 51,200 labels. The latter two have 2.5× and 0.625× matched-context exposure. These comparisons isolate label or input budgets, not exact FLOPs. Within the seven paired-budget arms, per-batch cross-entropy averages selected labels, so changing schedule also changes the relative weighting of endpoints and prefixes across optimizer steps. A constant per-target normalization control is needed before ascribing the effect entirely to timing.

## Before continuation

Mean accuracy in percent. Discovery warmups share initial seeds; replication uses new seeds.

| Checkpoint | Length 4 final | Length 6 final | Length 8 final | First state | Length 8 all states | Length 8 endpoint Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D240 | 17.80 | 12.74 | 14.35 | 18.81 | 13.90 | 0.8607 |
| D480 | 48.44 | 7.94 | 15.90 | 25.78 | 16.52 | 0.9385 |
| D960 | 90.68 | 4.66 | 16.57 | 31.64 | 21.27 | 1.2170 |
| R480 | 50.11 | 9.90 | 15.21 | 23.49 | 18.60 | 0.9495 |

## Continuation final-state accuracy

Each cell is L4 / L6 / L8 accuracy (%), average of four seeds.

| Arm | D240 | D480 | D960 | R480 |
| --- | --- | --- | --- | --- |
| Front | 100.00 / 99.19 / 96.34 | 82.76 / 30.24 / 24.14 | 92.19 / 4.66 / 16.52 | 84.65 / 35.08 / 23.47 |
| Back | 39.06 / 21.13 / 17.09 | 39.23 / 11.06 / 15.62 | 42.58 / 11.72 / 15.41 | 46.65 / 13.34 / 14.91 |
| Ramp up | 90.62 / 69.66 / 52.34 | 52.57 / 14.21 / 15.26 | 60.77 / 8.77 / 15.40 | 60.04 / 17.93 / 15.52 |
| Ramp down | 100.00 / 98.93 / 95.20 | 84.99 / 44.96 / 30.89 | 84.43 / 7.23 / 16.02 | 87.44 / 47.23 / 29.86 |
| Uniform | 99.55 / 96.13 / 87.43 | 70.26 / 28.63 / 21.06 | 69.36 / 8.72 / 15.35 | 77.29 / 32.71 / 21.39 |
| Spread | 99.94 / 96.88 / 89.44 | 71.65 / 28.07 / 20.76 | 70.81 / 8.49 / 15.49 | 76.06 / 33.30 / 21.27 |
| Sham | 30.25 / 11.01 / 15.27 | 67.08 / 5.74 / 16.78 | 86.61 / 4.06 / 16.69 | 63.73 / 8.85 / 15.59 |
| Endpoint-context | 49.67 / 7.64 / 15.70 | 81.98 / 5.45 / 16.43 | 95.70 / 4.32 / 16.26 | 82.42 / 7.57 / 15.88 |
| Full-context | 99.94 / 97.30 / 89.70 | 89.12 / 57.94 / 38.58 | 56.14 / 12.97 / 15.11 | 90.07 / 53.82 / 34.08 |
| Endpoint-labels | 90.35 / 5.14 / 16.61 | 93.53 / 4.58 / 16.34 | 96.71 / 4.22 / 16.17 | 94.59 / 7.23 / 15.90 |
| Full-labels | 94.81 / 76.62 / 56.28 | 52.73 / 22.73 / 18.01 | 45.87 / 10.67 / 15.43 | 58.37 / 24.38 / 17.78 |

## Intermediate accuracy and calibration

Each cell: first-state accuracy (%), L8 all-state accuracy (%), L8 multiclass endpoint Brier (lower is better). Brier = mean sum of squared probability errors across all seven classes; accuracy at early positions can improve without repairing longer composition.

| Arm | D240 | D480 | D960 | R480 |
| --- | --- | --- | --- | --- |
| Front | 100.00 / 99.18 / .0659 | 100.00 / 53.78 / .9528 | 78.24 / 28.78 / 1.1808 | 85.71 / 56.96 / .9905 |
| Back | 100.00 / 45.42 / .8833 | 100.00 / 38.07 / .9496 | 100.00 / 41.93 / 1.0666 | 100.00 / 43.49 / .9916 |
| Ramp up | 100.00 / 81.44 / .6101 | 100.00 / 45.77 / .9734 | 100.00 / 43.01 / 1.0870 | 100.00 / 51.21 / 1.0200 |
| Ramp down | 100.00 / 98.90 / .0866 | 100.00 / 67.39 / .8686 | 100.00 / 36.95 / 1.1330 | 100.00 / 68.94 / .9037 |
| Uniform | 100.00 / 96.71 / .1975 | 100.00 / 57.32 / .9509 | 100.00 / 42.83 / 1.0996 | 100.00 / 61.82 / .9812 |
| Spread | 100.00 / 97.35 / .1715 | 100.00 / 57.37 / .9550 | 100.00 / 42.69 / 1.0992 | 100.00 / 61.69 / .9844 |
| Sham | 15.96 / 14.36 / .8678 | 16.85 / 17.00 / .9190 | 28.52 / 20.67 / 1.0148 | 20.48 / 19.56 / .9335 |
| Endpoint-context | 23.21 / 16.48 / .9468 | 32.98 / 20.75 / 1.1257 | 37.44 / 22.55 / 1.3368 | 22.60 / 21.77 / 1.1384 |
| Full-context | 100.00 / 97.53 / .1651 | 100.00 / 75.37 / .7889 | 100.00 / 48.09 / 1.0749 | 100.00 / 73.70 / .8567 |
| Endpoint-labels | 31.31 / 21.56 / 1.1946 | 32.92 / 21.95 / 1.2665 | 38.39 / 22.75 / 1.3885 | 22.27 / 23.09 / 1.2747 |
| Full-labels | 100.00 / 85.02 / .5780 | 100.00 / 51.23 / .9222 | 100.00 / 39.95 / 1.0304 | 100.00 / 53.91 / .9552 |

## Paired schedule contrasts

Mean length-eight difference in percentage points, sample SD across four paired seeds, number of strictly positive differences out of four.

| Contrast | D240 | D480 | D960 | R480 |
| --- | --- | --- | --- | --- |
| Front – Back | +79.25 (2.20; 4/4) | +8.52 (6.76; 4/4) | +1.11 (0.65; 4/4) | +8.56 (5.73; 4/4) |
| Ramp down – Ramp up | +42.86 (17.57; 4/4) | +15.63 (9.90; 4/4) | +0.62 (0.23; 4/4) | +14.33 (7.14; 4/4) |
| Spread – Uniform | +2.01 (0.89; 4/4) | -0.30 (0.88; 2/4) | +0.14 (0.40; 2/4) | -0.12 (0.24; 1/4) |
| Uniform – Sham | +72.17 (6.59; 4/4) | +4.28 (4.76; 4/4) | -1.34 (0.36; 0/4) | +5.80 (2.10; 4/4) |
| Uniform – Endpoint-labels | +70.83 (6.93; 4/4) | +4.72 (4.01; 4/4) | -0.82 (0.55; 0/4) | +5.49 (2.67; 4/4) |

The four D480 and four R480 ramp-down minus ramp-up differences are +9.31, +27.87, +6.10, +19.24, +23.26, +12.47, +15.54, +6.07 pp. This replication checks initialization sensitivity on the same development tasks; it does not establish generalization to a fresh task distribution. No formal significance or multiplicity-adjusted inference.

## Findings and conditional policy

- Early verified trace availability changes outcomes even when total target counts and input exposure match. At D240 front beats back on L8 by 79.25 pp. At the 480-batch checkpoint ramp down beats ramp up in all eight discovery/replication seeds and leads the equal-budget curricula. Full-context (more targets) performs better at 480; uniform outperforms full-labels despite the latter having more dense labels per sequence.
- D960: familiar-length endpoint accuracy was already 90.68%, while L6 was 4.66%. All repair schedules struggle on L8 (15.11–16.69%, around the seven-class chance reference 14.29%). The full-context arm obtains 100% first-state accuracy and 48.09% all-state accuracy, yet only 15.11% L8 final. Learning a local state decoder is insufficient for robust repeated composition in the tested continuation budget. This does not prove irreversible entrenchment or reveal a specific circuit.
- Distribution of a fixed number of correct prefix labels (spread vs uniform) makes little difference after 480 batches, unlike temporal ordering. Correct traces strongly outperform sham on the earlier students. The sham control's D960 L8 final is slightly higher than uniform; neither recovers reliable extrapolation.
- In this proxy, prioritize verified procedural traces early, then taper supervision after measured composition competence. An endpoint-only checkpoint with high ordinary accuracy but poor composition accuracy calls for a separate repair experiment before more endpoint continuation. Do not infer that Baby Goblin has the same transition point or that 480 batches maps onto any LM token count.

## Reproduce / audit

```sh
python training/synval/repair.py > /tmp/synval-repair.json
python training/synval/audit_repair_masks.py
```

The run completed with 176/176 rows passing exact paired coverage, label/context/visit accounting and score range checks. Separate local mask audit passed 55 configurations (11 arms × 5 budgets); Python compilation and an 11-arm smoke run passed. The experiment source matched the staged Git blob before import-order-only cleanup. Prior SYNVAL dedicated workflow passed; earlier general pytest passed and two Ruff issues were found in proxy.py and selection.py. This change fixes those two issues, extends dedicated CI to repair smoke and mask checks, and leaves general hosted CI to verify the new commit.

Limitations: public procedural development fixture, one architecture, one learning rate, no true hidden rule family, optimizer reset at continuation, correlated skeleton examples, and exploratory small seed groups. The reported first-state accuracy is a decoded output, not a mechanistic causal probe. Checkpoint comparisons confound warmup duration, cumulative optimization and competence. Same-context arms approximate equal recurrent work; label selection overhead and loss aggregation differ. No repository-wide local tests or local Ruff installation. Raw generated runs and checkpoint weights are intentionally excluded from git.

## Next: SYNVAL-02c

Test recovery budget scaling and mechanism: extend repair to 640/1280 batches and compare global fixed-normalizer against current per-batch mean; warmup matched against full-trace and mixture branches; fresh optimizer vs carried state; partial parameter resets versus unchanged model; held-out family custody and an alternate symbolic encoding. Freeze the primary comparison in advance: L8 final, with L6 and state decoding diagnostic, paired seeds. Probe whether a local transition readout generalizes under repeated application before committing expensive language-model distillation.
