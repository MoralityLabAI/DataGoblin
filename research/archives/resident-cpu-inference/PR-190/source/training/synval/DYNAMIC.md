# SYNVAL-08: Dynamic valuation at matched symbolic input expenditure

Public CPU development study, 29 November 2026. Four new initialization seeds (400–403), 12 continuation policies per seed, 48 trajectories and 88 audited measurement rows. Separate 22-row smoke test passed. PyTorch 2.10.0+cpu and NumPy 2.3.5; four one-thread workers. No external model calls, GPU, paid research calls or production checkpoints.

## Frozen experimental design

Reuse the same public 16 procedural families, seven-state transition systems, verified scalar/table-composition agreement, shared GRU and disjoint train/screen/test skeleton partitions as SYNVAL-04 and -07. The model predicts intermediate states from causal symbolic input prefixes without feeding verified states back into its input. This remains a symbolic classification proxy, not a language-model generation experiment.

A 480-batch endpoint-only pilot precedes every policy. Every continuation branches from the same pilot weights and *carries* the pilot AdamW state; unlike some prior SYNVAL experiments, the optimizer is not reset. Batch size 128, eight examples per family, learning rate .003. Use paired continuation input and mask RNG streams, 320 training updates per arm. Every continuation batch has 128 endpoint and 192 intermediate labels, exactly 320 total. Uniform gives four of eight examples per family three verified prefix labels. All nonuniform arms give six of eight examples in eight selected families the three additional targets, and two of eight in the other eight families. The 25% floor is maintained throughout.

Each seed has fixed 24-example samples per family from the training set, L4 screen and L8 screen. Samples are drawn without replacement and shared across policies and refreshes. No test labels enter selection; evaluate at measurement marks on the full final L8 test set (1,792 examples per family). Reusing a small fixed screen can make selection noisy or increasingly adapted to that sample. The entire suite is public and reuses procedural families, so fresh seeds do not constitute independent-domain replication.

## Selectors

- uniform: no selection.
- random32: choose a new random set of eight families every 32 training steps, using a separate deterministic random stream.
- gap: rank by L4 minus L8 screening endpoint accuracy.
- norm: rank by norm of each family's mean prefix CE gradient on training examples.
- macro: estimate the budget-neutral direction d_i = (16/15)(g_i - mean(g)), with g_i the training-prefix gradient. Rank by d_i dot h, where h is a single macro mean L8 screen endpoint gradient. Using one macro gradient avoids a full 16x16 matrix.
- adam: same macro score with coordinatewise scaling of d_i by 1/(sqrt(v_hat)+epsilon), using the current carried AdamW second moment and bias correction. This is a diagonal preconditioning approximation, not the actual relative AdamW update of SYNVAL-07: first moments, the dependence of the next second moment on the selected gradient, and the full optimizer displacement are not modeled.

Frozen means compute the selection once before continuation. Dynamic arms refresh before steps 0, k, 2k, ... for k in {8,32,128}, as listed in the results. Each selection is based on the current branch checkpoint and the same fixed samples. No hyperparameter search or selection on test outcomes.

## Budget accounting

One training update processes 768 input symbols (128 examples ×6). Scoring norm processes 2,304 symbols and 16 backward calls per refresh. Macro and Adam score 6,144 symbols and 17 backward calls (16 training prefix gradients and one macro screening gradient). Gap processes 6,144 forward-only symbols across L4 and L8, no backward passes. Random and uniform have zero model-input scoring cost; CPU ranking/random overhead is included in the separate timing measurement.

We report (1) matched training-update count, 320 updates and 102,400 supervised training targets per arm, with scoring paid on top; and (2) the last checkpoint of the same trajectory whose training plus scoring input-symbol count does not exceed 245,760. At the default 320-unit budget all policies land exactly at that cap. This is a symbolic model-input accounting metric, not an exact match of FLOPs or elapsed time; in particular the gap selector's forward-only passes are charged the same rate as backward-enabled inputs. Training label counts differ in the charged comparison. Common pilot cost per seed is 368,640 input symbols and 61,440 endpoint targets, additional to the continuation budget. Evaluation, dataset construction, sample preparation, gradient algebra and optimizer overhead are not included in the symbol cap. Training and selection wall times are measured separately, excluding evaluation.

## Results

Mean final L8 endpoint accuracy (%) and CE (nats) across 16 families and four seeds. Pilot final-test mean: 27.7361% accuracy, 1.701126 CE. All arms use the same training data exposure per update.

| Policy | Accuracy, 320 updates | CE, 320 updates | Charged updates | Accuracy, charged | CE, charged | Charged scoring symbols | Charged scoring backwards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 31.0111 | 1.663994 | 320 | 31.0111 | 1.663994 | 0 | 0 |
| random32 | 31.1584 | 1.660886 | 320 | 31.1584 | 1.660886 | 0 | 0 |
| gap_frozen | 31.1175 | 1.657618 | 312 | 31.4540 | 1.636595 | 6144 | 0 |
| gap32 | 31.4287 | 1.648991 | 256 | 30.8489 | 1.657302 | 49152 | 0 |
| norm_frozen | 31.9083 | 1.648377 | 317 | 32.0574 | 1.638415 | 2304 | 16 |
| norm32 | 31.1384 | 1.664849 | 290 | 31.1166 | 1.662813 | 23040 | 160 |
| macro_frozen | 30.7452 | 1.670809 | 312 | 30.8664 | 1.658477 | 6144 | 17 |
| macro8 | 31.0259 | 1.663618 | 160 | 28.7345 | 1.685461 | 122880 | 340 |
| macro32 | 30.7338 | 1.667941 | 256 | 30.2377 | 1.670090 | 49152 | 136 |
| macro128 | 30.9518 | 1.665356 | 296 | 30.7286 | 1.655364 | 18432 | 51 |
| adam_frozen | 30.7678 | 1.670228 | 312 | 30.9378 | 1.655453 | 6144 | 17 |
| adam32 | 30.7068 | 1.668016 | 256 | 30.3964 | 1.665735 | 49152 | 136 |

At matched 320 training steps, frozen norm beats uniform by .8972 pp and refresh norm by .7699 pp. At the matched symbol cap, frozen norm beats uniform by 1.0463 pp and refresh norm by .9408 pp. Frozen gap has the best charged CE (1.636595), slightly better than frozen norm (1.638415). Earlier marks can have higher final accuracy than the later 320-update mark; trajectories are not monotone. No significance claim from the four paired seeds.

Paired accuracy differences relative to uniform, percentage points. Seed order 400,401,402,403.

| Policy | Matched 320 steps | Matched symbol cap |
| --- | --- | --- |
| random32 | +.722,+.314,-.551,+.105 | +.722,+.314,-.551,+.105 |
| gap_frozen | +1.228,-.907,-.251,+.356 | +1.224,-.091,+.171,+.467 |
| gap32 | +.432,+.579,+.101,+.558 | -.896,-.056,-.363,+.666 |
| norm_frozen | +1.245,+1.458,+.171,+.715 | +1.357,+1.322,+.394,+1.113 |
| norm32 | +.366,+.750,-.593,-.014 | -.903,+.248,+.192,+.886 |
| macro_frozen | +.084,+.244,-.984,-.408 | +.024,+.582,-1.130,-.056 |
| macro8 | +.136,+.593,-.938,+.269 | -1.646,-3.170,-2.584,-1.705 |
| macro32 | -.084,+.970,-1.277,-.718 | -1.046,+.063,-1.793,-.317 |
| macro128 | +.227,+.799,-.544,-.718 | -.659,+.624,-.966,-.129 |
| adam_frozen | +.457,+.698,-1.395,-.732 | +.363,+.924,-1.461,-.119 |
| adam32 | +.401,+.537,-1.625,-.530 | -.234,-.279,-1.866,-.080 |

Frozen norm wins on every seed under both accounting regimes. Gap32 wins on every seed at fixed training-update count, but on only one under the symbol cap. The 8-step macro refresh spends 50% of its symbol budget scoring and loses on every charged assessment seed. Adam diagonal scaling does not yield a convincing allocation improvement here.

## Ranking churn and measured time

Mean number of replacements among the eight selected families between successive selections, across all refreshes/seeds at the charged mark: random32 4.278; gap32 2.179; norm32 1.889; macro8 2.408; macro32 2.571; macro128 3.250; adam32 2.500. Gradients change the routing decisions, but refreshing the decisions does not yield a reliable net improvement.

Mean per-arm continuation training and scoring time in seconds on the local one-thread workers (measured while four processes ran concurrently, excluding test evaluation):

| Policy | Training, 320 | Scoring, 320 | Training, charged | Scoring, charged |
| --- | ---: | ---: | ---: | ---: |
| uniform | 1.196 | .000 | 1.196 | .000 |
| random32 | 1.133 | .000 | 1.133 | .000 |
| gap_frozen | 1.164 | .008 | 1.129 | .008 |
| gap32 | 1.255 | .076 | .982 | .059 |
| norm_frozen | 1.243 | .029 | 1.230 | .029 |
| norm32 | 1.281 | .259 | 1.155 | .259 |
| macro_frozen | 1.140 | .043 | 1.109 | .043 |
| macro8 | 1.281 | 1.714 | .650 | .869 |
| macro32 | 1.210 | .398 | .945 | .316 |
| macro128 | 1.158 | .115 | 1.068 | .115 |
| adam_frozen | 1.142 | .039 | 1.111 | .039 |
| adam32 | 1.147 | .397 | .907 | .321 |

The charged norm-frozen arm takes roughly 1.259 seconds training + scoring vs 1.196 for uniform; macro8 roughly 1.519 seconds. The gap selector is inexpensive in wall time relative to its conservative input-symbol charge. These noisy timings are descriptive and hardware-specific. A wall-time-matched trial with separate repeated timing calibration is needed to claim an actual compute saving. No end-to-end saving over training without a pilot is shown.

## Decision

The short local gradient-prediction horizon established in SYNVAL-07 does not imply that frequent gradient ranking is a valuable training policy. In this public shared-GRU setting, frozen norm is a promising cheap proxy; frozen gap and uniform remain strong comparators. All results have modest absolute accuracy, a tiny fixed screening sample and limited seed replication. The norm observation is not a universal measure of synthetic token value, and dynamic policies could perform differently under larger samples, longer training, other optimizers or other domains.

Next: move to a true autoregressive synthetic-token experiment with explicit prompt/completion serialization. Compare endpoint-only, full verified trace, compact trace and uniform mixtures, account for generated and processed tokens separately, and measure free-running endpoint accuracy and intermediate validity on disjoint roots. Include a no-pilot comparator, actual tokenized next-token training loss, and new independent task families before using Baby Goblin checkpoints. Keep any subsequent LM interventions on disposable branches under resource caps.

## Reproduction

```sh
for s in 400 401 402 403; do
  python training/synval/dynamic.py --seed "$s" --warmup 480 --budget 320 > "/tmp/synval08-$s.json"
done
python training/synval/dynamic.py --seed 90 --warmup 4 --budget 16 > /tmp/synval08-smoke.json
```

All 88 measurement rows and 22 smoke rows passed exact coverage, input-symbol/label counts, backward counts, per-family quotas reconstructed from routing histories, finite metric checks and maximal feasible charged mark. Python compilation passed. Four worker elapsed times: 29.169,29.067,29.152,29.283 seconds (maximum 29.283 s; not aggregate CPU time). Script Git blob 257c7cb4d562e1f351ab8b275ef752c9f3289c16 matches local source after import-order-only cleanup; horizon.py import order also fixed (local blob 4f503e9dcf0a354493e7175cb46d4ba565976301). The full run used the equivalent original import ordering; smoke was rerun after fixes. Generated outputs and model weights stay outside git. Prior hosted pytest and dedicated CPU smoke passed, but Ruff failed on import ordering in horizon.py, fixed in this commit. Full repository tests/Ruff not rerun locally; new hosted checks must verify separately.
