# SYNVAL-09 / 09b: autoregressive trace supervision and length-format control

Public CPU development experiment, 29 November 2026. Four paired initialization seeds (500–503), 20 main training trajectories and 12 length-control trajectories. 36 main measurement rows plus 12 length-control rows, 48/48 audited; separate smoke runs 9+3 rows. PyTorch 2.10.0+cpu, NumPy 2.3.5 for aggregation. No external teachers, paid inference, GPU, or production checkpoints.

## Question and design

Does the earlier benefit of verified intermediate-state labels survive actual causal next-token training and free-running generation? The earlier SYNVAL-00 through 08 models read out states at input-prefix positions. Here the model must generate a serialized completion from the whole prompt, then condition later predictions on its own emitted tokens.

Reuse the 16 public task specifications and transition-map definitions from joint.py (blob 5ffad0441f2bfff1e1ff7f16b3febe4397bb58d7). Each family is a set of four deterministic functions on seven states. For this study, use a new fixed hash salt to partition all 256 four-operation skeletons into 192 training, 32 reserved screening, and 32 test skeletons. The screening partition remains unused. The L8 test concatenates each of the 32 test skeletons with the first four test skeletons; 128 compositions and 896 examples per family, with all seven initial states. L4 has 224 test examples per family. Train and test use disjoint constituent L4 blocks, but can have equivalent composed functions; public rule families are reused, so no claim of independent-domain transfer. Every generated trace is checked by scalar iteration and separately implemented composition of the transition maps. Both share the declared rule definitions.

The model is a 46,543-parameter GRU LM with 48-dimensional embedding, 96-dimensional hidden state, and 31-token output vocabulary. Tokens: family IDs 0–15, state IDs 16–22, operation IDs 23–26, DIRECT=27, COMPACT=28, TRACE=29, EOS=30. These are synthetic discrete symbols rather than natural-language subwords. Each record is family, start state, all operations, a mode token, completion, EOS. DIRECT generates only the final state; COMPACT generates the midpoint state and final state; TRACE generates every successive state. Train from scratch with full shifted-token cross entropy over the entire vocabulary and all nonpadding positions, including prompt-internal next-token targets and the mode/EOS tokens. There is no prediction target for the first family token and no loss mask for the prompt. Group records by format and compute loss without padding; accumulate gradients into one optimizer update per balanced batch. AdamW lr .003, batch 128 (8 examples per family). Same initial parameters and sampled-example stream per seed across arms; independent paired permutation stream assigns formats within each family.

| Curriculum | Direct fraction | Compact fraction | Full fraction | Prefix correctness |
| --- | ---: | ---: | ---: | --- |
| Endpoint | 100% | 0% | 0% | n/a |
| Compact | 50% | 50% | 0% | verified |
| Full | 50% | 0% | 50% | verified |
| Mixed | 50% | 25% | 25% | verified |
| Sham | 50% | 0% | 50% | rotate intermediate states across the four trace records of the same family; preserve each correct final state |

Sham is a deliberate corrupted-supervision control; some shifted prefix values can match by chance. These records never enter a training corpus outside the proxy experiment. All arms learn a common DIRECT mode, but the endpoint curriculum receives twice the fraction of direct-answer examples. This compares whole curricula under fixed exposure or budget; it does not isolate prefix correctness while equalizing direct-mode frequency between endpoint and trace arms. Full vs sham does match format distribution and token count.

## Evaluation

For each trained mode, use the full prompt plus the mode token, then greedily generate the expected number of state slots plus one EOS slot with unrestricted vocabulary argmax. Feed each emitted token back to the model; no target states are inserted. This fixed-horizon rollout continues after early EOS to make slot-wise diagnostics possible. Raw final-slot correctness can therefore count a correct symbol after an invalid earlier emission. Report strict completion separately: all expected state tokens correct and EOS in the prescribed final slot. Format-valid means all state slots contain state tokens and the final slot is EOS; it does not imply correct arithmetic. State accuracy is the average over all state slots. Common DIRECT accuracy is the primary cross-arm outcome. Trace-mode completion validity and correctness are separate outcomes, not directly comparable to direct-mode accuracy when token-generation budgets differ. The length-eight TRACE mode requires eight states although the main experiment trains four-state traces only.

## Budget and accounting

Main runs use 640 updates per arm, starting from initialization (no endpoint pilot). Direct records consume eight input/shifted-target tokens each, compact nine and full eleven. At the approximately matched input and supervised-token cap of 655,360, use the largest complete batch that fits; all arms are within 1,152 tokens of the cap. Also measure at 640 updates, which matches example exposure but not tokens. Recurrent positions and supervised positions equal the shifted sequence length (no padding). This is a true discrete next-token count, not a claim of exact FLOP/wall-time parity across record lengths and per-format batch shapes. Cumulative training CE mixes prompt, mode and output targets and changes their distribution between curricula; do not interpret its cross-arm differences as held-out task loss.

| Arm | Token-cap steps | Actual tokens | Examples | Matched-example tokens (640 steps) |
| --- | ---: | ---: | ---: | ---: |
| Endpoint | 640 | 655360 | 81920 | 655360 |
| Compact | 602 | 654976 | 77056 | 696320 |
| Full | 538 | 654208 | 68864 | 778240 |
| Mixed | 568 | 654336 | 72704 | 737280 |
| Sham | 538 | 654208 | 68864 | 778240 |

## Main results (mean percentages, four paired seeds)

Common DIRECT mode. Each cell: final-slot accuracy / strict completion accuracy / format validity.

| Arm | L4, token cap | L8, token cap | L4, matched examples | L8, matched examples |
| --- | --- | --- | --- | --- |
| Endpoint | 23.45 / 23.45 / 100.00 | 17.35 / 17.31 / 99.64 | 23.45 / 23.45 / 100.00 | 17.35 / 17.31 / 99.64 |
| Compact | 22.46 / 22.46 / 100.00 | 14.24 / 14.24 / 83.81 | 23.14 / 23.14 / 100.00 | 13.71 / 13.71 / 83.74 |
| Full | 22.11 / 22.11 / 100.00 | 18.14 / 17.88 / 99.44 | 22.45 / 22.45 / 100.00 | 17.86 / 17.60 / 99.49 |
| Mixed | 20.68 / 20.68 / 100.00 | 15.46 / 15.46 / 95.12 | 22.24 / 22.24 / 100.00 | 16.03 / 16.03 / 96.01 |
| Sham | 20.63 / 20.63 / 100.00 | 16.67 / 14.48 / 89.61 | 21.56 / 21.56 / 100.00 | 16.77 / 14.25 / 87.88 |

At the token cap, L8 DIRECT final-slot accuracy per seed:

| Arm | Seed 500 | 501 | 502 | 503 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 17.348 | 12.946 | 17.320 | 21.798 | 17.353 |
| Compact | 6.369 | 15.876 | 17.397 | 17.299 | 14.235 |
| Full | 16.964 | 19.531 | 18.757 | 17.306 | 18.140 |
| Mixed | 13.623 | 13.421 | 17.320 | 17.473 | 15.459 |
| Sham | 13.086 | 19.357 | 16.915 | 17.320 | 16.670 |

Full vs endpoint paired differences −0.384, +6.585, +1.437, −4.492 pp (mean +0.786, wins 2/4). At matched examples, +0.077, +5.022, +1.423, −4.478 pp (mean +0.511, wins 3/4). At matched tokens, full vs sham improves mean strict DIRECT L8 accuracy 17.88 vs 14.48, but neither beats the frequency baseline below. Four seeds on the same public tasks are insufficient to establish a robust trace advantage.

Free-running trace mode at the token cap; final-slot accuracy / strict full completion / format validity / state-slot accuracy.

| Curriculum, mode | L4 | L8 |
| --- | --- | --- |
| Compact, COMPACT | 22.74 / 7.44 / 100.00 / 21.30 | 8.50 / 2.44 / 50.32 / 12.71 |
| Full, TRACE | 19.09 / 2.18 / 100.00 / 20.27 | 0.00 / 0.00 / 0.00 / 7.11 |
| Mixed, COMPACT | 20.79 / 6.49 / 100.00 / 20.45 | 9.06 / 2.44 / 51.16 / 12.27 |
| Mixed, TRACE | 19.22 / 2.28 / 100.00 / 20.38 | 1.20 / 0.00 / 0.00 / 5.78 |
| Sham, TRACE | 18.63 / 1.12 / 100.00 / 17.48 | 0.00 / 0.00 / 0.00 / 6.76 |

Correctly formatted L4 full traces are common, but complete verified trajectories are very rare. At L8, all full-trace models fail the format check. This conflates learning the computation with extrapolating the output sequence length. A post-hoc length-exposure control is therefore warranted.

## SYNVAL-09b: length-format control

Additional exploratory experiment motivated by the L8 format failure above. Same four paired seeds and same public held-out blocks. Train from initialization on alternating L4 and L8 batches. L8 training compositions concatenate training skeletons with the first four training skeletons. Test L4/L8 as before and add L12 compositions a+b+b, where a and b are test skeletons and b is in the first four. L12 is an unseen length and periodic-composition stress test, not a novel rule-family holdout. All train/test constituents remain disjoint. Three curricula: endpoint, compact, full; same architecture, serialization, optimization, and 655,360-token cap. Every arm sees both lengths; compact always emits midpoint and final, full emits four or eight training states. Additional comparison is exploratory, chosen after inspecting the main results.

| Arm | Updates | Actual tokens | L4 examples | L8 examples |
| --- | ---: | ---: | ---: | ---: |
| Endpoint | 512 | 655360 | 32768 | 32768 |
| Compact | 487 | 654272 | 31232 | 31104 |
| Full | 409 | 654016 | 26240 | 26112 |

DIRECT final-slot accuracy (%; all direct format validity 100% and strict equals raw):

| Arm | L4 | L8 | L12 |
| --- | ---: | ---: | ---: |
| Endpoint | 20.3892 | 20.1102 | 20.6735 |
| Compact | 21.1705 | 20.8932 | 20.4694 |
| Full | 19.2522 | 19.8574 | 20.1085 |

Compact vs endpoint L8 differences across seeds: −1.862, +0.007, +2.937, +2.051 pp. Full vs endpoint: +0.077, +0.237, +0.384, −1.709 pp. No reliable substantial improvement in direct computation.

Free-running trace modes (final / strict / format / state %):

| Arm | L4 | L8 | L12 |
| --- | --- | --- | --- |
| Compact | 20.94 / 5.52 / 100.00 / 18.86 | 20.66 / 5.98 / 100.00 / 19.29 | 21.41 / 6.29 / 100.00 / 20.46 |
| Full | 16.64 / 1.10 / 100.00 / 16.43 | 12.62 / 0.28 / 76.25 / 15.31 | 0.00 / 0.00 / 0.00 / 10.52 |

Training on eight-state traces raises L8 full-trace format validity from 0 to 76.25%, but complete correct L8 traces remain at 0.28%. L12 full-trace format remains broken. This supports separating format-length learning from semantic computation. The main and control runs differ in both length distribution and counts of training examples, so the contrast is descriptive, not an isolated causal effect of length exposure.

## Train-only non-neural baselines

Compute frequency predictors from training pools only, no test labels, no model fitting. Family majority predicts the most frequent training endpoint per family. Family + last operation conditions the frequency on the last operation as well. For the length-mixed control, average normalized joint counts from the L4 and L8 pools with equal weights to reflect the alternating-length exposure. Deterministic argmax handles ties. These simple shortcuts establish a competence gate above uniform seven-state chance (14.29%), since targets need not be balanced.

| Training pool | Baseline | L4 | L8 | L12 |
| --- | --- | ---: | ---: | ---: |
| L4 | Family majority | 17.8571 | 17.9548 | — |
| L4 | Family + final operation | 23.0469 | 23.7723 | — |
| L4/L8 equal mixture | Family majority | 17.8571 | 17.9548 | 20.5357 |
| L4/L8 equal mixture | Family + final operation | 24.6373 | 21.2472 | 20.9333 |

Every main and length-control model falls below the corresponding family+final-operation baseline in mean L8 DIRECT accuracy; the same holds in the length-mixed L4 and L12 DIRECT tests. Even compact L8 after length exposure (20.89%) does not clear 21.25%. Low absolute task competence blocks the intended synthetic-token ranking inference. The frequency controls do not require autoregressive generation or formatting, so compare with direct final-slot accuracy, not strict trace accuracy. They are a minimal shortcut baseline rather than a complete account of the possible spurious predictors.

## Decision

Do not extrapolate the earlier recurrent-prefix classifier improvements to actual LM pretraining. These next-token experiments show that output length and formatting can dominate apparent performance; under this model and budget, no curriculum demonstrates substantial compositional competence. A small relative gain on a failed learning task is not sufficient evidence for selecting expensive teacher traces. Keep verified traces as a hypothesis, not an established LM advantage.

Next: competence-first SYNVAL-10. Use a tractable single/few-family next-token task, a length-explicit prompt or query protocol that decouples state correctness from EOS generation, and a prespecified train-only frequency baseline. Sweep capacity and token budget until endpoint and verified-trace models both learn the task; then freeze a shared checkpoint and compare representation interventions at matched processed and completion-target budgets with new held-out roots. Add completion-only masking as a separately labeled SFT control, not a substitution for full next-token pretraining. Expand to 16 families only after a robust above-shortcut gate. Measure common direct accuracy, free-running trace validity, semantic state accuracy, actual sequence length and inference work. Natural-language/Lean/game/research data, tokenizer effects and retention remain untested; any Aleph work requires disposable checkpoints and the repository's existing resource controls.

## Reproduction and audit

```sh
for s in 500 501 502 503; do
  python training/synval/autoregressive.py --seed "$s" --steps 640 > "/tmp/synval09-$s.json"
  python training/synval/length_control.py --seed "$s" --cap 655360 > "/tmp/synval09b-$s.json"
done
python training/synval/frequency.py
```

The local main workers elapsed 38.177/39.030/39.998/39.223 s; the length-control workers 22.477/22.001/21.143/22.508 s. Four concurrent one-thread workers per stage, approximately 62.5 s sum of longest worker times for both stages, excluding setup, smoke and aggregation. These are local elapsed times, not aggregate CPU time. Main process RSS observed about 338 MB each during training. All 48 measurement rows passed the built-in coverage, format-count, shifted-token budget, metric-range and strict-score consistency assertions. Separate local smoke: autoregressive seed 90, four steps, nine rows; length control seed 90, cap 4096, three rows. Python compilation passed for all three scripts; frequency controls reproduced with equal pool weighting. Published source hashes match local executed scripts: autoregressive.py dde902aaaabc68b026f68b6e55906bab54cb73ed; length_control.py 1256b09512064008f969ffd6daba336888165874; frequency.py c1e879461e2e2eddce56fe5bb68fb8c0a4eb2e0e. joint.py hash matches master. Raw generated runs and weights remain outside git. Previous commit's general and dedicated hosted CI both passed. Full repository pytest/Ruff not rerun locally; new hosted checks pending.

Limitations: symbolic vocabulary, 16 related public task families, four seeds, modest model and budget, full next-token loss includes mode prediction and unpredictable prompt tokens, matched caps differ in optimization steps and direct-mode exposure, fixed-horizon decoding ignores early stop for raw slot metrics, length control exploratory, no independent domain replication, no proof of acquired computational mechanism. No production data or checkpoints changed.
