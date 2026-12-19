# SYNVAL-01/02: competence-dependent trace value and intermediate selection

Run: 2026-11-29, CPU PyTorch 2.10.0, 74.96 s, 4 paired seeds, 4 warmup conditions, 9 treatments, 2 budget regimes, 288 result rows (272 distinct training conditions after removing the duplicate full controls). Public development experiment, not a Baby Goblin training result or held-out research benchmark.

## Design

Use the SYNVAL-00 shared GRU and independently checked mod-7 trajectories. Split 192/64 four-operation skeletons, all seven initial residues per skeleton. Length-six development shift appends every two-operation suffix to each held-out skeleton. This holds out skeletons, not operation rules. Each seed starts from the same initialization for all warmup branches. Four checkpoints: cold, 120 full-label batches, 480 full-label batches, 480 endpoint-only batches. Reset the optimizer before continuation and match training sample-stream prefixes within each checkpoint. Same model, batch size 64, AdamW lr 0.003.

Nine treatments: endpoint only, first/middle/last intermediate plus endpoint, uniformly random intermediate plus endpoint (fresh selection per example exposure), hardest/easiest intermediate plus endpoint (argmax/argmin cross-entropy at the frozen warmup checkpoint, on training data only), all four labels, shuffled middle plus correct endpoint. Hard/easy are loss-based selectors, not teacher uncertainty or gradient alignment. Ties use the first index. Shuffled labels can coincide with true labels by chance. Each continuation is 80 batches at matched context; at matched labels endpoint gets 320 batches, two-label arms 160, full gets 80. Thus the label-matched regime uses 20,480 targets per seed per arm but 102,400 / 51,200 / 25,600 input symbols and 81,920 / 40,960 / 20,480 recurrent visits respectively. The context-matched regime gives every arm 25,600 input symbols and 20,480 recurrent visits, with 5,120 / 10,240 / 20,480 targets respectively. Warmup costs are additional and differ across checkpoints. Count input symbols here, not language-model tokens. No claims of matched FLOPs; loss masking and optimizer work can differ. Frozen-student scoring adds work and is performed once per seed/checkpoint for all arms; it is not included in continuation visit counts.

## Checkpoints before continuation

Mean accuracy (%), four seeds.

| Checkpoint | Length 4 final | Length 6 final | Length 4 all states | Length 6 all states |
| --- | ---: | ---: | ---: | ---: |
| Cold | 14.84 | 14.35 | 13.56 | 13.85 |
| Full 120 | 47.71 | 30.29 | 74.44 | 60.98 |
| Full 480 | 100.00 | 99.42 | 100.00 | 99.89 |
| Endpoint 480 | 44.53 | 8.33 | 19.64 | 16.25 |

## All continuation results

Each cell is length-four / length-six final-state accuracy (%), averaged over the four paired seeds.

| Arm | Cold context | Cold labels | Full120 context | Full120 labels | Full480 context | Full480 labels | Endpoint480 context | Endpoint480 labels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Endpoint | 14.17/14.04 | 21.71/11.96 | 84.77/66.41 | 100.00/99.26 | 100.00/99.98 | 100.00/100.00 | 55.36/7.21 | 77.12/5.77 |
| Early | 16.96/14.10 | 32.98/11.98 | 86.10/67.29 | 98.72/93.42 | 100.00/99.97 | 100.00/100.00 | 49.83/8.41 | 59.71/7.59 |
| Middle | 14.40/14.29 | 30.86/17.57 | 89.73/70.45 | 99.55/93.91 | 100.00/99.97 | 100.00/99.98 | 36.72/9.38 | 43.47/10.53 |
| Late | 14.56/14.07 | 18.53/13.18 | 89.51/70.00 | 99.39/93.51 | 100.00/99.98 | 100.00/99.99 | 33.59/9.67 | 40.74/8.69 |
| Random | 15.46/14.48 | 43.14/28.78 | 89.84/70.56 | 99.44/94.36 | 100.00/99.98 | 100.00/99.99 | 44.31/8.96 | 48.60/9.81 |
| Hardest | 13.45/14.29 | 20.26/16.34 | 90.57/70.53 | 99.44/93.73 | 100.00/99.97 | 100.00/99.98 | 35.49/9.96 | 40.23/10.61 |
| Easiest | 14.34/14.35 | 20.42/15.64 | 85.94/67.47 | 98.88/93.44 | 100.00/99.98 | 100.00/100.00 | 46.37/8.87 | 50.95/8.79 |
| Full | 23.44/16.47 | 23.44/16.47 | 92.24/72.12 | 92.24/72.12 | 100.00/99.97 | 100.00/99.97 | 29.30/11.95 | 29.30/11.95 |
| Shuffled middle | 14.29/14.06 | 14.73/14.08 | 65.29/45.27 | 79.63/60.12 | 92.35/79.70 | 98.66/90.81 | 50.39/7.30 | 54.97/7.00 |

## Observations and conditional ranking updates

- Cold, matched context: full leads on endpoint accuracy (23.44% vs 14.17%, paired difference +9.26 pp, sample SD 2.48 pp, wins 4/4). Early is the best observed fixed single-intermediate position. Cold, matched labels: random plus endpoint leads on final accuracy at both lengths (43.14% / 28.78% vs endpoint 21.71% / 11.96%; length-four paired difference +21.43 pp, SD 7.08 pp, wins 4/4). Random also beats every fixed-position two-label arm at both lengths. Full and random are Pareto candidates; their compute/label tradeoff differs. No universal trace-length ordering.
- Partially full-supervised student, matched context: full leads and hardest is the best observed two-label arm on length-four accuracy (90.57%). Hardest vs easiest differences by seed: +3.79, +2.01, +5.80, +6.92 pp length four; +3.59, +0.42, +4.90, +3.35 pp length six. Hardest vs random differs by only 0.73 pp in mean length-four performance. Under matched labels endpoint reaches 100% / 99.26% and the two-label arms nearly saturate the familiar task; extra input exposure and optimizer steps are potential explanations.
- Saturated full-supervised student: almost every verified arm saturates. The shuffled arm degrades generalization, even though endpoint labels remain correct. Further same-family data has little visible room to improve accuracy.
- Endpoint-trained student: continuing endpoints improves familiar-length accuracy to 77.12% under matched labels but length-six accuracy drops to 5.77%. Full continuation gives 29.30% / 11.95%, with all-state accuracy 47.20% / 35.37% compared with endpoint continuation's 25.99% / 19.49%. Switching to traces helps state prediction but does not immediately recover extrapolation; this is a representation-repair hypothesis, not proof of a specific internal shortcut. Hardest is inferior to easiest on length-four accuracy in every paired seed of either budget regime here. Competence cannot be summarized by endpoint accuracy alone; provenance and diagnostic shift performance are relevant.
- Cold hard and easy selectors are similarly weak. Uniform random is a strong cheap baseline; ranking tokens by loss alone is not established as a generally useful policy.

## Audit and limitations

Local run completed successfully; audit passed all 288 rows, including exact coverage, budget accounting, metric ranges, baseline coverage and duplicate full-treatment equality. Python compilation passed. The supplied source is the code used locally. No independent replication, hidden evaluation, formal significance tests, rule-family shift, or LM tokenizer/compute measurements. Four seeds give only exploratory evidence. Each evaluation skeleton has correlated initial states and suffixes; avoid treating all examples as independent. Warmup differences combine competence, data representation and cumulative labels/compute; causal isolation of these factors remains open. Post-warmup treatment comparisons are paired within each checkpoint. The near-perfect full480 baseline is a ceiling effect. Code is reproducible; no per-example generated data or checkpoints committed.

## Next experiment

SYNVAL-02b: start from endpoint-trained checkpoints and compare abrupt trace switching against mixed continuation with gradually increasing verified intermediate supervision, evaluate at lengths 4, 6, 8 and unseen operation compositions. Track first-step accuracy and state decoder calibration, with matched context and target budgets, random-mask and shuffled-label controls, multiple warmup lengths and a fixed independent replication seed set. Then test whether the proxy ordering survives a text-token representation and real Aleph checkpoint branches under the operator's resource caps.

Run:
```sh
python training/synval/selection.py --batches 80 --seeds 4 > /tmp/synval-selection.json
python training/synval/audit_selection.py /tmp/synval-selection.json --batches 80 --seeds 4
```
