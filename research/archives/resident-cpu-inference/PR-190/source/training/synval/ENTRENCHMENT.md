# SYNVAL-02c: computational entrenchment, repair scaling and loss normalization

Public CPU development experiment, 29 November 2026. PyTorch 2.10.0+cpu, one thread, 81.74 seconds, approximately 330 MB observed process RSS. Four paired initialization seeds, 52 training arms (12 warmup, 16 order comparisons, 24 repair arms) with 100 audited measurement rows. The endpoint warmup of 480 batches used to create the order branches is additional. No GPU, paid API calls, model weights or private evaluation data.

## Design

Same GRU, modulo-7 affine operations, independent prefix oracle, 192 training skeletons and 64 public held-out length-four skeletons as SYNVAL-02b. L6 appends every two-operation suffix to held-out skeletons; L8 concatenates pairs of held-out skeletons (16 hash-selected second skeletons per first). Added Period12: all 256 four-operation skeletons repeated three times; includes training skeletons and therefore is a length/composition stress test, not a disjoint rule-family holdout. Each skeleton has all seven start residues. Local proxy definitions reproduce the repository model, data and independent oracle; same baseline D960 and order results as 02b to two decimal places. Experiment script blob SHA verified against the executed local script.

Three phases:
- Warmup control: 960 batches endpoint-only, uniform mixture, or full intermediate supervision from paired initializations. Same examples/visits, different label budgets (61,440 / 153,600 / 245,760).
- Repair: from each 960-batch endpoint checkpoint compare full supervision with fresh optimizer, full supervision carrying AdamW moments and step, full supervision restoring only the original output head, restoring only the original GRU cell, restoring all original initialized parameters, and endpoint continuation. Partial resets use original same-seed parameters rather than new random samples; reset arms have fresh optimizers. Other parameters remain trainable. Matched sample streams, batch 64, learning rate .003, AdamW default settings. Measure at 320/640/1280 continuation batches along one trajectory per arm. Five full-label arms have identical input, labels and recurrent visits; endpoint control matches input and visits but has one-quarter the labels. At 1280: 81,920 examples, 409,600 input symbols, 327,680 recurrent visits; full arms 327,680 supervised labels, endpoint 81,920. Restart excludes the historical warmup benefit and discards its sunk training cost; comparisons match *additional* compute, not total useful lifetime computation.
- Order control: from a 480-batch endpoint checkpoint, compare ramp down vs ramp up with per-batch mean CE or fixed denominator (sum CE / 160). All four arms have 320 batches, 102,400 input symbols, 81,920 recurrent visits and exactly 51,200 labels. Each step supervises all endpoints and an exact scheduled subset of prefixes. Fixed denominator removes the per-label coefficient change caused by varying the number of selected labels; it does not eliminate the effect of changing overall gradient scale on AdamW, gradient correlations, or parameter history. This is a re-run of the prior discovery seeds, not fresh replication.

## Warmup controls

Mean final-state accuracy (%), four seeds. All rows have equal context and recurrent visits.

| Supervision | L4 | L6 | L8 | Period12 | L8 all states |
| --- | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 90.68 | 4.66 | 16.57 | 15.09 | 21.27 |
| Uniform half full trace | 100.00 | 99.93 | 99.16 | 95.06 | 99.85 |
| Full | 100.00 | 99.83 | 98.95 | 93.47 | 99.78 |

Uniform needs fewer targets and reaches the same approximate ceiling as full in this run. Endpoint warmup produces high familiar-length accuracy with severe extrapolation failure.

## Recovery curves

Mean final accuracy (%), four paired seeds. Each cell L4 / L6 / L8 / Period12.

| Repair arm | 320 batches | 640 batches | 1280 batches |
| --- | --- | --- | --- |
| Full reset | 100.00 / 97.23 / 88.47 / 69.81 | 100.00 / 99.55 / 96.85 / 87.03 | 100.00 / 99.90 / 98.89 / 93.78 |
| Cell reset | 99.50 / 87.68 / 65.68 / 42.24 | 100.00 / 97.27 / 85.62 / 64.17 | 100.00 / 99.14 / 93.40 / 77.71 |
| Head reset | 82.76 / 37.48 / 23.90 / 19.84 | 96.88 / 64.13 / 42.27 / 28.47 | 99.27 / 78.91 / 56.95 / 38.32 |
| Full labels, carried optimizer | 69.87 / 20.63 / 16.25 / 16.42 | 91.24 / 41.97 / 26.12 / 19.74 | 98.10 / 60.52 / 38.15 / 25.45 |
| Full labels, fresh optimizer | 56.14 / 12.97 / 15.11 / 15.47 | 86.61 / 29.77 / 20.13 / 17.08 | 96.65 / 51.57 / 31.92 / 23.19 |
| Endpoint control | 95.70 / 4.32 / 16.26 / 15.07 | 96.48 / 4.21 / 16.14 / 15.00 | 97.43 / 4.13 / 16.06 / 14.66 |

L8 paired differences relative to full supervision with fresh optimizer, percentage points, mean (sample SD; strictly positive wins / 4).

| Reset or optimizer treatment | 320 | 640 | 1280 |
| --- | --- | --- | --- |
| Full reset | +73.36 (3.17; 4/4) | +76.71 (4.00; 4/4) | +66.97 (9.03; 4/4) |
| Cell reset | +50.58 (6.63; 4/4) | +65.49 (3.46; 4/4) | +61.48 (8.17; 4/4) |
| Head reset | +8.80 (5.69; 4/4) | +22.13 (9.80; 4/4) | +25.03 (9.17; 4/4) |
| Carry optimizer | +1.14 (1.95; 2/4) | +5.98 (3.74; 4/4) | +6.23 (2.76; 4/4) |

At 1280, cell reset vs fresh optimizer paired differences: +70.12, +50.67, +60.76, +64.37 pp. Full reset vs fresh optimizer: +75.13, +56.11, +63.03, +73.63 pp. The GRU cell reset includes a large fraction of the parameters, so localization is at the module-intervention level, not a parameter-count-matched or circuit-level result. The head and cell resets both improve recovery; the initial embeddings may also matter given the full-reset advantage. Retaining the optimizer helps slightly at longer budgets in these runs, ruling out a simple story in which discarding moments alone repairs the problem. No evidence of irreversibility: the inherited-weight arms do improve but lag the reset arms over observed budgets.

## Decoded intermediate states and calibration

At 1280 continuation batches, L8 metrics (mean % correct first state / all states; endpoint Brier).

| Arm | First | All | Brier |
| --- | ---: | ---: | ---: |
| Full reset | 100.00 | 99.79 | .0178 |
| Cell reset | 100.00 | 98.67 | .1008 |
| Head reset | 100.00 | 86.47 | .6450 |
| Carry optimizer | 100.00 | 77.92 | .9270 |
| Fresh optimizer | 100.00 | 73.96 | 1.0279 |
| Endpoint | 37.44 | 22.68 | 1.4118 |

Perfect first-state decoding is insufficient for stable repeated application. The twelve-step periodic stress test is more demanding than L8 even after recovery.

## Normalization control

After 480 endpoint warmup batches, 320 additional batches and exactly matched context/targets.

| Arm | L4 | L6 | L8 | Period12 | L8 all states | L8 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down, per-batch mean | 84.99 | 44.96 | 30.89 | 21.90 | 67.39 | .8686 |
| Up, per-batch mean | 52.57 | 14.21 | 15.26 | 16.10 | 45.77 | .9734 |
| Down, fixed denominator | 70.93 | 26.40 | 20.84 | 17.63 | 53.45 | .9270 |
| Up, fixed denominator | 65.68 | 20.99 | 17.02 | 15.90 | 54.23 | 1.0041 |

L8 down-minus-up mean difference: +15.63 pp (SD 9.90; 4/4) under per-batch mean and +3.83 pp (SD 3.57; 4/4) under fixed denominator. Fixed-denominator paired differences +1.07, +8.61, +1.10, +4.52 pp. Thus the order effect survives this control on the tested seeds, but is approximately 75.5% smaller in absolute mean effect size. The attenuation is descriptive, not a causal fraction of the original difference attributable uniquely to normalization. The fixed-denominator all-state metric favors ramp up slightly. Both loss formulations should be reported; prioritize fresh replication over a strong curriculum rule.

## Conditional value and recovery debt

For a fixed verified continuation policy pi and shift threshold q, define checkpoint-dependent additional repair cost C_q(theta, optimizer, pi) as the least metered additional budget achieving q on a separately governed development distribution (censor at the budget cap). Compare against a same-initialization restart with identical repair data and optimizer configuration. Define observed excess cost D_q = C_q(inherited) - C_q(restart), when both are reached; otherwise use an interval or censoring rather than extrapolating an unobserved crossing.

Illustration, threshold mean L8 >= 85% on the sampled grid: restart first clears at 320 batches, cell reset at 640, head reset and unchanged weights never clear through 1280. Only grid observations, not exact first-passage times or per-seed thresholds. Under the observed grid, unchanged weights incur >960 additional batches relative to the restart's first observed crossing. Continuous-time first passage could differ and is not bounded this way without monotonicity or denser measurements. This illustrates a potential training-history cost, not a universal dollar or token multiplier. The data-selection decision needs a value estimate at the current checkpoint, plus an estimate of any future repair cost created by the training path.

## Reproduce

```sh
python training/synval/entrenchment.py --seeds 4 --max-repair 1280 --order-steps 320 > /tmp/synval-entrenchment.json
```

Audit: 100/100 measurement rows passed expected key coverage, context/label/visit accounting and metric ranges. Local Python compilation passed; locally checked all 28 combinations of ramp direction/normalization and budget (8,16,40,80,320,640,1280) for exact quota, reversed symmetry and monotone counts. Exact experiment code staged; raw generated outputs remain outside git. General and dedicated CI from the prior commit passed; the updated hosted workflows must be checked separately.

Limitations: one small GRU, one operation alphabet, four public paired seeds, no fresh rule-family holdout, no LLM text tokenization, no significance claims, no equal-parameter-size reset controls, no dense first-passage measurement. Full reset discards all learned knowledge, and cross-domain loss is unmeasured. Do not reset a real Aleph checkpoint based on this experiment. Treat partial resets as diagnostic interventions on expendable copies only.

## Next: SYNVAL-02d and external validity

Separate harmful state dynamics from output-head mismatch by measuring paired reset fractions (GRU input/hidden weights, gates, biases, embeddings) against parameter-count-matched sham masks. Freeze masks, evaluation thresholds and seeds before opening fresh public-development rule families. Compare measured recovery debt against first-state accuracy, all-state accuracy, repeated composition and calibration. Use several verified procedural families with alternate symbolic encodings, then a small actual language-model continuation comparing endpoint / compact / full traces under matched context and fixed target normalization. Keep data-source custody, budget and active training isolation.
