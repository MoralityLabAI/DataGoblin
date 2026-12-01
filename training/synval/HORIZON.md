# SYNVAL-07: Predictive horizon of budget-neutral optimizer geometry

Public CPU development study. Four new initialization seeds (300–303), 136 continuation branches, 680 audited measurements and 68 separate smoke rows. PyTorch 2.10.0+cpu, NumPy 2.3.5, four one-thread workers. No external teachers, GPUs, production checkpoints or paid research calls.

## Design and scope

Reuse the exact SYNVAL-04 joint.py and SYNVAL-06 gradient.py (with a variable-name-only lint fix). One shared 23,639-parameter GRU across the same 16 public seven-state procedural families. All train examples contain a family ID, initial state and four operation symbols. Endpoints and verified prefixes are read out from the causal recurrent state; ground-truth prefix labels never enter the input. This is symbolic masked state classification, not a language-model autoregressive generation study.

The train/screen/test skeleton partitions are disjoint constituent blocks as in SYNVAL-04. All four seeds use the same task specifications and splits. Each seed has 128 training examples per family sampled without replacement for the raw training prefix gradient, and separately sampled 256 length-eight examples per family from each of the screen and test partitions. These samples are fixed before continuation, using an independent RNG. The screen sample determines h_j; the test sample never determines any predictor. Screen and test may contain equivalent composed functions because the same rules are reused.

Pilot: 480 endpoint-only batches, 128 examples per batch (8 per family), AdamW .003 with default betas, epsilon, weight decay. Keep pilot weights and optimizer state. Every branch sees exactly the same pre-generated minibatches and within-family permutation masks. In the fresh regime reset the optimizer; in carry restore the pilot AdamW state. For each regime train a uniform continuation and 16 one-family recipient probes, each for 60 steps with marks 1, 5, 15, 30, 60.

Uniform supervision supplies all three prefixes to four of eight examples per family per batch. A recipient probe supplies all three to eight examples in its chosen family, with four rotating donors reduced from four to three. All endpoints are supervised. At every step each branch has 128 examples, 768 symbolic input tokens and 320 supervised labels (128 endpoint and 192 prefix labels). Recipient gains 12 prefixes per step; donors collectively lose 12. At steps divisible by 15, donors lose exactly equal amounts; at steps 1 and 5 actual donor counts are unequal because of the deterministic cycling schedule. Total quotas are exact at all horizons. The raw centered gradient uses the expected equal-donor direction; the matched first-batch gradient uses the actual mask.

## Predictors

Let theta_0 be the endpoint checkpoint. Let g_i be mean prefix CE gradient for family i on its training sample, h_j the mean endpoint CE gradient on the fixed length-eight screen sample. Define the budget-neutral mean direction d_i = g_i - mean_{k != i} g_k.

- Raw: d_i dot h_j, evaluated at theta_0.
- Batch: [grad L_probe_i(first batch) - grad L_uniform(first batch)] dot h_j, from the exact common batch and masks, at theta_0. Positive implies relative improvement in negative CE for a small SGD step. Neither raw nor batch includes AdamW preconditioning.
- Adam1: -h_j dot (theta_i(1) - theta_uniform(1)), using the actual one-step AdamW displacements in each regime. This requires one optimizer step on each branch; it is a one-step probe, not a zero-update analytic approximation. Freeze the prediction for all later horizons. Weight decay and moments are included by the actual optimizer. In both regimes the initial weights are identical.
- CE1: measured negative screen CE difference after one step, frozen thereafter. Its perfect correlation with the same one-step screen target is tautological; later and test correlations are substantive.
- Retro: -h_j dot (theta_i(t) - theta_uniform(t)), using the realized cumulative displacement at each measured horizon and the original h_j. This is a retrospective linearization diagnostic, not an advance predictor. It isolates whether the original loss geometry still describes the realized displacement reasonably well.

Actual improvement is uniform CE minus probe CE, or probe accuracy minus uniform accuracy, at the same step and regime. Pearson correlation is computed within each seed across the 16x16 cells, then averaged across the four seeds. Macro correlation is computed within seed across row means. Neither matrix cells nor marks from one trajectory are independent experimental replicates. No significance claim or final allocation-policy training in this campaign.

## Main results: prediction of screen CE improvement

Mean of four seed-level Pearson correlations. Higher is better; negative means the direction tends to be wrong. All forward predictors frozen after the first step.

| Optimizer | Steps | Raw | Batch | Adam1 | CE1 | Retro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 1 | .356 | .628 | .876 | 1.000 | .876 |
| Fresh | 5 | .295 | .235 | .399 | .445 | .753 |
| Fresh | 15 | -.196 | -.133 | -.249 | -.175 | .845 |
| Fresh | 30 | -.072 | .028 | -.080 | -.152 | .709 |
| Fresh | 60 | -.163 | -.048 | -.070 | -.070 | .759 |
| Carry | 1 | .469 | .855 | .993 | 1.000 | .993 |
| Carry | 5 | .486 | .462 | .620 | .642 | .811 |
| Carry | 15 | .016 | -.102 | -.097 | -.086 | .844 |
| Carry | 30 | .166 | .222 | .251 | .242 | .697 |
| Carry | 60 | -.174 | -.094 | -.135 | -.126 | .784 |

Adam1 same-sample correlation at one step is .876 fresh, .993 carry. Relative screen CE effect RMS is .006879 nats fresh, .000585 nats carry. Adam1 linearization RMSE is .002177 and .0000648 nats, respectively, about 31.6% and 11.1% of the corresponding effect RMS. Carried moments produce smaller relative displacements/CE effects in this experiment; the higher correlation does not mean larger gains. The Adam1 predictor is already weak/negative at 15 steps. The carry regime has a positive rebound at 30 on the screen, so avoid asserting monotonic decay or an exact expiration step.

## Generalization to disjoint test samples

All predictors use the screen gradient or screen CE, while the outcome is measured on the fixed test sample.

| Optimizer | Steps | Raw | Batch | Adam1 | CE1 | Retro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 1 | .147 | .305 | .416 | .521 | .416 |
| Fresh | 5 | .226 | .106 | .215 | .237 | .439 |
| Fresh | 15 | .006 | -.046 | -.024 | .032 | .478 |
| Fresh | 30 | -.048 | -.064 | -.099 | -.163 | .370 |
| Fresh | 60 | .058 | .069 | .028 | -.032 | .390 |
| Carry | 1 | .151 | .273 | .342 | .372 | .342 |
| Carry | 5 | .290 | .228 | .322 | .348 | .417 |
| Carry | 15 | .188 | -.019 | .036 | .031 | .366 |
| Carry | 30 | .085 | .060 | .089 | .076 | .466 |
| Carry | 60 | .056 | -.023 | -.060 | -.054 | .474 |

The same-sample one-step linearization substantially overstates predictive generalization across skeletons. For carry one-step Adam1 test CE, per-seed correlations are .509, -.366, .488, .737. At 60 steps they are .076, -.022, .159, -.454. No stable long-horizon effect.

## Accuracy and macro routing signals

Test accuracy is discrete (256 examples per family, per seed); very small CE improvements need not change any argmax. The following table uses Adam1 only. Macro CE and macro accuracy are row-mean correlations; cell accuracy is the flattened 256-entry correlation. This is a diagnostic of ranking, not an actual multi-family allocation assessment.

| Optimizer | Steps | Cell test accuracy | Macro test CE | Macro test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 1 | .045 | .505 | .418 |
| Fresh | 5 | -.021 | .295 | .083 |
| Fresh | 15 | .094 | .032 | .023 |
| Fresh | 30 | .000 | -.052 | -.021 |
| Fresh | 60 | .052 | -.010 | .264 |
| Carry | 1 | .018 | .612 | .105 |
| Carry | 5 | .032 | .518 | -.218 |
| Carry | 15 | -.015 | .147 | .059 |
| Carry | 30 | -.005 | .189 | .039 |
| Carry | 60 | .023 | -.016 | .167 |

At 60, carry raw macro CE correlation is .191 and raw macro accuracy .138. Neither indicates a reliable family-level allocator on this small suite. No policy gain or dollar savings shown.

## Interpretation

The actual first-step AdamW displacement improves same-sample CE linearization over raw gradients and exact first-batch SGD gradients. The immediate direction has some predictive information on disjoint samples; carrying AdamW moments yields especially accurate *same-sample* local approximation, but modest independent-sample correlation. Frozen one-step probes and raw alignment lose much of their predictive power between steps 5 and 15. The original screen gradient still correlates with eventual realized displacements at 60 steps (retro .759 fresh / .784 carry on screen); it correlates less on test (.390 / .474). This suggests that forecasting the optimizer trajectory, sampling error and objective mismatch all matter. These experiments do not decompose those sources or prove a mechanism.

A first-step projection has cost 16 recipient updates + one uniform update, plus evaluation gradients; raw estimation uses 32 backward calls and 53,248 symbolic input tokens per checkpoint. Matched batch gradients add 17 backward calls and 13,056 input symbols. The actual one-step probes add 17 optimizer updates per regime; these are not free. A 60-step matrix costs 1,020 optimizer updates per regime. The full experiment trained 8,160 continuation updates plus 1,920 pilot updates across four seeds. At every horizon the compared training branches have matched inputs and labels. No measured FLOP equivalence across estimator workloads or wall-time amortization claim.

## Next research gates

1. Refresh at uniform-training checkpoints and compare a frozen vs refreshed predictor of the *next* 1/5/15-step intervention; this experiment did not refresh any predictor, so it cannot establish an optimal recalibration frequency. Include cheaper random-direction and grouped-family probes.
2. Test whether independent screen samples, larger gradient samples, and repeated minibatch probes improve predictive stability and whether a refreshed router beats uniform at equal **end-to-end** compute. Measure actual allocation performance rather than relying on correlations.
3. Shift to an actual autoregressive symbolic LM with matched token formats, then a small approved Aleph branch with Lean, game and research data. Preserve external evaluation custody and natural-language retention.

## Reproduce and audit

```sh
for s in 300 301 302 303; do
  python training/synval/horizon.py --seed "$s" --warmup 480 --marks 1 5 15 30 60 --train-n 128 --eval-n 256 > "/tmp/horizon-$s.json"
done
python training/synval/summarize_horizon.py /tmp/horizon-{300,301,302,303}.json > /tmp/horizon-summary.json
```

Local measured per-worker elapsed seconds 26.425, 25.982, 26.843, 24.734, four concurrent one-thread CPU processes (longest 26.843 seconds, not CPU-time sum; excludes setup/aggregation). Exact source hashes verified against the staged Git blobs: horizon.py 3446c711f30d88dec9fef912afff7bb9d5235a53; summarize_horizon.py efe3aaea828342a421f3adc6bec5f34acfa4ce94. Local gradient.py includes the equivalent lint-only rename; hash b7e66fe16dc9584b93026ba28f1f1e530604567d. All 680 measurement rows passed exact key coverage, per-family prefix quotas, label and input counts, metric shape/ranges and finite projection checks; aggregate script reproduced 150 correlation summaries. Python compilation passed. Short local smoke with seed 90, warmup 4, marks 1 5, train-n/eval-n 8 passed 68 rows. Generated runs and checkpoints remain outside git.

Prior hosted SYNVAL CPU smoke and pytest passed. Prior general CI failed only on an ambiguous variable name in gradient.py; fixed here. Local Ruff unavailable and repository-wide pytest was not run locally. New hosted workflows must verify the commit separately. Limitations: 4 seeds and same public families, 256 sample endpoints per evaluation family, one symbolic model and optimizer, no true independent-family generalization, no adaptive routing run, no production checkpoints, no statistical significance claim. These are exploratory geometry diagnostics.
