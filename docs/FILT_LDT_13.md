# FILT-LDT-13: priced escalation of reliability inference

## Reproduction

    export OPENBLAS_NUM_THREADS=1
    python -m datagoblin.hillclimb.filtration_meta --roots 16 --out /tmp/filt13
    python -m pytest tests/test_filtration_meta.py

The offline GDK recipe is filtration_meta, in research_loop with no promotion metric. Three dedicated local tests pass. The source and test blob hashes match the executed files. The preceding commit 36a13db5a3d381aba2a28d689ad4bfb774e6df23 passed both GitHub workflows; full pytest 726 passed, 14 skipped, Ruff all checks passed. Current head requires its own CI.

## Method

Each environment has G in {8,32,64} groups, one of four reliability regimes from FILT-LDT-11, 4G probes and 2G certificates. The fixed hazard .04 policy is the common prefix for all escalation options. After G probes and G/2 certificates, the meta-policy may stay, switch its transition hazard to .18 in place, initialize a five-model hazard bank from its current posterior, or construct a bank and replay the complete public history. Warm start and kernel change are approximations, while full replay reproduces the bank posterior conditional on the actual prefix history (the always-bank policy may take different actions during that prefix).

Use only public features: group count, current posterior reliability and uncertainty, group posterior dispersion, and probe surprise. No regime label or latent truth reaches the filter selection function. Fit a ridge regression with 11 features and 3 output columns on 192 train prefixes (roots 43000-43015); each target is realized paired certification uplift over staying, divided by 2G. These are counterfactual sample returns, not exact expected values. Freeze all coefficients and four tested cost prices before evaluation at roots 45000-45015. Three sizes, four regimes, 16 shared roots, 11 arms, 2112 evaluation trials plus 768 training continuations. Public synthetic roots only.

Each single filter update costs one component-update unit; a five-model update costs five. Stay and in-place switch cost 6G, warm bank 24G, always-bank 30G, replay bank 31.5G. The one-shot controller maximizes predicted normalized success uplift minus the incremental update price. Cap every arm at 36G units; this is an accounting fixture, not measured compute enforcement. Actual policy CPU timing includes prediction, selection, history replay and gate computations inside the episode loop; initialization and world generation outside the loop are excluded. Component counts are a coarse compute proxy. Fit CPU includes generation of train continuations. The total process CPU was 30.62 seconds, elapsed 30.65 seconds, peak RSS 100752 KiB. No GPU or external model.

## Results

All arms have 13,312 certificates. Root-block bootstrap aggregates across regimes and sizes, conditional on the fixed fit.

| Arm | Successful | Component updates | CPU seconds | Reliability Brier |
| --- | ---: | ---: | ---: | ---: |
| Fixed .04 | 11865 | 39936 | .881 | .19659 |
| Fixed .18 | 11867 | 39936 | .888 | .22395 |
| Static | 11863 | 39936 | .891 | .27251 |
| Always bank | 11877 | 199680 | 3.823 | .18784 |
| Warm bank | 11876 | 159744 | 3.138 | .19066 |
| Replay bank | 11874 | 209664 | 3.905 | .18936 |
| In-place fast | 11854 | 39936 | .912 | .22201 |
| Learned price 0 | 11874 | 173568 | 3.401 | .19202 |
| Learned price .001 | 11862 | 39936 | .936 | .21128 |
| Learned price .003 | 11862 | 39936 | .910 | .21128 |
| Learned price .01 | 11862 | 39936 | .918 | .21128 |

At price 0 the policy selects stay 29, fast 29, warm bank 65, replay bank 69. Each positive-price policy selects stay 99 and fast 93, never the bank. Learned unpriced vs fixed .04: +.000676 successes per attempt, exploratory root-block CI [-.001052,.002103]. Learned priced vs fixed .04: -.000225, CI [-.001502,.001052]. All intervals include zero. The fixed .18 policy has the best point net utility at the three tested positive prices. The cheap fixed policies remain controls; no promotion.

The aggregate break-even price against fixed .18 is always-bank (11877-11867)/(199680-39936)=0.00006260016 successes per component update, warm-bank (11876-11867)/(159744-39936)=0.00007512019. These are descriptive ratios, not deployment thresholds. The replay bank actually spends more updates than maintaining the bank throughout, because the cheap prefix is extra work. Lazy escalation can save compute across sessions only if sufficiently many sessions never escalate.

## Mathematical follow-up: decision-sensitive escalation

If a cheap filter supplies approximate candidate values q_i and a certified uniform bound |q_i-Q_i|<=epsilon relative to a more expensive reference, the cheap argmax is also a reference argmax whenever its margin exceeds 2 epsilon. For candidate-specific intervals [l_i,u_i], the sufficient condition is l_a >= max_{i!=a} u_i. Proof: Q_a>=l_a>=u_i>=Q_i. Under a shared legal action set, this is an exact decision certificate, not a calibration claim. For affine certificate scores in FILT-LDT-11, a bound |p_g-p'_g|<=delta implies score error <= |CERT[k,1]-CERT[k,0]| delta. The prior experiments supply observed posterior differences, not certified bounds, so this argument cannot yet justify skipping computation in production. A future real-world controller can estimate interval coverage prospectively and explicitly account for any failure probability, or use a formal finite model.

## Disposition

The current fixture fixes acquisition schedules and allows only one escalation checkpoint after the first probe sweep. The small public training sample and noisy paired outcomes constrain learning, and root-block intervals do not test family transfer or uncertainty over fits. The tested prices are illustrative, not measured tool economics. Stronger metafiltration needs a setting where expensive inference can materially change decisions and independently verified benefit exceeds its actual cost. Do not repeat synthetic tuning in pursuit of a positive result. Use the operator's local endpoint, real verifier receipts and sealed root custody for the next qualification; no actual Inkling or Baby Goblin training, external execution, or Lean proof has been performed.
