# FILT-LDT-11/12: changing shared verifier reliability

CPU-only public synthetic diagnostics. No real LDT, live tool execution, or promotion.

## Reproduce

    export OPENBLAS_NUM_THREADS=1
    python -m datagoblin.hillclimb.filtration_dynamic --roots 16 --out /tmp/filt11
    python -m datagoblin.hillclimb.filtration_hazard --roots 16 --out /tmp/filt12
    python -m pytest tests/test_filtration_dynamic.py tests/test_filtration_hazard.py

Both modules are offline GDK research_loop recipes, with no promotion metric. Six focused tests passed locally, and the four source/test Git blob hashes match the local files. Roots are public synthetic fixtures. Time measurements vary on replay.

## 11: dynamic reliability

Let static group modes z_g be independent conditional on a history of a two-state shared reliability variable r_t, which follows a Markov transition. Each probe likelihood depends only on r_t and one z_g. Certificate observations depend only on z_g. The exact prediction of the joint is a sum over previous reliability states. Unlike the static case, conditioning only on current r_t generally produces dependent group modes because of the mixture over previous reliability histories.

The projected filter computes the exact moment prediction within its conditional product approximation: flow[i,j] = mass[i] * T[i,j]; the predicted reliability mass is the sum over i; the conditional Bernoulli parameters are the corresponding flow-weighted means. It then applies a local Bayes update. Projection costs O(G) with two reliability states. It is exact for a single group or static reliability under the model, and loses dependence information otherwise. The exact reference enumerates 2^(G+1) joint states. The Rao-Blackwellized particle filter samples r_t from a locally fully adapted proposal and analytically integrates group modes conditional on each particle's reliability history; systematic resampling at ESS<N/2. No particle rejuvenation here. These filters model reliability, not the authority of an executable certificate.

Four group counts (4,8,32,64), four regimes (static, slow Markov, fast Markov, abrupt misspecified switch), 16 paired roots per cell. Every policy receives four probes and two certification attempts per group, interleaved in fixed order; the policy chooses certificate candidate types with the same greedy posterior-score rule. Model hazard supplied in the first three regimes, fixed .04 under abrupt switch. Exact enumeration runs only at 4 and 8 groups. 1408 trials total.

| Arm | Successful / 13824 | Reliability Brier | Group Brier | Measured CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Projected | 12193 | .18343 | .09948 | 1.04 |
| RB128 | 12184 | .18379 | .09909 | 1.72 |
| RB32 | 12143 | .18744 | .09824 | 1.44 |
| Static | 12143 | .25981 | .10256 | 1.05 |
| Nominal | 12115 | .49168 | .10375 | 1.08 |

The projected versus static gain is .0036169 successes per attempt, exploratory paired root-block bootstrap 95% interval [.00014468,.00730613] (16 root blocks shared across sizes and regimes, 10000 resamples). Exact reference on its smaller cells: 1299/1536, projected 1308/1536. Greedy selection based on exact beliefs need not maximize long-horizon expected reward, and finite-sample outcomes do not order posterior accuracy.

Eight forced-observation sequences with randomized group and observation type: static projected mean marginal error 1.54e-16 versus exact, dynamic .00245774. RB128 dynamic .01072469; RB2048 .00232385. The initial cyclic audit coupled probe kind and group, which hid cross-group dependence; this was corrected before reporting. A dedicated counterexample test confirms projection is not generally exact.

## 12: unknown switching rate

Five fixed candidate symmetric hazards (0,.015,.06,.18,.40), uniform prior. Weight the model bank by each projected component's observation likelihood. Discounted variant raises the previous weights to .985 before normalizing and updating. These are approximate likelihoods; the discount is a heuristic, not an exact hierarchical model. All policies except the known-rate reference ignore the regime label and supplied hazard; tests explicitly check this. Fresh public roots 42000-42015, three sizes (8,32,64), four regimes, six arms, 1152 trials.

| Arm | Successful / 13312 | Reliability Brier | Group Brier | Measured CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Known-rate reference | 11819 | .17102 | .09761 | 1.06 |
| Fixed .18 | 11795 | .22010 | .09914 | 1.06 |
| Fixed .04 | 11791 | .19464 | .09968 | 1.06 |
| Static | 11789 | .26241 | .09937 | 1.06 |
| Bank | 11778 | .18620 | .09653 | 4.14 |
| Discounted bank | 11775 | .18684 | .09659 | 4.11 |

Model averaging improves calibration versus the unknown-rate fixed arms without increasing certification yield, while consuming more CPU. Retain fixed projected filters as inexpensive controls; do not promote a bank by its Brier score alone. The known-rate reference is supplied the correct hazard except for the abrupt switch, where it uses .04. Fixed probe schedules exclude the acquisition/abstention decision. The simulator exposes no real verifier data; certificate scores are synthetic environment outcomes. Correlated nonlocal observations, actively acquired evidence, cost-benefit escalation and independently held roots remain future experiments.

## Operator gate

Before a deployment or model fit: freeze source and root custody; compare simple fixed-rate projection, model averaging, exact small-state reference and calibrated greedy on actual tool outcomes; estimate model selection and planning CPU costs. Test calibration-triggered escalation on prospective data and measure real utility and delay. Separate epistemic reliability from deterministic authorization; a posterior score never overrides the independent verifier. Keep Inkling calls local and use existing approved runners. No live privileged execution.
