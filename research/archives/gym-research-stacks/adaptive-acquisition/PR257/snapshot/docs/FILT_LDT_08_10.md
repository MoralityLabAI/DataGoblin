# FILT-LDT-08 through 10

The previous full GitHub pytest job passed 715 tests with 14 skipped. Both jobs failed Ruff; this branch fixes its own RUF021 in filtration_distill.py. Five other lint violations in research/agent_authority are outside this change. No promotion or merge.

## Reproduce

    export OPENBLAS_NUM_THREADS=1
    python -m datagoblin.hillclimb.filtration_scale --roots 16 --out /tmp/filt08
    python -m datagoblin.hillclimb.filtration_curation --roots 16 --train-roots 32 --repeats 3 --out /tmp/filt09
    python -m datagoblin.hillclimb.filtration_queue --roots 32 --out /tmp/filt10
    python -m pytest tests/test_filtration_scale.py tests/test_filtration_curation.py tests/test_filtration_queue.py

All three modules are registered under research_loop, offline, no promotion metric. Five focused tests passed locally. The combined trial count is 4032. Seeds are public diagnostic fixtures. All results are synthetic. Policy CPU and simulated work are distinct; no GPU or external model execution.

## 08: exact conditional factorization

Assume a static latent reliability r, independent group hypotheses z_g conditional on r, and observations whose conditional likelihood depends only on r and the observed group's mode. Then the posterior factors as p(r|E) product_g p(z_g|r,E_g). Multiply the two reliability weights by the local marginal likelihood, normalize, and update only that group's conditional beliefs by Bayes. By induction, the factorization is exact. With R reliability states and G binary hypotheses, storage is O(RG), local update O(R), and computing all marginals O(RG). The full joint has R*2^G states. The binary reliability audit compares against enumeration with maximum error 4.44e-16; tests check several group counts.

864 trials (4, 16, 64 groups; strong, weak, and midstream reliability switch; 16 paired roots per regime and size; 6 arms). Equal four observations and two certification attempts per group. The models are deliberately static even in the switching regime; this is a misspecification test. Scores count simulated valid outcomes only. Gibbs resample-move is a single Gibbs sweep targeting the static posterior after ESS-triggered multinomial resampling. It mitigates static-mode collapse but is not an exact draw or a guarantee under drift.

| Arm | Certifications passed / 8064 | Mean root Brier | Measured policy CPU seconds |
| --- | ---: | ---: | ---: |
| Factored | 7141 | .12449 | .498 |
| Nominal | 7070 | .13449 | .492 |
| Particle64 | 4751 | .30730 | 1.202 |
| Particle256 | 4973 | .25984 | 1.815 |
| ESS256 | 5391 | .21775 | .837 |
| Gibbs256 | 7112 | .12559 | 1.832 |

## 09: downstream curation

11564 regenerated train-only targets, 4096-row candidate pool per selection seed, common 64-row pilot within each seed, budgets 128 and 512 total training rows; 30 quadratic fits and 2400 policy trials. The 3 selection seeds reuse the same 80 test environments. Actual small ridge regressors are fitted. All use public synthetic branch features; the logdet arms use normalized 27-dimensional features as a low-rank gradient proxy, not actual recurrent gradients or DPP sampling. Greedy rank-one Sherman-Morrison updates select by marginal log determinant of a ridge information matrix. The weighted variant uses clipped residual quality. Candidate labels are available to every selector; the experiment constrains admitted training rows, not acquisition labels or end-to-end CPU.

| Arm | 128 | 512 |
| --- | ---: | ---: |
| Uniform | 1291 | 1332 |
| Residual | 1146 | 1306 |
| Balanced | 1216 | 1320 |
| Logdet | 1289 | 1337 |
| Weighted logdet | 1290 | 1346 |

Weighted logdet at 512: paired mean gain .05833 admissions/episode, exploratory root-blocked bootstrap CI [-.04583,.16667], averaging over the three fit seeds before resampling roots. No established advantage; selection + fit CPU .181 vs .0195 seconds total for the three fits. High residual selection degrades small-budget policy performance. All arms cover all 16 action/regime strata in this fixture; the balanced arm concentrates on rare strata and residual tie-breaks. Generalization to new families and matched end-to-end compute is untested.

## 10: queue regulation

768 trials: 4 capacity/arrival regimes, 32 paired roots, 6 arms, 160 ticks. Finite workload cap 48, target 18. Greedy priority is calibrated public expected value per credit with a small age bonus. Backpressure adds a load-dependent admission price; integral control adds a clipped integral of load error; group debt adds a bounded group coverage bonus. No candidate can bypass the hard queue cap or simulated environment-owned certification.

| Arm | Passed | Mean workload backlog | Expired | Rejected |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 28790 | 17.09 | 9710 | 5099 |
| Greedy | 31290 | 14.94 | 11141 | 3289 |
| Evict | 31380 | 15.09 | 10867 | 3489 |
| Pressure | 31305 | 13.50 | 9518 | 5228 |
| Integral | 31084 | 11.44 | 7711 | 7673 |
| Debt | 31000 | 11.44 | 7855 | 7602 |

Each arm receives 117760 credits and 71089 candidate arrivals. The conservation test accounts for every arrival as attempted, expired, rejected (including evictions), or unresolved. Integral control trades ~.66% of greedy yield for ~23.4% lower average workload backlog; debt increases rare group successes from 1915 to 2098. These are descriptive finite-horizon results; the hard cap ensures bounded queue size by construction, not a proof of asymptotic stability or fairness. True quality is hidden from policy decisions; public probabilities are calibrated by construction. External tool authorization remains independent.

## Next local operator gate

Use the existing runner prompt. Prefer the exact factored reliability filter when its conditional-independence contract is justified. Measure violations with held-out reliability and correlated evidence diagnostics; use a dynamic latent-state reference on a small environment before adding approximate SMC for drift. For curation, freeze a common pool and token budget, compare uniform and the strongest prior selectors, then test BPD projected-gradient logdet/novelty at matched total compute using real student updates. For queue control, preregister a yield-loss tolerance and backlog/expiry/rejection/fairness constraints; independently verify each admitted output. Actual Inkling/Baby Goblin training, sealed roots, Lean proofs and CI are separate gates.
