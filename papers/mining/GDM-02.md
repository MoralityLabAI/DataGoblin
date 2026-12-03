# GDM-02: finite-pilot acquisition and adaptive escalation

2026-12-03. Continuation of [GDM-01](GDM-01.md). Code: [gdm02.py](gdm02.py).

## Method

Eight binary features, fixed full-acquisition budget 7, independently randomized feature costs 1–3. Each root draws different latent input biases, target identities, feature permutations, label noise and decoy/duplicate noise. Six families: parity of order 2, 3, 4, 5; majority of three; independent-label null. Some parity targets exceed the budget. Report target recovery conditional on feasibility, and population utility/regret on every root. Target feasibility is an evaluator label, not a policy input.

A policy sees public costs and an API for cached scores on 384 sampled pilot rows. A candidate score fits a Laplace-smoothed categorical predictor (pseudocount 0.5 per label) on the first 192 rows, evaluates log loss on the other 192, and subtracts 0.02 bits per full-acquisition unit. Each distinct score query costs 0.001 bit-equivalent units; a newly previewed feature costs 0.003. The policy is capped at 160 distinct queries and eight previewed features. Full-acquisition choices are irrevocable within the simulated search, but actual fitting happens after all choices, on a disjoint 1024-row sample. All searching arms preview all eight features in this pilot; this does not establish an advantage for selective data preview. The pilot API is a cooperative software boundary, not a sandbox against malicious policies.

Population probabilities are enumerated from all 512 underlying bit assignments. The evaluator integrates expected log loss exactly (up to floating-point arithmetic) over the latent distribution. The oracle maximizes population mutual information minus acquisition cost over every affordable subset, including the empty set. It omits search/preview costs and uses the Bayes-optimal predictor, making regret an upper-bound comparison that includes finite-sample model error. Net policy utility subtracts both query and preview costs from the population gain of the fitted predictor. Cost conversion factors are declared assumptions, not measured token prices or CPU energy costs.

Greedy searches one-feature extensions; fixed joint search considers extensions up to depth 2/3/5 before committing the best. The adaptive gate searches successively deeper extensions until estimated improvement meets a scalar threshold, the cap is reached, or depth 5 is exhausted. It can stop. Random selects feasible features without estimating utility and has no stop rule. The scalar gate is calibrated on 48 disjoint development roots, maximizing mean net utility over six prespecified thresholds; confirmation is 72 fresh roots with six paired policies. No hidden confirmation population, fitted model, target, family or oracle label is passed to choose().

## Reproduction and measured results

    python papers/mining/gdm02.py --self-test --seeds 12 --dev-seeds 8 --records > gdm02-results.json

Local exit 0, 6.25 s wall, 104464 KiB peak RSS (including all results/traces). Tested Git blob SHA 1301f02a99cab535f7c4511dd7a99f7664adae88. Self-tests verify probability normalization, entropy ordering, score-cache and preview/query caps, repeatability, budget and nonnegative oracle regret on small fixtures. This is not a repository-wide test or a CI result. The CLI uses only Python standard library and requires Python 3.10+.

Development mean net utility:

| Threshold | Net |
|---:|---:|
| 0.00 | 0.158440 |
| 0.05 | 0.203083 |
| 0.10 | 0.218716 |
| 0.20 | 0.222711 |
| 0.35 | 0.238500 |
| 0.55 | 0.228292 |

Frozen gate: 0.35. Confirmation (72 roots per arm; 432 records):

| Arm | Net utility | Utility before search charges | Oracle regret | Mean queries | Mean acquisition cost | Parity recovered / feasible |
|---|---:|---:|---:|---:|---:|---:|
| random | 0.021118 | 0.021118 | 0.341498 | 0.00 | 6.917 | 4/32 |
| greedy | 0.142184 | 0.181378 | 0.181237 | 15.19 | 2.264 | 1/32 |
| joint2 | 0.174649 | 0.248524 | 0.114091 | 49.88 | 2.597 | 12/32 |
| joint3 | 0.193917 | 0.311959 | 0.050656 | 94.04 | 3.264 | 24/32 |
| joint5 | 0.208577 | 0.353813 | 0.008803 | 121.24 | 3.847 | 32/32 |
| adaptive | 0.232072 | 0.354558 | 0.008057 | 98.49 | 3.861 | 32/32 |

Adaptive vs joint5: 18.76% fewer distinct score queries and 11.26% higher mean net utility under the declared cost weights. Paired bootstrap on the 72 confirmation roots (5,000 resamples with replacement, seed 12423, percentile indices 125 and 4874): net improvement vs greedy +0.089889 [0.038242, 0.144948]; vs joint2 +0.057423 [0.017070, 0.103306]; vs joint3 +0.038155 [0.011927, 0.069564]; vs joint5 +0.023496 [0.016778, 0.030889]. These are descriptive pilot intervals, unadjusted for multiple comparisons, using a balanced synthetic family mixture and pooled root resampling.

Adaptive per-family results:

| Family | Net | Regret | Queries | Recovered / feasible parity |
|---|---:|---:|---:|---:|
| parity2 | 0.498435 | 0.008071 | 59.83 | 12/12 |
| parity3 | 0.397607 | 0.009784 | 94.00 | 12/12 |
| parity4 | 0.186382 | 0.013703 | 123.67 | 7/7 |
| parity5 | 0.006233 | 0.003488 | 110.42 | 1/1 |
| majority3 | 0.451492 | 0.012498 | 80.08 | n/a |
| null | -0.147714 | 0.000798 | 122.92 | n/a |

The gate stopped without purchasing any full data on all 12 null roots, but spent 122.92 queries per null root, compared with greedy's eight. A mere positive-gain gate is insufficient as an economical stop policy. Parity5 recovery has only one affordable confirmation example; increase this stratum before drawing conclusions. Results depend on the synthetic prevalence, cost weights, candidate count, shared pilot noise and scoring model. In particular, a label-correlated decoy is present in signal worlds and absent in null worlds, so marginal signal can leak family-level clues. Reusing one pilot validation split can overfit search; the exact population evaluation detects resulting utility loss but does not prevent it.

## GDM-03: stopping under hidden synergy

Preregister next work:

- Add cue-matched null worlds, pure parity without a predictive decoy, and low-signal additive worlds. Match singleton marginals across null and parity worlds. Independently balance affordable order-4 and order-5 strata rather than filtering only at report time.
- Add a finite probe budget below the number of columns. Allow candidate scheduling based on public metadata and observations. Distinguish acquiring a pilot column from evaluating a subset and from buying full evidence. Introduce separately charged resampling to test whether an apparent interaction replicates.
- Separate development gate fit, held-out structural family transfer and confirm roots. Evaluate stop/continue/deepen actions under multiple cost weights and report cost-benefit curves and per-family uncertainty.
- Compare fixed-depth, random joint probes, calibrated threshold, conservative sequential testing, MDL and a learned gate. For a truly pure k-parity of independent uniform bits, all strict-subset marginals are identical to the corresponding independent-label null. Under an exact marginal-query interface (or independent samples per query), this yields an indistinguishability obstruction until a query contains all planted inputs. It is not automatically a lower bound for arbitrary joint statistics of reused pilot rows.
- When a joint rule earns replicated utility, construct a canonical reusable predicate and charge its description length and provenance. Test whether promotion improves subsequent roots containing the same compositional pattern while respecting source/structure splits.

Do not optimize the gate against the confirmation roots reported here. The new benchmark needs fresh seed namespaces and structurally distinct generators.

## DataGoblin handoff

The optional --records flag emits reproducible trajectories and evaluator labels. Keep policy-visible trace (cost vector, queried masks/scores and chosen trajectory) separate from family, seed, oracle, target recovery, regret and post-acquisition reward before training. The trace is a reference format, not a finalized dataset: it does not yet include per-event acquisition action timestamps or explicit verification hashes. No real data ingestion, LLM rollouts, model training or learned neural selector has been executed. These files are original synthetic benchmark code and research notes.
