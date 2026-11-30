# DG-SURGEON-53/55/56/57: recurrent slate scheduling and calibrated fallback

Public CPU-only weighted recovery experiment. This trains an actual small recurrent
neural model in NumPy, distinct from any Baby Goblin, TRM or LDT checkpoint.
No real kernel operations or privileged execution.

## Architecture and training

The scheduler receives the entire current slate of eligible root-query refinements,
each described by the existing 15 observable features from SURGEON-48. For candidate i
and recurrent pass t, use a shared update

    H_i(t+1) = tanh(X_i W + H_i(t) R + mean_j(H_j(t)) C + b)
    score_i(t+1) = H_i(t+1) v

with H_i(0)=0, hidden width 12, and three passes. Padding is masked before aggregation.
Parameter count: 180 + 144 + 144 + 12 + 12 = 492. The network is equivariant to candidate
permutation, with the usual caveat that the planner's index-based tie-break can choose
different tied candidates. It is a slate message-passing recurrence, reset on each
scheduler decision, not a temporally persistent agent or language model.

Use the best rate of potential decrease over one or two exact cold transactions from
SURGEON-50/52, with beta=0.25. Convert the relative rates to soft listwise targets by
normalizing by the maximum rate and applying a softmax with multiplier four.
All exits receive cross-entropy supervision. Train three initialization seeds
(19,29,43) for 28 epochs using NumPy backpropagation through time and Adam, learning
rate .003, approximately 64 slates per minibatch.

Training data: four families (pairs, triple, overlap, hard proxy), width six, seeds 0..2,
proxy strengths 1/4, horizons 2/3 and three random refinement trajectories per problem.
The 24 underlying problems supply 2,150 slate examples and 9,252 eligible-alternative
labels. Slates within one trajectory are dependent; counts are not independent roots.
Offline labels use exact candidate receipts and cold search/admission/replay costs,
not online cache behavior. No evaluation or calibration oracle labels enter the fit.

| Seed | Initial CE pass 1 | Final CE pass 1 | Initial CE pass 3 | Final CE pass 3 |
|---:|---:|---:|---:|---:|
| 19 | 1.358455 | .986530 | 1.370577 | .967300 |
| 29 | 1.413564 | .988677 | 1.418942 | .966763 |
| 43 | 1.327798 | .987970 | 1.313155 | .967965 |

## Safety and compute accounting

The model returns one finite score per eligible candidate. It can rank refinements
only; it has no authority to admit a claimed value, alter the certified interval or
authorize recovery. Nonfinite/wrong-shape scores and callback exceptions use the
optimistic alternative, with already incurred model work still charged. This interface
assumes the caller supplies an appropriately bounded predictor; it is not a security
sandbox for arbitrary Python code.

All chosen recipes use the previous independent retained checker and positive-witness
replay; only a completed charged transaction changes the root certificate. The ledger
charges candidate scans, static/global feature extraction, one vector update per
candidate per recurrent pass and one output-score unit per eligible candidate, plus
search, verification, replay, aggregation and setup. The neural unit is coarse and
does not equate the cost of a dense vector update with that of a memoized symbolic solve.
Wall time is reported separately. Offline training, calibration and final external
audits are outside the online ledger. Capacity eight is per search/check/replay cache;
it is not a total memory cap.

## Calibration and public evaluation

Before running evaluation, calibrate seed 19 at three passes on six separate
training-family models (triple, overlap, hard proxy; width 7, seeds 12/13, strength 2).
For each work budget 256/1024/4096, consider score margins 0/.5/1/2/infinity
relative to the optimistic alternative. Select the minimum mean certified gap,
then mean actual regret, then prefer the larger margin on ties. Infinity means
bypass model evaluation entirely and use the existing optimistic scheduler.
This is empirical calibration on small public fixtures, not a formal performance
guarantee or a calibrated posterior probability of model correctness.

| Budget | Unguarded RNN mean gap | Best finite threshold gap | Optimistic bypass gap |
|---:|---:|---:|---:|
| 256 | .390198 | .390198 | .282304 |
| 1024 | .183929 | .152744 | .087759 |
| 4096 | .076156 | .055629 | .054336 |

All three calibrated thresholds are infinity. The guarded arm is thus exactly
the existing optimistic scheduler, with no learned inference overhead.

Public evaluation is frozen in code before execution: two previously unused
predicate/support families (fan disjunction, deterministic XOR proxy), widths
6/7, seeds 40/41/42, strengths 2/8: 24 models, horizon three. Three budgets,
seven arms: optimistic, prior learned, trained one-pass exit, three-pass
seeds 19/29/43, and calibrated guard. 504 evaluation audits and 90 calibration
runs. Both cohorts use the exact original positive-mass support. All outputs
are checked against the full-depth scalar optimum, then independently reconstruct
their receipts and replay their lower policy with zero retained entries.

| Budget | Scheduler | Mean gap | Mean regret | Online ms summed |
|---:|---|---:|---:|---:|
| 256 | Optimistic | .276675 | .206741 | 15.98 |
| 256 | Prior learned | .282995 | .206741 | 14.69 |
| 256 | RNN 1 pass | .292296 | .206741 | 20.72 |
| 256 | RNN 3 passes seed19 | .326675 | .206741 | 16.62 |
| 256 | RNN 3 passes seed29 | .326675 | .206741 | 16.45 |
| 256 | RNN 3 passes seed43 | .326675 | .206741 | 17.65 |
| 1024 | Optimistic | .115117 | .064438 | 58.15 |
| 1024 | Prior learned | .119602 | .064438 | 60.96 |
| 1024 | RNN 1 pass | .126370 | .065089 | 71.23 |
| 1024 | RNN 3 passes seed19 | .142435 | .072501 | 69.78 |
| 1024 | RNN 3 passes seed29 | .142435 | .072501 | 72.41 |
| 1024 | RNN 3 passes seed43 | .148685 | .078751 | 67.61 |
| 4096 | Optimistic | .045976 | .000149 | 138.20 |
| 4096 | Prior learned | .062199 | .012050 | 171.28 |
| 4096 | RNN 1 pass | .062199 | .012050 | 167.11 |
| 4096 | RNN 3 passes seed19 | .048348 | .000267 | 182.94 |
| 4096 | RNN 3 passes seed29 | .049775 | .000041 | 185.44 |
| 4096 | RNN 3 passes seed43 | .048890 | .000765 | 193.34 |

The guarded arm reproduces the optimistic gap and regret exactly at every budget.
The optimistic heuristic has the tightest mean certificate at each budget. At 4096
all three-pass seeds improve mean gap over the one-pass primary exit, but not over
optimistic. Seed 29 has a smaller mean actual regret than optimistic at 4096 while
requiring more charged work and leaving a wider certificate. No learned superiority
is established. At budget 256 the primary three-pass model spends 3,342 of 6,144
total charged units across the 24 evaluation models on recurrent updates and output
scores alone (54.4%), before feature and scan charges. The primary one-pass model
spends 2,184/6,144 (35.5%). At budget 4096 not every run consumes the full cap:
optimistic uses 64,746 units, one-pass 68,046, three-pass primary 76,222.

All tests use public synthetic data, no blinded evaluation steward. The experiment
does not isolate the value of recurrence from the cost of richer features, nor
establish general wall-clock performance on larger problems. A lower training
loss is not evidence of beneficial online allocation.

## Receipt

Executed locally with Python 3.13.5, NumPy and OPENBLAS_NUM_THREADS=1.
Final campaign 6.84 s process elapsed, 106,948 KiB peak RSS; data generation,
three model fits, prior ranker fit and calibration took 3.989 s together.
Five focused pytest tests passed in 7.39 s, including permutation and padding
equivariance, supervised loss at all exits, failure and nonfinite score fallback,
infinity bypass equality, deterministic support and large-budget convergence,
zero-capacity checks, and the full campaign.

Implementation Git blob 2814f97d8a1eadc6af4ee43ca2b1afe7d59db7f1 and test
blob f6647ce95e533851700ec90d6c70385ee7588084 match the locally tested files.
Local dependencies match recipes 6f30d31acd087140bb229651f8810f2e41e2bdbd,
total 128f0088a00c7b5fd1dbfdb35df0fdfa955c4560, reuse
1d1789e89ded4a7562089407160ffd78e34a14ac and multistep
cb0ae969ff226d8ab6bdaeeb1381b1adf2db3984. Local tests used matching source
modules, not a full repository checkout. Local Ruff and Lean unavailable.
Prior SURGEON-50/52 CI run 46369822847 succeeded. New full-repository CI is separate.
The draft PR was reported non-mergeable before this campaign; the base branch
was left untouched.

Run:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_recurrent
python -m pytest tests/unit/test_surgeon_recurrent.py
```

Recommendation: keep optimistic scheduling as the default. A next research
gate is reducing decision overhead, e.g. a budget-aware first-stage selector
that avoids invoking the learned model unless enough work is left for an
admissible improvement. Distill sequences against a stronger exact budgeted
scheduler teacher and use an independent sealed cohort. Real Baby Goblin
checkpoint qualification (SURGEON-54), BPD experiments and Lean refinement
remain outstanding. No weights or generated runs committed.
