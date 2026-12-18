# DG-TASTE-07: robust acquisition and model criticism

This stage uses new seed namespaces for levels 13–15 and retains the
twelve context labels. It is a shared procedural Boolean world, not twelve
independent scientific simulators.

The original core and compound grammar is expanded by parity and threshold
functions over more features than the original arity. Extension programs
are [kind,threshold,flip,sorted feature IDs]; kind 0 parity has threshold
0, kind 1 threshold is 2..size-1, and flip is 0 or 1. Remove semantic
duplicates and any overlap with the original classes. Outside-model worlds
use selector-controlled multiplexers rejected if their truth table belongs
to any class. This is a specific OOD family rather than universal novelty.
World class is stratified using a root-keyed permutation over four contexts
and index blocks. Keep the root private, do not expose the class label or
grouped evaluation metadata, and randomize task order for live trials.

Four exact Bayesian panels put relative prior masses on (core,compound,extension):
base=(1,1,0); nominal=(1,1,1); skeptical=(4,4,1); broad=(1,1,4).
Within each class use a uniform prior over distinct truth tables. Noise
is fixed as in DG-TASTE-05. The ambiguity set varies only class priors.
The robust acquisition objective is the minimum one-step target risk
reduction per cost across nominal, skeptical and broad panels, not a
multi-step minimax policy or worst-case realized Brier objective.

## Required research receipt

Each submission includes a constructed extension program in addition to
the original compound challenger, and a robust_receipt. It contains:

- Exact marginal likelihood by class, extension-versus-original Bayes
  factor, nominal extension posterior, proposed program's likelihood and
  semantic class sizes.
- Fair-coin-to-model likelihood ratios for original and expanded mixtures.
  Under the corresponding Bayesian predictive null and a common predictable
  query policy this is a likelihood-ratio e-process against a fair-coin
  alternative. It is not a general-purpose misspecification detector,
  p-value, or uniform frequentist guarantee for each hidden truth table.
- Original-model alarm at e >= 10; this is a weak, fixed diagnostic.
- Each affordable experiment's exact downstream Brier risk reduction per
  cost, risk after it, and worst gain among expanded panels, plus
  exact-fill feasibility.
- Target predictive probabilities under all four panels, and their range.
  This range is prior sensitivity, not a calibrated prediction interval.
- Accumulated spend. Prior-stage receipts and leave-last-out checks remain
  under the original grammar. The submitted forecast may differ; actual
  forecast error is scored independently.

The checker validates these quantities before releasing an observation.
The finish record includes forecasts and research notes; the latter are
checked structurally only. The simulator's outside-model flag and final
labels stay private. Train export omits grades. Offline replay does not
establish external model preregistration. No BPD activation or neural
model evaluation has taken place.

## Controls

base: target risk reduction and predictions under original grammar.
expanded: nominal acquisition and nominal prediction.
robust: worst gain over the three expanded panels, nominal prediction.
random: random exact-fill query, nominal prediction.
adaptive: switch to robust acquisition and nominal prediction if extension
posterior >= 1/3 or original-model alarm; otherwise base. This switch can
reverse as evidence arrives. adaptive_stop uses that switch and stops
if the best per-cost gain is below 0.001. Paid arms preserve exact fill
when attainable; stopping is compared separately. Controls share targets,
noise draws, queries and budget. Predictor and acquisition both change
when comparing original and expanded; robust versus expanded isolates
acquisition under a shared predictor.

## Corrected public diagnostic

Public root: public-dg-taste-07-diagnostic-20261201. Not a sealed root.
One world per context for levels 13 and 14, six worlds per hidden class,
24 worlds total. All 144 transcripts verified, all five paid arms spent
the exact budget in every world. The stop arm exhausted budget on 22/24.
An earlier run had a predictable class assignment; its metrics are
discarded. The corrected level-15 four-context rerun timed out and is
excluded. All 12 focused tests passed after the correction, including
exact explicit conditional-risk checks at all three levels.

| Arm | Holdout Brier | Expected Brier regret | Mean spend |
|---|---:|---:|---:|
| base | .232046 | .140646 | 5 |
| expanded | .204056 | .121767 | 5 |
| robust | .188148 | .107812 | 5 |
| random | .206208 | .119335 | 5 |
| adaptive | .208580 | .128110 | 5 |
| adaptive_stop | .208529 | .127917 | 4.708333 |

| Class (n=6 each) | Base | Expanded | Robust | Random |
|---|---:|---:|---:|---:|
| Core | .090070 | .163330 | .097614 | .146572 |
| Compound | .171892 | .215841 | .206960 | .233871 |
| Extension | .294800 | .138565 | .157881 | .160459 |
| Outside | .371422 | .298490 | .290137 | .283931 |

Robust minus base paired Brier contrast -.043898, descriptive 4000-resample
episode bootstrap interval [-.089233,-.005201]. Robust minus expanded
-.015908 [-.043193,.008590]; robust minus random -.018061
[-.043226,.009706]. These are exploratory intervals from a small public
stratified sample, not independent confirmation. Robust transcript mean
101939 bytes (not tokenizer count). The model alarm fired on only 1/24
robust worlds; it does not establish adequate OOD detection.

## Run

From an editable installation set private DG_TASTE_ROOT. Keep generated
evaluation files and roots outside the policy and out of pretraining.

    python -m pytest tests/unit/test_taste_robust.py
    python -m datagoblin.training_gym.taste_robust_bench --difficulty 13 --workers 4 --output runs/taste07-13.json
    python -m datagoblin.training_gym.taste_robust_bench --difficulty 14 --workers 4 --output runs/taste07-14.json
    python -m datagoblin.training_gym.taste_robust_bench --difficulty 15 --task-start 1 --task-end 4 --workers 4 --output runs/taste07-15a.json
    python -m datagoblin.training_gym.taste_robust_cli labels --split train --difficulty 13 --count 32 --arm robust --output runs/taste07-train13.jsonl
    python -m datagoblin.training_gym.taste_robust_cli export --split dev --count 32 --output runs/taste07-dev.jsonl
    python -m datagoblin.training_gym.taste_robust_cli replay --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste07-score.jsonl

Limit workers to hardware capacity; high-level exact fractions and full
frontier receipts are expensive. Train-only labels include observations,
registered work and disclosed query results, no holdout labels or grades.
Use --count 256 across all three levels for a 9216-trajectory target
after profiling. Tokenize and shard, and do not claim the corpus is
materialized by this PR. Further work: stronger predictive checks and
learned OOD detection, agent-invented extension grammars rather than
programs in a supplied grammar, calibrated abstention, independent
sealed-root confirmation, native research tasks and live BPD trials.
