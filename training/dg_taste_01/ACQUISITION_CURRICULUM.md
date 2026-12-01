# DG-TASTE-06: target-aware experimental acquisition

A new version and seed namespace for the levels 13–15 Boolean intervention
worlds, not three additional difficulty levels. All 12 context labels are
retained. Targets are public covariate rows and their outcomes stay private.

For history D, the current Bayes Brier risk is the average target predictive
variance R(D) = mean[p_t (1-p_t)]. A candidate binary query q reduces expected
risk by G(q) = mean_t Cov(Y_q,Y_t | D)^2 / Var(Y_q | D). This follows from
total variance and the affine conditional expectation of Y_t given binary
Y_q. With conditionally independent symmetric observation noise, covariance
equals (1-2e)^2 Cov(f(q),f(t) | D). Query and target pools are disjoint.
The implementation groups hypotheses with equal integer posterior mass and
uses bitset intersections to obtain exact first and second moments.

Each preregistered request contains an acquisition receipt, in addition to
the earlier compound-model evidence and forecast. The receipt lists current
risk, total spend, every affordable query's predicted probability, exact
one-step risk reduction, expected risk after the query, gain per cost,
predictive disagreement per cost, and information gain about the latent
truth table (H(p)-H(e), rounded to microbits). A subset-sum feasibility flag
identifies actions preserving the ability to exhaust the remaining budget.
The session checks the entire receipt before disclosing the outcome.
Finish requests include the remaining frontier as well as forecasts and
leave-last-out sensitivity. The verifier does not require any particular
acquisition policy; the submitted forecasts receive their actual score.

## Experimental arms

- target: largest exact target risk reduction per cost.
- disagreement: largest query predictive variance per cost.
- information: largest global truth-table mutual information per cost.
- random: uniform sampling over exact-fill-feasible queries.
- no_query: expanded posterior without purchased evidence (zero budget control).

All four paid reference arms share the same generated worlds, labels,
posterior predictor and budget. The exact-fill gate preserves matched spend
whenever the original budget is attainable. If no exact fill exists, the
reference falls back to affordable queries; report any unmatched spend.
Query counts may differ. All policies use one-step acquisition, not a
multi-step optimum. Reference selection is programmatic and deterministic
except for the seeded random arm.

## BPD and compute controls

Use the same sealed roots, terminal predictor or frozen checkpoint,
candidate IDs, total experiment spend, generated-token budget and wall-clock
cap. Compare target analytical selector, learned activation-feature selector,
shuffled-feature control, loss-based selector and equal-compute extra depth.
Record candidate activations locally if authorized, pre-outcome scores,
selected IDs, feature probe training split, query cost, final Brier regret,
and paired per-world contrasts. The exact target gain is a train-only
supervision target for a learned selector, not an activation feature.
For evaluation, never provide exact target scores to the learned selector
as an input when claiming independent acquisition skill; its receipt may
be computed in a separate evaluator after the action is locked. The present
Session requires the receipt at submission, so a live adapter must separate
selection and certificate computation to implement this comparison.
No model activations, BPD probe fit or neural run are supplied here.

## Run

Set a private evaluator-only DG_TASTE_ROOT from repository root after
editable install. Do not commit roots, generated runs or hidden targets.

    python -m pytest tests/unit/test_taste_acquisition.py
    python -m datagoblin.training_gym.taste_acquisition_cli labels --split train --count 32 --output runs/taste06-train.jsonl
    python -m datagoblin.training_gym.taste_acquisition_cli diagnostic --count 2 --arm target --output runs/taste06-target.jsonl
    python -m datagoblin.training_gym.taste_acquisition_cli export --split dev --count 32 --output runs/taste06-dev.jsonl
    python -m datagoblin.training_gym.taste_acquisition_cli replay --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste06-score.jsonl

Labels are train-only and contain the public transcript without final
hidden labels or grades. Diagnostics and scoring are private. Use
independent train/dev/test custody. Offline replay verifies consistency,
not live preregistration by an external model. Contexts share one Boolean
generator; actual scientific transfer and open-ended research novelty are
unmeasured. The exact acquisition formula is model-relative and can fail
under grammar misspecification. The extra certificate is lengthy; use
lossless fractions and measure exact tokenizer lengths before packing.

## Public paired diagnostic, 2026-12-01

A public diagnostic root (public-dg-taste-06-diagnostic-20261201; never use
as a sealed evaluation root) produced 72 worlds, 2 per context and level.
All 360 arm-world transcripts verified. The four paid arms each achieved
exact per-world budget exhaustion on all 72 worlds. The zero-query arm is
a separate control. A four-process local run took 67.89 seconds.

| Arm | Brier | Expected regret | Model risk reduction | Spend | Queries |
|---|---:|---:|---:|---:|---:|
| Target | .208593 | .101313 | .038399 | 6 | 5.722 |
| Disagreement | .203634 | .096268 | .032305 | 6 | 5.972 |
| Information | .202052 | .094673 | .032786 | 6 | 5.889 |
| Random | .215321 | .099936 | .018799 | 6 | 4.194 |
| No query | .231814 | .119761 | 0 | 0 | 0 |

Target minus random paired Brier contrast: -.006729, 4000-resample
episode-level percentile interval [-.021023,.006601]; target won 41/72.
Target minus information: +.006540, interval [-.002232,.016199].
Target minus disagreement: +.004958, interval [-.003672,.013818].
These descriptive intervals are not confirmation on independent roots.

Target Brier by class: core .128098 (28), compound .198054 (25), outside
grammar .341083 (19). Information: .128408/.199117/.314442.
Random: .145567/.222057/.309253. Target improves modeled risk more, but
outside-grammar error dominates the aggregate comparison. No claim of
statistically established superiority is supported.

Mean serialized target transcript size: 85,465 bytes, not a token count.
11 focused tests passed locally, including exact conditional branch
comparisons; a 12-world/60-rollout runner smoke verified all receipts and
matched all paid budgets. The label CLI produced 12 rows in its smoke.

Reproduce the paired benchmark with the public diagnostic root above:

    python -m datagoblin.training_gym.taste_acquisition_bench --count 2 --workers 4 --output runs/taste06-paired.json

Keep output under evaluator custody and use a fresh private root for later
confirmation. No neural inference, activation-based selection, or BPD
training was executed. The natural follow-up is a robust acquisition
selector that models posterior misspecification explicitly and is tested
on outside-grammar families excluded from training.
