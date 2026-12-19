# DG-TASTE-05: prospective theory construction and experimental design

Levels 13–15 add a prospective intervention environment across all twelve
research contexts (180 labeled task/difficulty cells across stages).
These twelve contexts share a Boolean response generator with different
feature vocabulary. They are not twelve independently implemented causal
worlds or extensions of the earlier task-specific payoff rules.

| Level | Binary features | Maximum literals | Core functions | Compound functions | Free observations | Query pool | Held-out rows | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 5 | 2 | 10 | 100 | 4 | 12 | 12 | 4 |
| 14 | 6 | 3 | 12 | 1,150 | 6 | 22 | 20 | 6 |
| 15 | 7 | 4 | 14 | 10,710 | 8 | 36 | 32 | 8 |

The challenger language consists of sorted, distinct signed features and
left-associated AND/OR/XOR compositions. Semantic duplicates are removed
by truth table, rather than counting redundant syntax as extra prior mass.
Each modeled class receives prior 1/2, uniformly over its distinct functions.
The evaluator draws a hidden core or compound function, or with probability
1/5 draws an outside-language all-feature parity function or its complement.
The latter is intentionally a narrow OOD family. Independent binary label
flips occur with probability 0.1 or 0.2. Initial observations, query inputs
and held-out prediction inputs are disjoint. Held-out labels never enter
the session observation or train transcripts. Forecasts condition on the
in-language model, even for genuinely OOD draws.

## Interaction and checked research work

An evaluator-owned Session accepts a query only after verifying its
preregistered evidence. It freezes the request, then discloses the outcome.
No repeats, queries outside the pool or overspending. Rejected requests
leave the evidence history unchanged. The policy may stop at any time.

Every query contains kind=query, row, a constructed compound challenger
program, a reduced-rational forecast, and receipt. The receipt includes:

- Evidence for each entire model class, expanded mixture evidence,
  Bayes factor, posterior class probability and semantic class sizes.
- Proposed challenger truth mask, likelihood, number of strictly better
  compound models, best core program, predictions on the accumulated
  observations and mismatched rows.
- For each affordable query: core, expanded and proposed challenger
  predictive probabilities, cost, and expanded predictive disagreement
  p(1-p)/cost. This is a greedy acquisition heuristic.

The finish request includes kind=finish, the revised compound program,
one forecast per holdout row, the corresponding model evidence and
prediction receipt, leave-last-observation-out expanded forecasts,
and bounded research notes (assumption, limitation, next_test).
Notes are structurally checked; semantic quality remains ungraded.
Forecasts are scored as submitted, so they can differ from reference
posterior forecasts. Use reduced n/d strings for probabilities and
decimal strings for truth masks. Report preregistered Brier score,
held-out Brier score, expected Brier regret to the hidden mechanism,
truth-table agreement of the final challenger, and experimental costs
separately. Completion/receipt validity is not predictive optimality.

For a prospective neural trial, run the evaluator in an isolated process;
the policy sees only Session.observation() and accepted query results.
Do not expose the Episode, Session internals, root or evaluator results
to the policy. The current CLI replay checks consistency of previously
recorded requests against regenerated outcomes; offline replay alone
does not prove that a real external agent preregistered them before seeing
the answers. A live IPC/model adapter and secure evaluator custody are
required for that claim. Generated runs and roots are not committed.

## Run

From repo root after editable installation, provide a fresh evaluator-only
DG_TASTE_ROOT.

    python -m pytest tests/unit/test_taste_prospective.py
    python -m datagoblin.training_gym.taste_prospective_cli diagnostic --count 2 --output runs/taste05-diagnostic.jsonl
    python -m datagoblin.training_gym.taste_prospective_cli labels --split train --count 32 --output runs/taste05-train.jsonl
    python -m datagoblin.training_gym.taste_prospective_cli export --split dev --count 32 --output runs/taste05-dev.jsonl
    python -m datagoblin.training_gym.taste_prospective_cli replay --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste05-score.jsonl

Replay input is JSONL with id and requests (the sequential request list).
Labels include the observation, registered requests, and disclosed query
results, but exclude final hidden labels and grades. Diagnostic mode is
train/dev only and its output remains private. Exclude dev/test data from
pretraining. Count 32 produces 1,152 transcripts; count 256 produces
9,216 transcripts. Use explicit token accounting before mixing into a
training run.

## Measured local diagnostic

72 shared public diagnostic worlds (2 per task label and level) with four
arms; all 288 transcripts passed certificate checks. Local tests: 40 passed.
The public test fixture is not a held-out root. CPU runtime for paired trial
approximately 34 seconds, four local processes.

| Reference arm | Holdout Brier | Expected Brier regret | Mean spent | Mean queries |
|---|---:|---:|---:|---:|
| Expanded greedy | 0.215465 | 0.097655 | 5.986 | 5.972 |
| Core greedy | 0.248291 | 0.135144 | 5.986 | 5.944 |
| Random query, expanded prediction | 0.214043 | 0.099341 | 6.000 | 4.097 |
| No query, expanded prediction | 0.226428 | 0.115205 | 0 | 0 |

On 20 compound worlds, expanded greedy Brier 0.213283 vs core 0.282485.
On 34 core worlds, 0.151369 vs 0.155961; on 18 outside-language worlds,
0.338962 vs 0.384697. Random acquisition slightly beats expanded greedy
on realized holdout Brier, while expanded greedy has slightly smaller
expected regret. These are exploratory shared-root results; the sampled
labels and OOD mechanism matter. Expanded greedy mean serialized transcript
29,987 bytes (not a token count). The reference and receipt checker use
the same posterior implementation, with separate hand-check fixtures.
Neural model performance, target-specific acquisition, richer OOD families,
calibration shift and live model adapters remain open. No real scientific
novelty or optimal acquisition claims are warranted.
