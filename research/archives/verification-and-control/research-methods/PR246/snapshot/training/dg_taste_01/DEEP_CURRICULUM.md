# DG-TASTE-02: checked research work at levels 4–6

Adds 36 task/difficulty cells to DG-TASTE-01 (72 total). Pure Python; no provider calls.
Run the operator-owned generator outside the policy process, with a fresh private
DG_TASTE_ROOT. Only the public observation may go to the policy. Do not train on
dev/test prompts, receipts, diagnostic roots or generated evaluation outputs.

## Rollout contract

Each public row includes the task, objective, expected evidence fields, score units,
and one deterministic stress intervention. Return one JSON record with the same id
and these fields:

- action and alternative: distinct feasible integer arrays, ascending for subset tasks.
- selected_evidence and alternative_evidence: exact task-specific calculations and score.
- delta: selected score minus alternative score in the same units.
- stress.selected and stress.alternative: recalculate after the specified intervention;
  use null when infeasible.
- stress.best_action and stress.best_evidence: solve the altered problem anew.
- note.assumption, note.limitation, note.next_test: concise research-facing explanation.
  The note is checked for shape and bounded length only, not semantic correctness.
  Reference labels use templated notes, so these must not be presented as expert reviews.

For TASTE-03, a truth_mask is an integer bitset: bit b is the prediction for input row b.
The original action is graded on the private full truth table. The evidence and stress
are graded using the public rows. For TASTE-08, the exact integer squared-error numerator
ranks forecasts under the declared predictive model. This version has no realized
Bernoulli outcome or measured calibration. For TASTE-12, divide payoff numerators by
10 times the posterior normalizer to obtain expected utility; the final payoff row is
a stop action. Rates are in tenths. Use arbitrary precision integers, including for
large truth masks and posterior numerators. A JavaScript Number roundtrip can corrupt
the certificate. Different optimal actions under stress are accepted.

The grader returns separate action validity, optimality, reward, work_verified,
note_present and joint_pass. A correct action without a certificate keeps its action
reward but fails joint_pass. Verbosity receives no score. Reference and verifier share
public objective code; independent implementations and neural model trials are still
required before claims of scientific transfer. Do not equate an optimal procedural
answer with real scientific taste.

## CLI

From the root after editable installation:

    python -m pytest tests/unit/test_taste_deep.py
    python -m datagoblin.training_gym.taste_deep_cli diagnostic --count 2 --output runs/taste02-diagnostic.jsonl
    python -m datagoblin.training_gym.taste_deep_cli export --split dev --count 32 --output runs/taste02-dev.jsonl
    python -m datagoblin.training_gym.taste_deep_cli labels --split train --count 64 --output runs/taste02-train.jsonl
    python -m datagoblin.training_gym.taste_deep_cli score --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste02-score.jsonl

A count of 2 gives 72 episodes. Counts of 32 and 64 give 1152 and 2304.
Labels contain observation, response and grade. Use only the observation and
response as supervised data. Diagnostics are train/dev only. Prediction files
are JSONL with id plus response fields at top level. Score output stays private.
Missing responses fail validation. Duplicate IDs are rejected before output;
unexpected IDs cause a nonzero exit after writing, so discard partial results.

## Trial evidence (public diagnostic, not held-out test)

DG-TASTE-01 original source blob af3ccad37c4ddb088ca94988e8eb7de7fd19f6e1:
a separately written observation-only solver on eight worlds per task per level
obtained 288/288 valid, 288/288 optimal expected utility; T08 realized Brier reward
0.86708333; all other tasks mean reward 1.0. The test root was public and is excluded
from prospective evaluation.

For this revision, the explicit search reference solved 72/72 public diagnostic
episodes with joint_pass. Local pytest: 37 passed. The reference shares evidence
routines with the grader, so this is smoke qualification rather than independent
validation. Full repository CI and Ruff were not run locally. No generated run
or evaluation root is committed.

## Next BPD stage

Measure answer-only reward and certificate joint-pass separately. Match total
generated tokens and actual compute across fixed depth, uniform reinvestment,
loss selector, learned BPD selector, shuffled feature control and extra-depth
arms. Train on checked public certificates; never expose verifier state to the
policy. Add adversarial evidence changes, separate generators, semantic duplicate
audits, and independently implemented arithmetic/graph certificates. Compare
held-out native experiment decisions before claiming research-taste transfer.
