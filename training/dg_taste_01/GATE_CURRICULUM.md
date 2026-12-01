# DG-TASTE-09: learned prospective theory-registration utility

A learning experiment on levels 16–18, not new difficulty cells. Fork the
same DG-TASTE-08 Session at one preregistered checkpoint after one, two
or three common base-targeting queries at levels 16, 17 and 18. A public-only
reference search proposes one new theory. Register it in the treatment
branch; continue with base in the control. The control picks each remaining
query by its exact base target-risk reduction. Both branches receive
identical results and incur identical experiment spend. At finish the
treatment uses the registered theory/base mixture and the control the base.
Neither abstains. Both use the complete earlier Session verifier.
No further registration is permitted in this experiment.

The paired learning target is delta = continue Brier - register Brier
- description_bits * complexity_loss_per_bit. Positive delta favors
registration. It measures a conditional effect with a shared acquisition
policy and one reference proposal, not end-to-end adaptive research
utility or the benefit of all possible new theories. Realized target
noise contributes to the label. The comparison replays the same sampled
world and observations; the hindsight oracle is an upper bound, not
an available policy.

## Predecision feature contract

Twelve numerical features: description length, retrospective mismatch
advantage over the best base function, candidate mismatch rate, observed
history length, remaining budget, mean base target risk, mean squared
candidate/base disagreement on target and query rows, log peak criticism
e-value, log compound/base-class Bayes factor, maximum base query gain,
and noise rate. No hidden category, target outcome, root, or postfork
utility enters the snapshot. The snapshot has a stable SHA256 over public
state, candidate and registration receipt. The feature vector measures
observable structural evidence, not neural activations.

Train a real CPU ridge regression on prospective delta (fixed alpha=4).
Standardize with training moments only; tune the decision threshold on
dev from fixed quantiles and zero. Evaluate on separate roots. Compare
always, never, original mismatch/peak-e heuristic, learned zero threshold,
dev-tuned gate, shuffled-label fit, shuffled test features, exactly
rate-matched random and hindsight oracle. Primary endpoint mean net
utility; regret relative to realized hindsight, registration rate and
loss are secondary. The episode-bootstrap intervals are descriptive;
use independent sealed roots and clustered analysis for confirmation.

## Research work and activation handoff

Train-only labels contain a public snapshot and distinct postfork work:
common query results, both final forecasts, both Brier scores, registered
theory's prospective support, description length, experimental spend and
utility accounting. A downstream learner must separate snapshot/feature
inputs from outcome-derived labels. Do not concatenate postfork work into
a predecision prompt or claim that hindsight utility was forecast.
Private heldout labels are never exported directly. Bench writes aggregate
results and fitted parameters, no per-example test labels.

For an actual BPD feature trial, export checkpoints first and run a frozen
model/probe on the public snapshots only. Supply one JSONL record per
checkpoint: id, snapshot_sha256, capture_phase="predecision", producer_sha
and vector (1–256 finite numeric values). The join checks IDs, snapshot
hashes, declared phase, width and producer consistency, not physical
custody. The benchmark fits the same ridge procedure to public features
plus activation vectors, and to a control with only activation rows
shuffled independently within each split. The original public-feature
gate remains an explicit baseline. Use frozen checkpoint/tokenizer/hook,
record actual inference cost and token budget, and preserve train/dev/test
separation. This feature adapter does not run a model or enforce matched
neural compute. Activation collection and BPD training remain external.

## Run

Set three distinct private environment roots:
DG_TASTE09_TRAIN_ROOT, DG_TASTE09_DEV_ROOT, DG_TASTE09_TEST_ROOT.
From an editable installation:

    python -m pytest tests/unit/test_taste_gate.py
    python -m datagoblin.training_gym.taste_gate_cli bench --levels 16 17 --count 2 --workers 2 --output runs/taste09-bench.json
    python -m datagoblin.training_gym.taste_gate_cli labels --split train --levels 16 17 18 --count 32 --output runs/taste09-labels.jsonl
    python -m datagoblin.training_gym.taste_gate_cli checkpoints --split train --levels 16 17 --count 2 --output runs/taste09-checkpoints.jsonl
    python -m datagoblin.training_gym.taste_gate_cli bench --levels 16 17 --count 2 --activation-files train.jsonl dev.jsonl test.jsonl --output runs/taste09-bpd.json

Use matching roots, levels and counts for activation capture and bench.
Keep test checkpoint custody with the evaluator, do not use it for
training or probe tuning. The public CI workflow uses known fixture
roots for a 24/24/24 diagnostic, not independent confirmation.

## Local qualification boundary

The ridge fit and controls were executed in a separate container using
an explicit synthetic linear utility fixture: 200 train, 100 dev, 200
test. Learned net gain .045209, fixed heuristic .036005, always -.013318,
shuffled-label fit -.000195, shuffled features -.009123, rate-matched
random -.006490, hindsight .046139. Invalid split, duplicates and
nonfinite features were rejected. This checks the learner mechanics,
not performance on actual DG-TASTE-08 worlds.

The repository simulator was unavailable to the local container (GitHub
DNS blocked). Integration tests and the actual paired-world fit are
submitted to GitHub Actions; no paired-world improvement is claimed
until a run is retrieved. The twelve contexts still share a Boolean
simulator. No neural activations or training corpus are committed.
