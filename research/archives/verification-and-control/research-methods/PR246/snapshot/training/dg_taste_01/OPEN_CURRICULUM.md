# DG-TASTE-04: open finite actions, uncertain calibration and model criticism

Levels 10–12, twelve task families (144 task/difficulty cells across stages).
No terminal shortlist is provided. Construct an integer-array action in the
underlying DG-TASTE-02 domain. The evaluator enumerates the entire finite
domain and normalizes each regime's feasible raw scores to [10,100]; invalid
actions in that regime receive 0. Identical utility vectors are deduplicated
only for search; all syntactically admissible actions can be submitted.

| Level | Modeled worlds | Diagnostics | Max diagnostic depth | Budget |
|---|---:|---:|---:|---:|
| 10 | 3 | 3 | 2 | 3 |
| 11 | 4 | 3 | 3 | 4 |
| 12 | 5 | 4 | 4 | 5 |

The last listed world is the challenger; the other worlds form the core
model class. Each world supplies independent Beta(1,1) priors updated with
historical success/failure counts for each diagnostic. The audit supplies
one or two new observations per diagnostic. Repeating a test updates both
the world posterior and the rate posterior. The budget is decremented
by each test's cost and each cost unit subtracts one utility point.

The audit likelihood for counts h,m under Beta(a,b) is the beta-binomial
mass C(h+m,h) * (a)_h * (b)_m / (a+b)_(h+m). Core and challenger evidence
average this likelihood within their respective prior classes. The Bayes
factor is challenger evidence divided by core evidence.

A separate evaluator-only regime is drawn with probability 1/5 from a
variant outside the list (distinct public data; its utilities may still
coincide). Its calibration comes from a separate draw. The realized
policy is replayed on pre-sampled diagnostic outcomes from the actual
latent rates. The expected-policy oracle is conditional on the declared
expanded model. Out-of-model realized utility is a separate endpoint;
neither the true world nor its private outcomes may be used in policy
generation or training labels.

## Required research work

Return the public id and these fields:

- policy and stress_policy: contingent trees, with terminal actions directly
  constructed as {"stop": [integer,...]} and tests represented by
  {"test": id, "negative": policy, "positive": policy}.
- certificate and stress_certificate: exact audit likelihoods by world,
  core and challenger marginal evidence, Bayes factor, challenger posterior,
  and overall marginal audit likelihood.
- At every visited node: updated counts, reduced integer posterior masses
  and normalizer, remaining budget and depth, best immediate action,
  diagnostic frontier (per-world and marginal positive predictive rates,
  optimal-continuation value), selected terminal task-specific evidence or
  child receipts, exact value and regret.
- At the root: conditional value in each world, worst-world value, net value
  of information, domain size, distinct utility vectors, core-only and
  expanded-model best immediate actions and both actions' utilities under
  the expanded posterior. Expansion gain is their difference under that
  posterior; it is not empirical evidence that adding a model improves
  actual outcomes.
- Stress: triple the challenger prior weight, halve historical counts
  (floor; Beta(1,1) prior remains), reduce diagnostic budget by one.
- notes.assumption, notes.limitation, notes.next_test: short research-facing
  statements. The verifier checks shape/length only; reference notes are
  templates, not evaluated research prose.

Use reduced rational strings n/d and decimal strings for raw scores and
posterior masses. Nested task evidence contains exact integers, possibly
larger than JavaScript's safe-integer range. Preserve them losslessly.
Conditional policy valuation is performed separately from the posterior DP;
the two must agree. Certificate fields are checked against the submitted
policy and the expected-model optimum. Ties are legal for policy choices;
the canonical best-stop and frontier evidence follows the deterministic
enumeration/tie rule.

## Running

From repository root with an editable install, set a fresh evaluator-only
DG_TASTE_ROOT. Do not expose it, evaluator state or test outputs to the
policy. Exclude dev/test data from pretraining.

    python -m pytest tests/unit/test_taste_open.py
    python -m datagoblin.training_gym.taste_open_cli diagnostic --count 2 --output runs/taste04-diagnostic.jsonl
    python -m datagoblin.training_gym.taste_open_cli labels --split train --count 256 --output runs/taste04-train.jsonl
    python -m datagoblin.training_gym.taste_open_cli export --split dev --count 32 --output runs/taste04-dev.jsonl
    python -m datagoblin.training_gym.taste_open_cli score --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste04-score.jsonl

Training labels contain only public observation and response; diagnostic
and score receipts containing realized outcomes stay private. Count 256
produces 9,216 labels. No generated data or held-out roots are committed.

## Measured local public-root diagnostic

Reference search: 72/72 joint passes, two episodes per task and level,
public diagnostic root, 6.41 seconds for generation/solve/grade on the
local execution container. 39 tests passed (8.15 s), including exact
hand-checks of beta likelihood and repeated-test valuation, corruption
rejection, and train-export round trip. No neural-model trials.

- Positive net value of information: 21/72, mean 1.428118 normalized points.
- Realized test counts: 51 zero, 11 one, 8 two, 2 three.
- Positive expected expansion gain: 13/72, mean 2.465957 normalized points.
- Bayes factor greater than one: 31/72.
- Realized utility: 96.728814 in 59 in-model episodes, 86.076923 in 13
  outside-model episodes. Small exploratory samples, not causal estimates.
- Domain size 32–5040; mean serialized response 10,736 bytes, max 55,228
  bytes (JSON with default spaces; not a token count).

The solver uses the same family-level payoff code as the evaluator. The
conditional valuation and small exact hand fixtures check the Bayesian
planning algebra, but broader independent objective checks remain open.
The full action domain is finite and the challenger is supplied, rather than
invented by the policy. OOD variants share the underlying procedural grammar.
This stage measures structured research decisions, not real scientific
discovery. Next: agent-proposed challenger construction with prospective
prediction checks, sequential submissions, uncertainty-sensitive
abstention, and independent native-world transfer.
