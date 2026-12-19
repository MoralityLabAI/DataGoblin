# DG-TASTE-03: adaptive research policies

Adds levels 7–9 to all twelve families (108 task/difficulty cells across the
three versions). The task-specific objectives of DG-TASTE-02 become competing
public research regimes with consistent entity IDs. A private regime and a
diagnostic outcome vector are sampled by the evaluator. The policy chooses a
budget-constrained contingent experiment tree. A terminal decision is an index
into a declared shortlist (each regime's optimum plus a feasible alternative).
This is a finite POMDP proxy, not an open-ended scientist.

| Level | Regimes | Available diagnostics | Maximum depth | Diagnostic budget |
|---|---:|---:|---:|---:|
| 7 | 3 | 4 | 1 | 2 |
| 8 | 4 | 5 | 2 | 4 |
| 9 | 5 | 6 | 3 | 6 |

## Rollout receipt

Return a JSON object with raw_matrix, utility_matrix, policy, certificate,
stress_policy, stress_certificate, and notes. Matrix rows are regimes;
columns are terminal action IDs. Raw entries are decimal strings or null.
Feasible scores are rescaled per regime and menu to [10,100] (all ties to
100); infeasible actions get 0. This relative utility scale is synthetic.

A policy is either {"stop": action_id} or
{"test": diagnostic_id, "negative": policy, "positive": policy}.
Repetition, overspending, and exceeding depth are invalid.

At every visited node certify unnormalized posterior mass, normalizer,
remaining budget, depth, available diagnostics, stop and diagnostic frontier
values, selected branch or terminal action, probability of a positive
diagnostic where applicable, cost, exact net policy value and regret.
The diagnostic frontier uses optimal continuations. At the root supply
conditional policy values in every regime, worst-regime expected utility,
the best no-test utility and the difference (net value of information).

All fractions are reduced strings such as "88/1"; mass entries are decimal
strings. A diagnostic costs two utility points per budget unit. Under stress,
double the first prior weight and reduce the budget by one, then solve again.
The checker recalculates the submitted policy's value both by posterior
recursion and by conditional regime evaluation. Oracle DP calculates regret.
A one-diagnostic independent hand calculation provides a regression test.
The notes field is checked structurally, not judged as scientific prose.

The simulator also records the realized terminal reward minus costs under its
private outcome vector. This is distinct from expected utility. Training label
exports exclude private realized outcomes and grades.

## Run

From the repo root, after editable install, provide a fresh evaluator-only
DG_TASTE_ROOT. Keep generated files and held-out seeds out of model inputs.

    python -m pytest tests/unit/test_taste_adaptive.py
    python -m datagoblin.training_gym.taste_adaptive_cli diagnostic --count 4 --output runs/taste03-diagnostic.jsonl
    python -m datagoblin.training_gym.taste_adaptive_cli labels --split train --count 256 --output runs/taste03-train.jsonl
    python -m datagoblin.training_gym.taste_adaptive_cli export --split dev --count 32 --output runs/taste03-dev.jsonl
    python -m datagoblin.training_gym.taste_adaptive_cli score --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste03-score.jsonl

Predictions are JSONL with public id and response fields at top level.
The train example contains observation and response. The policy process
receives the observation only; do not expose private scoring output, seed,
or simulator state. Train-only label exports and no test diagnostic mode.
Count 256 yields 9,216 extended labels.

## Local diagnostic

On 144 public diagnostic episodes (4 per task and level), the exact
reference solver passed every joint certificate, including stress. Selected
tree depths: 65 at zero, 43 at one, 23 at two, 13 at three. Mean net VOI
4.608608 normalized utility points. Mean realized utility 88.201389.
All menus had at least two actions in this sample. 38 local stage-three
tests passed, including export and scoring round trip. Previous full CI
reported 816 passed, 14 skipped, with Ruff failure (one taste issue fixed
in this change; five unrelated existing research/agent_authority lint errors).

These are public procedural diagnostics, not neural-model trials. The
reference and verifier share the payoff construction code. The conditional
evaluation checks policy value independently of Bayesian DP, but further
independent family-level utility and optimum checks are needed. Candidate
menus and conditional independence simplify the problem. Future work:
open action construction, unknown likelihoods, misspecified regime sets,
independent calibration and multi-round interactive policy submission.
