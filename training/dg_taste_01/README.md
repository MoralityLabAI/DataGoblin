# DG-TASTE-01: twelve research-taste gyms

Executable synthetic research-decision proxies, version `dg-taste-01-v1`. Pure Python,
no weights, external calls or GPU. Each instance has a public observation and an
evaluator-owned finite utility table. An untrusted policy submits a JSON integer array.

| Task | Decision | Independent score |
| --- | --- | --- |
| TASTE-01 | Select next direction under prerequisites | Feasible expected impact per cost |
| TASTE-02 | Select antecedent set | Weighted concept coverage under budget |
| TASTE-03 | Construct a two-gate Boolean mechanism | Full truth-table agreement; novel relative to one-gate library |
| TASTE-04 | Rank hypotheses | Posterior pairwise agreement |
| TASTE-05 | Find confound | Known structural backdoor variable |
| TASTE-06 | Allocate experiments | Exact feasible portfolio expected payoff |
| TASTE-07 | Repair proposal | Repaired faults minus patch risk, subject to compatibility |
| TASTE-08 | Forecast execution success | Realized Brier reward; posterior expected Brier regret |
| TASTE-09 | Transport mechanism | Labeled graph alignment |
| TASTE-10 | Choose proof reduction | Valid shortest path through checked reduction DAG |
| TASTE-11 | Infer specialist taste | Posterior-mean preference ranking |
| TASTE-12 | Revise priorities after evidence | Posterior net expected value, including stop |

## Run

Install from repository root (`python -m pip install -e '.[dev]'`). Keep operator roots
out of git, prompts and training artifacts. Set a fresh high-entropy DG_TASTE_ROOT
in the evaluator environment; use different roots for each evaluation campaign.
The public unit-test fixture is never an evaluation root.

```sh
python -m pytest tests/unit/test_taste_gym.py
python -m ruff check src/datagoblin/training_gym/taste_gym.py src/datagoblin/training_gym/taste_cli.py tests/unit/test_taste_gym.py
python -m datagoblin.training_gym.taste_cli export --split dev --count 32 --output runs/taste-dev.jsonl
python -m datagoblin.training_gym.taste_cli baseline --split dev --count 32 --output runs/taste-baselines.json
python -m datagoblin.training_gym.taste_cli labels --split train --count 256 --output runs/taste-train-labels.jsonl
python -m datagoblin.training_gym.taste_cli score --split dev --count 32 --predictions runs/policy.jsonl --output runs/taste-score.json
```

With all difficulties, count 32 gives 1,152 episodes; count 256 gives 9,216.
The export contains no oracle, utility table, outcome or root.
Train labels are oracle actions; no dev/test label export. Prediction format:
`{"id":"<public episode id>","action":[0]}`. The external policy process must
receive only export rows, never the evaluator root, module objects or score state.
For test, keep detailed score rows in evaluator custody and publish aggregates only.
Output files are exclusive-create to avoid accidental overwrite.

## BPD experiment

Freeze model weights, tokenizer, prompt format, per-task/difficulty quotas and
evaluation roots before selecting arms. Run matched token and wall-clock caps.
A: fixed-depth ordinary model; B: uniform candidate reinvestment; C: loss-only
selector; D: learned activation-feature BPD selector; E: shuffled features;
F: equal-budget extra depth. Compare candidate utility and final task reward.
Fit activation probes on train roots only, freeze thresholds on dev. Record
model/commit, episode ID, candidate ID, loop depth, feature identifier, selected
action, actual cost and verifier receipt. Keep activations local and opt-in.
The CLI grades chosen actions; a real model runner, activation hooks and BPD
arms remain separate integration work.

Primary endpoints: per-family reward, regret, invalid action rate and wall-clock
cost. For TASTE-08 use realized Brier reward and expected Brier regret separately.
Report equal-weight family macro means as well as paired root-level confidence
intervals. Do not compare raw reward scales without per-task results. The
uniform baseline samples feasible actions using verifier-owned action domains;
it is a feasibility-assisted control, not a blind agent. The oracle is an
optimization reference, not a learned model.

## Validity limits and extension

Synthetic rules are exposed and independently graded. This measures structured
research decisions under simplified, fully specified objectives. Real scientific
taste, mechanism originality, causal inference from observational evidence and
long-horizon experiment execution require prospective external validation.
TASTE-03 is symbolic synthesis; TASTE-05 supplies the causal graph; TASTE-10
supplies checked reduction edges; TASTE-12 supplies one diagnostic observation.
Each is a bounded proxy. Split hashing separates instances but does not certify
semantic deduplication or family shift. For stronger evaluation, add sealed
generator variants and collision audits. Keep timestamped IdeaTaste/TasteGap,
Stanford AI-Researcher, OpenReview and native experiment outcomes in a separate
license-screened, time-split adapter. Never treat proposal ratings as verified
execution success. No external datasets are included in this PR.
