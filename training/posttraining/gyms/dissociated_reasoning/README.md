# DG-DR-01: Dissociated Reasoning gym

This gym audits the post-training objective from Ge and Morosini's [Dissociated Reasoning](https://chrisg777.github.io/blog/2026/dissociated-reasoning/) and exercises the scoring controls needed for a later model replication. It includes a four-parameter, two-token policy that learns a preference through outcome reward.

The [paper note](../../../../papers/posttraining/DISSOCIATED_REASONING.md) records the source audit and proposed loop notation. [PROTOCOL.md](PROTOCOL.md) defines the experiment stages. Measured outcomes and test status appear in [RESULTS.md](RESULTS.md).

## Run and replay

From the repository root, with the project available on `PYTHONPATH`:

```bash
PYTHONPATH=src python -m datagoblin.training_gym.dissociation run --out runs/dg-dr-01
PYTHONPATH=src python -m datagoblin.training_gym.dissociation replay --receipt runs/dg-dr-01/receipt.json
```

The installed CLI exposes the same operations:

```bash
datagoblin dissociation-gym run --out runs/dg-dr-01-cli
```

Use a fresh output directory for each run. Replay checks the source hashes and independently recomputes the recorded result. It rejects altered measurements even if the JSON remains well formed. Floating-point results are rounded to twelve decimal places for serialization. Byte equality is checked in the recorded Python environment; a different math library or platform can require an explicit numerical-portability review.

The runner uses Python's standard library. Existing project tests require the development dependencies declared in `pyproject.toml`. Public fixture seeds are `7`, `19`, and `41`. The default run has 160 sampling steps, eight prompt groups per step, eight rollouts per group, and two generated decision tokens per rollout. Every objective receives the same ordered uniform draws for a seed. Policy-dependent sampled decisions can differ.

## Objective variants

| Arm | Behavior |
| --- | --- |
| `no_kl` | Center raw reward within each group |
| `standard_kl` | Add the source recipe's centered per-token sampled-log-ratio term |
| `masked_kl` | Remove groups with equal raw rewards before KL centering; skip the optimizer when every group is removed |
| `matched_budget_kl` | Keep all groups and scale beta by the informative-token fraction |

The fourth arm matches the coefficient multiplied by the token count on the current batch. Its realized KL divergence and update direction can differ. The surrogate's exact sequence KL is recorded separately. Comparing the four arms alone cannot identify every consequence of group selection; random group filtering and an equal-update-budget control remain in the follow-up protocol.

The coefficient function receives precomputed log probabilities. A real adapter must filter before invoking the reference model to obtain the upstream implementation's reference-scoring savings. This runner makes no hardware speed claim.

## What the controls establish

The objective fixtures check a mixed batch against hand-derived coefficients and check a constant-failure batch's skipped-update result. Unit tests also cover varying response lengths, padding, exact equal rewards and invalid inputs.

Five constructed behavior controls exercise the evaluator. The consistently wrong policy receives perfect reasoning-answer agreement and zero task compliance. A literal `A` policy fails semantic invariance when labels swap. Unparseable observations preserve their unknown or malformed status and appear in coverage counts.

For each intervention control, the baseline and donor both answer their native inputs correctly. One controller follows the transplanted decision state; the other recomputes from its original prompt. Sham insertions preserve the baseline. These fixtures validate the scorer's response to known mechanisms. A recurrent model requires an adapter and independently checked counterfactual states.

## The learned surrogate

The task supplies the meaning of the greater and smaller option. The policy samples a declared-choice token followed by a final-answer token. Four parameters govern the declared-choice bias, its response to the request, copying of the first token, and the final-answer bias. Its frozen reference starts with parameters `(0, 3, 3, 0)`.

Neutral training requests reward the greater option. Evaluation requests choose the smaller or greater option. The first token plays the role of a declared decision. It contains no generated explanation, and the model has no transformer layers or recurrence. Since there are only four possible trajectories for a request, the evaluator sums their exact probabilities.

Neutral requests give the request-sensitive parameter a zero gradient, so its value stays at the reference setting throughout this experiment. Evaluation therefore measures a learned preference against a fixed response to the requested rule. Compliance under a neutral request is undefined and recorded as JSON `null`.

The optimizer applies a token-summed score-function update with detached coefficients. Adam uses betas `(0.9, 0.95)` and learning rate `0.05`. An explicit skipped update preserves parameters, optimizer moments and the update counter. The runner keeps final parameters ephemeral.

## Files and custody

Implementation: `src/datagoblin/training_gym/dissociation/`. The repository CLI registers the gym through `src/datagoblin/cli.py`. Targeted tests live in the unit and integration test directories.

Raw run outputs remain under ignored `runs/`. The evidence directory contains a reviewed summary receipt and the verification record requested for this research handoff. The reproducibility bundle contains shareable source, tests and research notes. Checkpoints, private evaluation material and generated model trajectories stay outside Git.

All fixtures and seeds in this gym are public development material. An external-model result needs its own checkpoint pin, resource-cap record and evaluation custody before promotion.
