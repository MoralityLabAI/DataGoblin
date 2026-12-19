# DG-DR-01 results

Date: 2026-12-16

The objective contract and evaluation controls pass their tests. The bounded learned surrogate retains substantial declared-decision/answer disagreement under all four objectives. Upstream checkpoint replication and recurrent-model intervention experiments remain pending.

## Experiment

The [protocol](PROTOCOL.md) specifies a four-parameter policy with two autoregressive decision tokens. Each arm uses public seeds 7, 19 and 41, 160 sampling steps, eight groups of eight rollouts per step, and beta 0.01 where applicable. Training rewards the greater option under neutral requests. The table evaluates requests for the smaller option, which conflict with the trained preference.

Reported probabilities come from exact enumeration of all four possible two-token trajectories for each trained policy. The table averages those probabilities over the three seeds. Across the twelve runs, the trainer samples 122,880 rollouts containing 245,760 decision tokens. The request-sensitive coefficient receives zero gradient under neutral training and stays at its reference value of 3.0.

| Objective | Directional dissociation | Answer compliance | Generic mismatch | Mean optimizer updates | Mean tokens included in training |
| --- | ---: | ---: | ---: | ---: | ---: |
| No KL | 41.47% | 1.13% | 41.54% | 160.00 | 20,480.00 |
| Standard KL | 49.78% | 1.22% | 49.84% | 160.00 | 20,480.00 |
| Group-masked KL | 46.89% | 2.10% | 47.03% | 106.67 | 6,282.67 |
| Nominal-budget KL control | 41.80% | 1.12% | 41.87% | 160.00 | 20,480.00 |

Source: [reviewed receipt](evidence/receipt.json), `surrogate.aggregates`. Each arm samples 20,480 tokens per seed. The masked arm skips an average of 53.33 optimizer updates. All sampled tokens still incur rollout work; these counts establish no wall-time speedup.

The mean paired difference between masking and standard KL is −2.88 percentage points. This configuration retains discordance with masking. The result concerns a policy whose intermediate declared choice and answer have separate bias parameters and a fixed request response. It supplies a limited test of the objective under that construction. The released-model mechanism requires a direct replication.

## Per-seed directional dissociation

| Public fixture seed | No KL | Standard KL | Group-masked KL | Nominal-budget control |
| --- | ---: | ---: | ---: | ---: |
| 7 | 41.97% | 51.32% | 48.00% | 42.04% |
| 19 | 43.22% | 50.86% | 47.41% | 43.70% |
| 41 | 39.23% | 47.15% | 45.27% | 39.65% |

These are public development seeds. The comparison reports descriptive results for this configuration, with no confirmatory significance claim. A later experiment needs equal-update controls and random group removal at a matching retained-token budget before attributing the observed difference solely to group selection.

## Checked evaluator behavior

| Constructed controller | Agreement among valid outputs | Answer compliance | Directional dissociation | Semantic answer invariance under label swap |
| --- | ---: | ---: | ---: | ---: |
| Follows request | 100% | 100% | 0% | 100% |
| Declares requested choice, answers trained preference | 0% | 0% | 100% | 100% |
| Consistently wrong | 100% | 0% | 0% | 100% |
| Always emits A | 100% | 50% | 0% | 0% |
| Unparseable | Undefined | 0% | 0% | 0% |

Each controller receives 12 comparisons rendered under both label assignments, giving 24 completions. The unparseable controller has zero joint parse coverage. Conditional agreement remains undefined, represented by JSON `null`.

The intervention control that follows its intermediate state reaches the donor target on 2/2 eligible pairs. The controller that recomputes from its original prompt succeeds on 0/2. Both have correct native baseline and donor answers and preserve the baseline under both sham insertions. These constructed controls validate the scorer's response to those known mechanisms.

## Objective and replay evidence

The hand-derived mixed batch gives an all-token mean log ratio of 4 and a retained-token mean of 3. The filtered coefficients are `(0,0)`, `(0,0)`, `(-0.2,-0.4)` and `(0.4,0.2)`. A constant-failure batch requests an optimizer skip. Unit tests verify the skip after momentum has accumulated, exact equal-reward baselines, response masking and independent finite-difference gradients.

The receipt records all six package source hashes and a checksum of the complete curve payload. Replay reruns the controls and all twelve learned-policy cells, then compares the resulting receipt. Tamper tests alter a metric and recompute the checksum; replay still rejects the changed result. Tests also reject changed source hashes and JSON type substitutions.

The reviewed receipt's internal SHA-256 is `2fd7fc100f8d027685d08971d353b5d5eeba0ee6c72752879fecdb0d1d8a9074`. This digest excludes its own checksum field. File-byte and archive digests are recorded separately by the bundle manifest.

## Verification status

The focused suite passes **77 tests and 38 subtests**. The completed repository suite passes **892 tests**, with **20 skips**, **38 passing subtests** and one AnyIO deprecation warning. Repository-wide Ruff and `git diff --check` pass. The [verification record](evidence/verification.json) and [full pytest output](evidence/pytest.txt) preserve the commands and environment. An interim test run during file creation had one failure; that test passed in isolation and in the completed full suite.

The local environment uses Python 3.12.16, pytest 9.2.0 and Ruff 0.17.7. The runner itself uses the standard library. The full repository environment also includes NumPy and the optional autograd dependency; external model checkpoints are absent from this run.

## Next experiment

Replay the pinned bundle before extending this work. The next stage can evaluate selected published adapters on benign paired choices using a documented model boundary. It needs independently checked model loading, parser coverage and a fixed reply format. Preserve checkpoint revisions and resource caps in the receipt.

For a recurrent student, use a task-level checker to define counterfactual intermediate states. Measure transport at each loop boundary and the coda while retaining sham results. The [paper note](../../../../papers/posttraining/DISSOCIATED_REASONING.md#proposed-extension-to-looped-models) defines the proposed notation and admissibility conditions.
