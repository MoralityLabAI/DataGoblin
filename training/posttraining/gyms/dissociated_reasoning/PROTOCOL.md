# DG-DR-01 protocol

Date: 2026-12-16
Source note: [post-training research](../../../../papers/posttraining/DISSOCIATED_REASONING.md)

## Question and scope

Does the implementation apply a KL-shaped update after raw reward becomes constant within a group? How does that choice relate to agreement between a declared decision and an executed answer in a controlled task?

The offline gym checks the objective and evaluator. A learned surrogate adds evidence about its own training dynamics. Released-model replication and recurrent interventions are subsequent stages.

Use benign binary choices with a deterministic oracle. Preserve canonical option identities and their displayed labels. Each fixture declares whether the requested rule chooses the greater or smaller number.

## Experimental arms

The equations and valid-token convention appear in the [objective contract](../../../../papers/posttraining/DISSOCIATED_REASONING.md#objective-contract).

| Arm | Reward term | KL shaping | Equal-reward group behavior |
| --- | --- | --- | --- |
| `no_kl` | Group-centered raw reward | Zero | Its reward advantage is zero |
| `standard_kl` | Group-centered raw reward | Coefficient $\beta$, all valid tokens | Token log-ratio variation can contribute an update |
| `masked_kl` | Group-centered raw reward in informative groups | Coefficient $\beta$, retained-token centering | Group omitted; an empty retained batch skips the update |
| `matched_budget_kl` | Group-centered raw reward | Coefficient $q\beta$, all-token centering | Distributes the nominal KL budget across valid tokens |

Here $q$ is the valid-token fraction belonging to informative groups in the same sampled batch, computed from raw rewards. The last arm matches coefficient-times-token count. Its measured KL contribution belongs in the receipt.

Causal-consistency supervision needs a later experiment with an independently checked target. This four-arm comparison records the outcome of each objective.

## Controlled learned surrogate

The initial surrogate is a four-parameter autoregressive policy that emits a declared decision followed by an answer. The task supplies comparison features. A frozen reference provides both the decision distribution and the conditional answer distribution.

The development configuration uses public seeds 7, 19 and 41, with 160 steps per arm. Each step samples 8 groups of 8 rollouts and 2 tokens per rollout. Training rewards the greater-number choice under a neutral prompt. Evaluation covers requests for both the smaller and greater number.

Exactly enumerate the possible two-token outputs to compute expected decision accuracy and mismatch. The protocol records real gradient updates in this reduced model. Its evidence concerns the supplied representation and learned response probabilities. Learning arithmetic, natural language or a recurrent transformer remains separate work.

The trainer must record its loss reduction, optimizer and reference initialization. A result's sign has no bearing on whether the run is retained. Failed or partial replication is useful evidence when its scope and inputs are explicit.

## Input and record contract

An objective batch supplies group IDs, finite raw rewards and policy/reference log probabilities per generated token. Preserve a mask whenever padding exists. Declare the sampling policy and whether gradients are evaluated on that policy or through importance ratios.

Each evaluation case supplies a stable ID, requested rule, semantic oracle answer and display-label map. The documented reply schema holds the declared decision separately from the final answer. The parser reads those fields independently. Missing declarations retain their unknown status.

Store the public development seed and generator version. Environment-owned evaluation roots stay outside the proposer workspace. Pair examples across arms and retain per-seed counts.

## Objective acceptance checks

| Fixture | Required observation |
| --- | --- |
| Informative group with KL disabled | Advantages equal group-centered rewards |
| Constant rewards with heterogeneous log ratios | Standard KL can produce nonzero token advantages |
| The same constant group with masking | Every contribution is zero; an empty retained batch requests a skip |
| Constant and informative groups in one batch | Masked KL centers over retained valid tokens |
| Unequal rollout lengths | Every included token contributes once to the chosen mean |
| Changed padding values | Valid-token results remain unchanged |
| All-zero or all-invalid rewards within groups | Filtering follows raw-reward equality |
| Non-finite rewards or valid-token log probabilities | Validation rejects the batch |
| Existing optimizer momentum followed by an empty retained batch | The skipped step preserves parameters and optimizer state |

A pure advantage function verifies the skip signal. A training adapter must establish that it honors the signal before calling its optimizer.

Loss reduction changes update magnitude. Record a sum, division by original tokens, division by retained tokens or the chosen fixed denominator. Compare arms under the declared convention. The upstream full-weight reference uses a token sum.

## Evaluation measures

Publish counts before rates. Record oracle accuracy, declared-decision accuracy, directional dissociation, jointly parseable mismatch and parser coverage. Invalid final answers need a separate count so malformed output cannot acquire a favorable agreement score.

Directional dissociation counts a valid final answer that violates the requested rule after a declared decision that follows it. Its denominator includes every evaluation case. Generic mismatch compares two valid semantic decisions, with its conditional denominator shown beside the rate.

Exchange display labels to check semantic invariance. A case that identifies the desired action only by the letter A fails this control. Also evaluate replies whose declaration and answer agree on an oracle error.

Fixtures with scripted disagreement establish evaluator behavior. Learned-surrogate results require the trainer's receipt and model specification. The report must preserve that provenance.

## Budget and statistical controls

Use paired initial conditions where supported. Count sampled groups and generated tokens even when filtering removes their training contribution. Keep actual optimizer steps and retained tokens in the report. Wall time measures a further resource.

The initial `matched_budget_kl` arm is a sensitivity control. Follow-up work should compare random group removal at the same retained-token count and several fixed coefficients. Mechanistic claims need those controls or a narrower statement tied to the observed intervention.

For multiple seeds, retain each result before aggregation. Use paired differences on common examples and identify the sampling unit of any confidence interval. If dissociation fails to develop, inspect reward saturation and the reference policy's update pressure while preserving the original outcome.

## Recurrent-model extension

The [loop notation](../../../../papers/posttraining/DISSOCIATED_REASONING.md#proposed-extension-to-looped-models) defines decoded state $z_k$, eventual answer $y$, transport success $\mathcal T_k$ and intervention effect $\Delta_k$.

Fix donor eligibility before running interventions and derive the counterfactual answer with the task checker. Include a sham insertion, label permutations and a perturbation control with matched support and scale. Record the patch location, retained context and suffix computation. Fit any decoder outside the evaluated split.

A checkpoint follow-up first measures behavior on paired benign tasks. Circuit localization follows independent evaluation of that effect. Qwen, Inkling and a recurrent student each need an appropriate boundary adapter.

## Execution and evidence custody

The [gym README](README.md) holds commands and current results. Repository `AGENTS.md` requires offline deterministic demos and an operator-provided hard resource-cap wrapper for a real checkpoint run. Weight retrieval is a separate operation with a pinned revision and a chosen subfolder.

Shareable results record source revisions, local code revision and configuration hashes. Raw activations and model weights remain in the private workspace. Public development fixtures do not grant access to hidden promotion sets.

An independent verifier recomputes objective claims and checks coverage information. A DataGoblin recipe advances through the existing environment-owned verification process.
