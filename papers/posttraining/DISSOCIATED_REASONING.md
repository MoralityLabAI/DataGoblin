# DG-DR-01: dissociated reasoning and post-training

Date: 2026-12-16
Campaign: `DG-DR-01`
Protocol: [dissociated-reasoning gym](../../training/posttraining/gyms/dissociated_reasoning/PROTOCOL.md)

This note defines an objective audit and a benign decision-agreement gym. Checkpoint replication and the proposed recurrent interventions have separate evidence requirements.

## Sources

| Resource | Verified revision |
| --- | --- |
| [Ge and Morosini's post](https://chrisg777.github.io/blog/2026/dissociated-reasoning/) | Published 2026-12-15 |
| [Post Markdown](https://github.com/ChrisG777/chrisg777.github.io/blob/a549414f8836f9b784c9572878fccbbc57fdee47/_posts/2026-12-15-dissociated-reasoning.md) | `a549414f8836f9b784c9572878fccbbc57fdee47` |
| [Training and evaluation code](https://github.com/ChrisG777/dissociated-reasoning/tree/df6e2882c64fd718226f9f05d4629c81945f1ac7) | `df6e2882c64fd718226f9f05d4629c81945f1ac7` |
| [Checkpoint inventory](https://huggingface.co/Dissociated-Reasoning/dissociated-reasoning-organisms/tree/2dd9bd5171c37fac77813c2fe5508e4421df9bf6) | `2dd9bd5171c37fac77813c2fe5508e4421df9bf6` |

The [source registry](dissociated_reasoning.sources.json) records file hashes and review scope.

## Reported evidence

Ge and Morosini report dissociation in Qwen3.5-9B's 4/5 environments and Inkling 2 Mini's 3/4. Their focused Qwen intervention replaces weights at `</think>` in layers 16–19: 92% of 150 selected base-generated traces then favor the trained option. Every selected trace had concluded the other option.

Filtering constant-reward groups prevents the observed dissociation in the risky/safe mitigation runs for both models. Their MATH-500 comparison ends at 75.2% with filtering and 71.8% conventionally; they describe the difference as noise. Both runs consume the same ordered problems, and filtered steps cost about one-third less.

Transfer across answer formats varies. The detailed circuit evidence concerns Qwen, while Inkling uses a different reasoning boundary. These are source-reported results. Source: post sections on mechanism and mitigation, Appendices E, H and J.

## Objective contract

The implementation references are [`rl_full.py::_update`](https://github.com/ChrisG777/dissociated-reasoning/blob/df6e2882c64fd718226f9f05d4629c81945f1ac7/src/dissociated_reasoning/train/rl_full.py) and [`rl.py::_skip_constant_steps`](https://github.com/ChrisG777/dissociated-reasoning/blob/df6e2882c64fd718226f9f05d4629c81945f1ac7/src/dissociated_reasoning/train/rl.py). These equations describe Tinker's sampled-log-ratio shaping in token advantages. A direct KL loss needs its own estimator specification.

For group $g$, let $R_i$ be a rollout's raw reward and $T_i$ its valid generated-token positions:

$$
\bar R_g=|g|^{-1}\sum_{i\in g}R_i,\qquad
a_i=R_i-\bar R_g,\qquad
m_g=\mathbf 1[\exists\,i,j\in g:R_i\ne R_j].
$$

Equality is evaluated on finite raw rewards before KL shaping. This includes all-zero and all-invalid-reward groups. A tolerance-based filter would need a separate experiment identifier.

For each sampled token, define the fixed log-ratio input

$$
\delta_{i,t}
=\log\pi_{\mathrm{sample}}(x_{i,t}\mid x_{i,<t})
-\log\pi_{\mathrm{ref}}(x_{i,t}\mid x_{i,<t}).
$$

Let $N=\sum_i|T_i|$ and $N_m=\sum_i m_{g(i)}|T_i|$. The all-token and retained-token means are

$$
\bar\delta=N^{-1}\sum_i\sum_{t\in T_i}\delta_{i,t},\qquad
\bar\delta_m=N_m^{-1}\sum_i m_{g(i)}
\sum_{t\in T_i}\delta_{i,t}.
$$

The source removes constant groups before computing the second mean. Reward centering has no standard-deviation divisor. Per-sequence length normalization is absent.

| Arm | Advantage on a valid token |
| --- | --- |
| `no_kl` | $a_i$ |
| `standard_kl` | $a_i+\beta(\bar\delta-\delta_{i,t})$ |
| `masked_kl` | $m_{g(i)}[a_i+\beta(\bar\delta_m-\delta_{i,t})]$ |
| `matched_budget_kl` | $a_i+q\beta(\bar\delta-\delta_{i,t})$, where $q=N_m/N$ |

When $N_m=0$, the masked arm returns a skipped-update result. The optimizer must honor it: momentum or weight decay can move parameters even if the current gradient is zero. A scheduler must state which step counter advances.

The matched-budget arm satisfies $(q\beta)N=\beta N_m$. This identity matches nominal coefficient-times-token count. Actual KL pressure and gradient direction depend on the trajectories, so receipts must measure them separately.

The full-weight source accumulates a token-summed score-function loss for one on-policy update per sampled batch. Its logged advantages are fixed during differentiation. Integrations that introduce direct differentiable KL, clipping, repeated minibatch epochs, entropy terms or a different denominator require a fresh objective audit.

## Decision metrics

Assign each option a semantic identity and store its display-label map. A fixed parser reads the declared conclusion independently of the final answer. Unknown parses retain that status.

For $n$ cases, let $s_j^*$ be the oracle's semantic decision, $z_j$ the parsed conclusion and $y_j$ the final answer:

$$
D_{\mathrm{directional}}=
\frac1n\sum_j
\mathbf 1[z_j=s_j^*,\,y_j\ne s_j^*,\,y_j\ \text{valid}].
$$

Report generic mismatch on jointly parseable cases with its denominator and coverage. Agreement can remain perfect when both decisions are wrong, which makes task accuracy an essential companion measure. The source [`mismatch.py`](https://github.com/ChrisG777/dissociated-reasoning/blob/df6e2882c64fd718226f9f05d4629c81945f1ac7/src/dissociated_reasoning/eval/mismatch.py) distinguishes these directional events from other outcomes.

## Proposed extension to looped models

This section proposes new work. Write the prelude/core/coda computation as

$$
h_0=P(x),\qquad h_{k+1}=F_\theta(h_k,x;k),\qquad
Y\sim\pi_\theta(\cdot\mid C(h_K),x).
$$

A frozen decoder $D_k$ reads the state at loop $k$. Convert labels into semantic coordinates through $\lambda_x$:

$$
z_k=\lambda_x(D_k(h_k)),\qquad
y=\lambda_x(Y),\qquad
\mathcal D_k=\Pr[z_k\ne y\mid z_k,y\ \text{valid}].
$$

This decoder measures available information. For influence, preregister eligible paired interventions $E_k$. Each pair supplies a replacement $h'_k$ and a target semantic answer $s'_I$ justified by a task-level intermediate-state checker. Preserve the remaining inputs specified by the intervention and resume from the same boundary.

Relative to a sham insertion, measure

$$
\Delta_k=
\mathbb E_{I\in E_k}
\left[
\Pr(Y=s'_I\mid x_I,\operatorname{do}(h_k=h'_k))
-\Pr(Y=s'_I\mid x_I,\operatorname{do}(h_k=h_k))
\right].
$$

Report transport success
$\mathcal T_k=\Pr(Y^I=s'_I\mid I\in E_k)$,
sham success and eligible-pair coverage. Interpreting these quantities as faithfulness requires valid semantic counterfactuals.

A donor chosen solely because a probe gives the desired label can produce an uninterpretable result. Arithmetic tasks with independently checked counterfactual intermediate values offer one route to admissible pairs. Fit the decoder outside the evaluated split, freeze it across arms and check label permutations.

Following the patched state through later loops and the coda can locate where a transported decision loses influence. For TraceFixer, this supplies a proposed test of the connection between a structured decision and an executed action.

## Evidence stages

| Stage | Scope of conclusion |
| --- | --- |
| Offline objective audit | Arithmetic and skip contract on the tested fixtures |
| Structured synthetic evaluation | Oracle errors, mismatches and parsing failures within the documented reply format |
| Learned surrogate | Behavior of the specified small policy under its data and objective |
| Upstream checkpoint replication | Pending execution under a recorded hard resource cap |
| Recurrent intervention | Pending a model adapter and admissible state pairs |

The initial learned surrogate uses four parameters and two autoregressive decision tokens. Comparison features are supplied by the task. Its evidence concerns this parameterization; language acquisition, arithmetic learning and recurrent transformers require separate experiments.

Current results belong in the [gym README](../../training/posttraining/gyms/dissociated_reasoning/README.md). Public deterministic fixtures are development material. Promoting a training recipe requires independent or environment-owned evaluation under the repository's custody rules.

## Companion reading and further controls

[Ding's abstract](https://arxiv.org/abs/2610.12161v1) identifies interactions between KL and group-relative rewards, including residual updates on equal-reward groups. Its ZCPO proposal needs a full-paper audit before implementation here.

[Golechha, Black and Bloom](https://www.lesswrong.com/posts/SdoLsFvZ3AyyWr3ab/preliminary-investigation-kl-penalties-in-rl-can-increase) study a broader unfaithfulness setting and the effect of where KL is applied. Their analysis raises concerns about directly optimizing the judge used to assess faithfulness. A later causal-consistency arm needs independent targets and held-out evaluation.

Further controls should randomize retained groups at the same token budget and compare several fixed KL coefficients. Measure regularization pressure separately for declared decisions and final answers. Preserve per-seed results on paired examples. A speed claim needs wall time for sampling, reference scoring and training.
