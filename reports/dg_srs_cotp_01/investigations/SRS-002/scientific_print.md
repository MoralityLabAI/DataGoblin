# Tied Recurrent Depth Transfer: 10 Shared Blocks x 2 Visits vs Extrapolated Depth

**Investigation ID:** `DG-SRS-COTP-INV-002` | **Root:** `SRS-002` | **Decisions:** `6`
**Actor Provenance:** `offline_gym_interactive_policy_pilot` | **Chronology:** `constructed_control_plus_prospective_100m_probe_plan`
**Investigation SHA-256:** `9db6e8d2e3f8319d453adc0b6d9d8e75910299e2a76131c052e78634b8c61bfe`

## Theoretical Foundations

For a weight-tied core $f_\theta$ applied $K$ times ($h_k = f_\theta(h_{k-1})$), backpropagation accumulates gradients across all visits: $\nabla_\theta \mathcal{L}_K = \sum_{k=1}^K (\partial \mathcal{L}_K / \partial h_K) \left(\prod_{j=k+1}^K J_{f_\theta}(h_{j-1})\right) (\partial f_\theta(h_{k-1}) / \partial \theta)$. If $f_\theta$ learns a contractive shortcut specific to $K=2$ rather than an invariant step operator $M$, then $f_\theta^3$ diverges on depth-OOD ($K=3,4$). Conversely, an invariant operator preserves spectral radius $\rho(J) \approx 1$ across extrapolated visits.

## Architecture Analysis

Bound to frozen `datagoblin.aleph.direct-production-recipe.v1` (`999,352,320` unique parameters: 4 shell/answer blocks FFN `8192`, 10 shared core blocks FFN `8960`, 2 reasoning visits + 1 answer visit = 24 executed blocks, SmolLM2 vocab `49,152`, RoPE base `10000`, explicit BF16 compute + FP32 master weights/moments). Ten physical reasoning blocks are strictly distinct from two visits.

## Mechanistic Hypotheses

Investigated root `SRS-002` across `6` interactive decisions, separating real read-only training telemetry, exact analytical finite oracles, and constructed mechanistic CPU controls.

## Learning Dynamics

Observed trajectory evidence:

- **Step 1** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Aleph executes 10 shared blocks x 2 reasoning visits (24 blocks total). Uncertainty: how depth-2 training extrapolates to depth-3 under different supervision in a clean constructed control. Purpose: measure depth-3 OOD baseline.* -> Receipt `6387424a5374`
- **Step 2** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: At depth-3 OOD, repeated-terminal collapsed to 19.5% while stepwise held 100%. Uncertainty: does degradation worsen at depth-4 OOD? Purpose: test depth-4 extrapolation.* -> Receipt `cb2155dd6ae0`
- **Step 3** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Depth-4 stressed repeated-terminal further. Uncertainty: is the effect seed-specific? Purpose: replicate on independent seed 2026.* -> Receipt `1dd8c242df51`
- **Step 4** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Replicated across seeds. Uncertainty: whether stronger auxiliary weight (1.5) amplifies repeated-terminal distortion. Purpose: sweep aux_weight=1.5.* -> Receipt `0e2bbbbc8251`
- **Step 5** (`eval_xor_revocation`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Stronger repeated-terminal weight worsened OOD collapse. Uncertainty: when latent compression drops continuation state, what is the exact regret floor? Purpose: verify exact DG2-002 revocation counterexample.* -> Receipt `0942c6c4207d`
- **Step 6** (`eval_leakage_audit`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Continuation-insufficient bottlenecks face an exact 1/32 regret floor. Uncertainty: leakage risk on a 32-item depth-OOD eval split. Purpose: run EvalMath leakage audit for depth-OOD screening.* -> Receipt `172fd5573904`

## Alternative Recipes

Evaluated competing arms across matched budgets, including negative controls (`stepwise_shuffled`, `terminal_repeated`, under-rank `k=2`, and uncalibrated double-testing) without altering live training.

## Quantitative Forecasts

Chronology mode: `constructed_control_plus_prospective_100m_probe_plan`. All already-observed Step 1-383 metrics are treated strictly as retrospective. New prospective forecasts apply only to unacquired frozen Step-383 public-dev evaluations and future Stage-500M steps (> 383).

## Intervention Design

Every action executed through isolated read-only or CPU-only gym adapters with pre-declared decision proxies placed outside `<think></think>` and cryptographic observation receipts.

## Counterfactual Analysis

Counterfactual perturbations tested across budgets (`B=3` vs `B=2`), extrapolated visit depths (`K=3` vs `K=4`), auxiliary loss weights (`0.25, 0.50, 1.00, 1.50`), and noise/root scaling (`n=16` vs `n=60`).

## Failure Analysis

Preserved negative results and failure modes:

- Step 1 (aux=0.5, ood=3): terminal_repeated OOD acc=0.1953 & stepwise_shuffled OOD acc=0.0781 (vs stepwise_exact=1.0).
- Step 2 (aux=0.5, ood=4): terminal_repeated OOD acc=0.1016 & stepwise_shuffled OOD acc=0.0312 (vs stepwise_exact=1.0).
- Step 3 (aux=0.5, ood=4): terminal_repeated OOD acc=0.1484 & stepwise_shuffled OOD acc=0.0703 (vs stepwise_exact=1.0).
- Step 4 (aux=1.5, ood=3): terminal_repeated OOD acc=0.0234 & stepwise_shuffled OOD acc=0.0 (vs stepwise_exact=1.0).

## Scientific Continuation

Revisions from independent observations:

- Step 1: Confirmed stepwise_exact > terminal_repeated on constructed depth-3 control (seed=137).
- Step 2: Confirmed stepwise_exact > terminal_repeated on constructed depth-4 control (seed=137).
- Step 3: Confirmed stepwise_exact > terminal_repeated on constructed depth-4 control (seed=2026).
- Step 4: Confirmed stepwise_exact > terminal_repeated on constructed depth-3 control (seed=137).
- Step 5: Exact revocation regret floor=1/32 (marginals 5/8, optimal actions wait/act).
- Step 6: Completed `evalmath_feedback_leakage` (exact_analytical_finite_oracle) audit.

Advisory successor recipe:
```json
{
  "advisory_only": true,
  "parent_checkpoint_id": "aleph-direct-a-stage100m-tpu-v5e1-step0383-group_0383_bd4563db4b30",
  "proposed_action": "fixed_two_visits_with_matched_token_and_matched_flop_branch_protocol",
  "changes": [
    "Do not alter Aleph's 2-visit core schedule prior to frozen Step-383 depth-3/4 evaluation.",
    "Design separate matched-token AND matched-executed-block branches (untied 24-block vs randomized-visit) on bounded proxy scale first."
  ]
}
```

## Formal Mathematics

Analytical bounds verified with exact `fractions.Fraction` arithmetic (`allocation_v3`, `xor_memory_gym`, `evalmath_adapters`); constructed CPU controls explicitly labeled as `constructed_mechanistic_control_cpu` and never conflated with 1B proofs.

## Literature Synthesis

Follows arXiv:2611.33148 (CoT-Proxy): concise public decision proxies precede each action outside the student reasoning block, paired with independent gym observations and separate authorized open-teacher student policy transfer.

