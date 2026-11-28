# BPD Pass-Specific Physical Rank & Dose-Matched Orthogonal Sham Calibration

**Investigation ID:** `DG-SRS-COTP-INV-004` | **Root:** `SRS-006` | **Decisions:** `6`
**Actor Provenance:** `offline_gym_interactive_policy_pilot` | **Chronology:** `constructed_control_plus_exact_evalmath_calibration`
**Investigation SHA-256:** `ee2d0360337bd7f9656cc254208d2fff2e0528e794e02ed9ccabdfcec8dee5b8`

## Theoretical Foundations

Let $A = U \Sigma U^\top$ have causal rank $r$, with orthogonal projector $P_k = U_{:k} U_{:k}^\top$ and dose-matched orthogonal sham $P_{\text{sham}} = V_{:k} V_{:k}^\top$ ($U^\top V = 0$). For isotropic Gaussian inputs $x \sim \mathcal{N}(0, I_d)$, the clean-minus-kept excess MSE is $\mathbb{E}[\|(P_k - I)Ax\|^2] = \sum_{i=k+1}^r \sigma_i^2$, which vanishes at $k = r$, whereas the sham incurs $\sum_{i=1}^r \sigma_i^2$. Over $n$ independent roots, paired t-power scales as $\sqrt{n}\,\Delta / s_\Delta$; treating passes of one root as independent inflates apparent power via pseudo-replication.

## Architecture Analysis

Bound to frozen `datagoblin.aleph.direct-production-recipe.v1` (`999,352,320` unique parameters: 4 shell/answer blocks FFN `8192`, 10 shared core blocks FFN `8960`, 2 reasoning visits + 1 answer visit = 24 executed blocks, SmolLM2 vocab `49,152`, RoPE base `10000`, explicit BF16 compute + FP32 master weights/moments). Ten physical reasoning blocks are strictly distinct from two visits.

## Mechanistic Hypotheses

Investigated root `SRS-006` across `6` interactive decisions, separating real read-only training telemetry, exact analytical finite oracles, and constructed mechanistic CPU controls.

## Learning Dynamics

Observed trajectory evidence:

- **Step 1** (`eval_bpd_rank_sham`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: True causal rank in constructed NC-08 control is r=4. Uncertainty: baseline target-vs-sham separation at matched retained_rank=4 across 40 roots. Purpose: measure exact rank-4 control.* -> Receipt `d4fb6e54ae7c`
- **Step 2** (`eval_bpd_rank_sham`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Rank-4 achieves 0.0 sham admission and t=7.77. Uncertainty: how much reconstruction loss occurs if compression under-selects rank k=2? Purpose: run under-rank failure probe (k=2).* -> Receipt `eca1d5e0ddd3`
- **Step 3** (`eval_bpd_rank_sham`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: k=2 degrades kept-minus-clean MSE substantially. Uncertainty: how does high observation noise (noise_std=0.6) affect sham admission at n=16 roots? Purpose: stress-test underpowered noisy regime.* -> Receipt `5f5b5c98c9d9`
- **Step 4** (`eval_bpd_rank_sham`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Higher noise weakens t-stat at n=16. Uncertainty: does scaling independent roots to n=60 restore power under noise_std=0.6? Purpose: test root scaling.* -> Receipt `162e206ed739`
- **Step 5** (`eval_leakage_audit`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Increasing independent roots restores paired power without pass pseudo-replication. Uncertainty: leakage bound across 40 roots with 1/4 wrong-item error. Purpose: audit feedback-channel leakage.* -> Receipt `9c508067bbcf`
- **Step 6** (`eval_bayesian_alloc`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Shared-error excess is 3/50 when wrong-item judge error is 1/4. Uncertainty: optimal verification ordering under B=3 with biased-sham risk. Purpose: solve exact Bayesian calibration vs target test.* -> Receipt `4694e96d5527`

## Alternative Recipes

Evaluated competing arms across matched budgets, including negative controls (`stepwise_shuffled`, `terminal_repeated`, under-rank `k=2`, and uncalibrated double-testing) without altering live training.

## Quantitative Forecasts

Chronology mode: `constructed_control_plus_exact_evalmath_calibration`. All already-observed Step 1-383 metrics are treated strictly as retrospective. New prospective forecasts apply only to unacquired frozen Step-383 public-dev evaluations and future Stage-500M steps (> 383).

## Intervention Design

Every action executed through isolated read-only or CPU-only gym adapters with pre-declared decision proxies placed outside `<think></think>` and cryptographic observation receipts.

## Counterfactual Analysis

Counterfactual perturbations tested across budgets (`B=3` vs `B=2`), extrapolated visit depths (`K=3` vs `K=4`), auxiliary loss weights (`0.25, 0.50, 1.00, 1.50`), and noise/root scaling (`n=16` vs `n=60`).

## Failure Analysis

Preserved negative results and failure modes:

- Step 2 (k=2 < r=4): under-rank truncation inflated target_minus_clean=0.037519.
- Step 3 (n=16, noise=0.6): noisy small-n regime reduced t_stat=3.0701.

## Scientific Continuation

Revisions from independent observations:

- Step 1: BPD control (k=4, n=40, noise=0.05) -> t=7.7727, sham_adm=0.0.
- Step 2: BPD control (k=2, n=40, noise=0.05) -> t=6.0946, sham_adm=0.0.
- Step 3: BPD control (k=4, n=16, noise=0.6) -> t=3.0701, sham_adm=0.1875.
- Step 4: BPD control (k=4, n=60, noise=0.6) -> t=8.5919, sham_adm=0.0333.
- Step 5: Completed `evalmath_feedback_leakage` (exact_analytical_finite_oracle) audit.
- Step 6 (B=3): Exact Bayes optimal first action=test_target (value=5603/16000), uncalibrated regret=4489/16000.

Advisory successor recipe:
```json
{
  "advisory_only": true,
  "parent_checkpoint_id": "aleph-direct-a-stage100m-tpu-v5e1-step0383-group_0383_bd4563db4b30",
  "proposed_action": "source_selected_rank_with_60_independent_root_sham_floor",
  "changes": [
    "Calibrate orthogonal dose-matched sham tolerance floor on >=60 independent development roots before any pass-indexed rank compression.",
    "Never pool recurrent passes of a single root as independent statistical samples."
  ]
}
```

## Formal Mathematics

Analytical bounds verified with exact `fractions.Fraction` arithmetic (`allocation_v3`, `xor_memory_gym`, `evalmath_adapters`); constructed CPU controls explicitly labeled as `constructed_mechanistic_control_cpu` and never conflated with 1B proofs.

## Literature Synthesis

Follows arXiv:2611.33148 (CoT-Proxy): concise public decision proxies precede each action outside the student reasoning block, paired with independent gym observations and separate authorized open-teacher student policy transfer.

