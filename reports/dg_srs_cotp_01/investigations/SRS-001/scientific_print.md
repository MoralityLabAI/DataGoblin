# Aleph Direct-A Stage-100M Completion (Step 383) and Prospective Stage-500M Continuation

**Investigation ID:** `DG-SRS-COTP-INV-001` | **Root:** `SRS-001` | **Decisions:** `6`
**Actor Provenance:** `offline_gym_interactive_policy_pilot` | **Chronology:** `retrospective_for_step1_to_383_prospective_for_frozen_100m_dev_and_stage_500m`
**Investigation SHA-256:** `dfbfa756ed466329d37c56f2114344ccc48ed5f69c37dd15129268ae7d5e9606`

## Theoretical Foundations

Under the frozen candidate01 schedule, the learning rate at cumulative non-padding position $P$ satisfies $\eta(P) = \eta_{\max} \cdot \min(1, P / P_w)$ with $P_w = 2\times 10^8$ and $\eta_{\max} = 2.5\times 10^{-4}$, yielding $\eta(10^7)=1.25\times 10^{-5}$ at Step 39 and $\eta(10^8)=1.25\times 10^{-4}$ at Step 383. Because Stage-100M packs four distinct data lanes with non-stationary shard boundaries, the per-group cross-entropy decomposes as $\mathcal{L}_g = \sum_{\ell} w_{g,\ell}\,\mathcal{L}_{g,\ell}$. A non-monotonic jump in a single lane $\Delta \mathcal{L}_{g,\ell} > 1.5$ nats alongside exact TPU restart parity ($|\Delta L_{\text{restart}}| = 0$, $|\Delta \|g\|_2| = 0$) separates shard-order heterogeneity from numerical/optimizer corruption.

## Architecture Analysis

Bound to frozen `datagoblin.aleph.direct-production-recipe.v1` (`999,352,320` unique parameters: 4 shell/answer blocks FFN `8192`, 10 shared core blocks FFN `8960`, 2 reasoning visits + 1 answer visit = 24 executed blocks, SmolLM2 vocab `49,152`, RoPE base `10000`, explicit BF16 compute + FP32 master weights/moments). Ten physical reasoning blocks are strictly distinct from two visits.

## Mechanistic Hypotheses

Investigated root `SRS-001` across `6` interactive decisions, separating real read-only training telemetry, exact analytical finite oracles, and constructed mechanistic CPU controls.

## Learning Dynamics

Observed trajectory evidence:

- **Step 1** (`inspect_step341_telemetry`, evidence=`real_read_only_training_telemetry`): Proxy: *Evidence: Step-341 snapshot shows code_tests at 1.20 nats and edu_ref rebound to 5.57. Uncertainty: whether this trend persists to the 100M boundary. Purpose: establish baseline retrospective Step-341 telemetry before checking Step 383.* -> Receipt `6b78581e55f3`
- **Step 2** (`inspect_step383_completion`, evidence=`real_read_only_training_telemetry`): Proxy: *Evidence: Step 341 left 42 groups to 100M with code_tests suspiciously low (1.20). Uncertainty: did code_tests stay near 1.20 or rebound on later shards? Purpose: inspect verified Step-383 (100M) completion telemetry.* -> Receipt `fe1587024c73`
- **Step 3** (`eval_leakage_audit`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Step 383 confirmed code_tests rebounded to 3.72 (step 375) and 2.28 (step 383). Uncertainty: how much feedback leakage occurs if we screen 24 dev items repeatedly? Purpose: bound score-only leakage before touching the frozen Step-383 dev panel.* -> Receipt `4bf07d4c176b`
- **Step 4** (`eval_bayesian_alloc`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Leakage audit bounds shared-error excess at 1/20. Uncertainty: whether to calibrate a noisy dev grader before testing Stage-500M mixture hypotheses under budget B=3. Purpose: compute exact Bayes-optimal verification schedule.* -> Receipt `4694e96d5527`
- **Step 5** (`eval_bayesian_alloc`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Stage-100M is complete (100M pos) and warmup ends at 200M. Uncertainty: if we only have budget B=2 for an early Stage-500M check, does calibration beat double-testing? Purpose: check exact DG2-003 Theorem 1 regime at B=2.* -> Receipt `3e748af9805a`
- **Step 6** (`eval_frc_audit`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Step 383 parity is exact (0.0 diff) and lane rebound is shard-driven. Uncertainty: minimum queries needed to verify self-designed dev checks before Stage-500M. Purpose: compute exact FRC equality-oracle query floor.* -> Receipt `c6c6dbdfbb1b`

## Alternative Recipes

Evaluated competing arms across matched budgets, including negative controls (`stepwise_shuffled`, `terminal_repeated`, under-rank `k=2`, and uncalibrated double-testing) without altering live training.

## Quantitative Forecasts

Chronology mode: `retrospective_for_step1_to_383_prospective_for_frozen_100m_dev_and_stage_500m`. All already-observed Step 1-383 metrics are treated strictly as retrospective. New prospective forecasts apply only to unacquired frozen Step-383 public-dev evaluations and future Stage-500M steps (> 383).

## Intervention Design

Every action executed through isolated read-only or CPU-only gym adapters with pre-declared decision proxies placed outside `<think></think>` and cryptographic observation receipts.

## Counterfactual Analysis

Counterfactual perturbations tested across budgets (`B=3` vs `B=2`), extrapolated visit depths (`K=3` vs `K=4`), auxiliary loss weights (`0.25, 0.50, 1.00, 1.50`), and noise/root scaling (`n=16` vs `n=60`).

## Failure Analysis

Preserved negative results and failure modes:

- Step 1: code_tests_rapid_drop: NLL dropped 9.101 -> 1.2048 (-7.896 nats); audit duplication/boilerplate vs generalization
- Step 1: educational_reference_rebound: NLL rose +1.3256 nats between step 300 and latest step
- Step 2: code_tests_nonmonotonic_rebound_confirmed: NLL dropped to 1.2048 at step 341 then rebounded to 3.7237 at step 375 and 2.2817 at step 383 (supports shard-heterogeneity hypothesis)
- Step 2: educational_reference_rebound: NLL rose +2.0593 nats between step 300 and latest step

## Scientific Continuation

Revisions from independent observations:

- Step 2: Confirmed Stage-100M completion at step 383 (100M pos, exact TPU parity=True); reclassified step 341->383 as retrospective.
- Step 3: Completed `evalmath_feedback_leakage` (exact_analytical_finite_oracle) audit.
- Step 4 (B=3): Exact Bayes optimal first action=test_target (value=5603/16000), uncalibrated regret=4489/16000.
- Step 5 (B=2): Exact Bayes optimal first action=second_grader_audit (value=7/20), uncalibrated regret=1249/4000.
- Step 6: Completed `evalmath_frc_self_eval` (exact_analytical_finite_oracle) audit.

Advisory successor recipe:
```json
{
  "advisory_only": true,
  "parent_checkpoint_id": "aleph-direct-a-stage100m-tpu-v5e1-step0383-group_0383_bd4563db4b30",
  "parent_checkpoint_sha256": "722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301",
  "proposed_action": "keep_direct_A_freeze_dev_panel_before_stage_500m",
  "changes": [
    "Keep frozen candidate01 architecture (10 shared core blocks x 2 visits, 24 executed blocks) and 200M warmup untouched.",
    "Run offline shard-duplication audit on Stage-100M code_tests (steps 300-383) and evaluate frozen Step-383 on unacquired public-dev panel.",
    "Freeze prospective Stage-500M per-lane forecasts before launching step 384."
  ]
}
```

## Formal Mathematics

Analytical bounds verified with exact `fractions.Fraction` arithmetic (`allocation_v3`, `xor_memory_gym`, `evalmath_adapters`); constructed CPU controls explicitly labeled as `constructed_mechanistic_control_cpu` and never conflated with 1B proofs.

## Literature Synthesis

Follows arXiv:2611.33148 (CoT-Proxy): concise public decision proxies precede each action outside the student reasoning block, paired with independent gym observations and separate authorized open-teacher student policy transfer.

