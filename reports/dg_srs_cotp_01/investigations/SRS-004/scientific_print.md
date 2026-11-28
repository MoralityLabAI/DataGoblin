# RLT Supervision & Auxiliary Loss Design: Exact Step Labels vs Repeated Terminal Labels

**Investigation ID:** `DG-SRS-COTP-INV-003` | **Root:** `SRS-004` | **Decisions:** `6`
**Actor Provenance:** `offline_gym_interactive_policy_pilot` | **Chronology:** `constructed_control_plus_exact_oracle_design`
**Investigation SHA-256:** `1b8bd607008d7cecca5280295e734225d9a38b08adae0a7836045fe628a036a3`

## Theoretical Foundations

Let $h_1 = Wx$ and $h_2 = W^2 x$ with true step transition $M$ ($y_1 = Mx$, $y_2 = M^2 x$). The repeated-terminal loss $\mathcal{L}_{\text{rep}} = \frac{1}{2}\|W^2 x - M^2 x\|^2 + \frac{\lambda}{2}\|Wx - M^2 x\|^2$ pulls $W$ simultaneously toward $M$ (via $W^2 \approx M^2$) and toward $M^2$ (via $W \approx M^2$), creating an incompatible fixed point whenever $M^2 \neq M$. By contrast, exact stepwise supervision $\mathcal{L}_{\text{step}} = \frac{1}{2}\|W^2 x - M^2 x\|^2 + \frac{\lambda}{2}\|Wx - Mx\|^2$ shares the exact unique global minimizer $W^* = M$.

## Architecture Analysis

Bound to frozen `datagoblin.aleph.direct-production-recipe.v1` (`999,352,320` unique parameters: 4 shell/answer blocks FFN `8192`, 10 shared core blocks FFN `8960`, 2 reasoning visits + 1 answer visit = 24 executed blocks, SmolLM2 vocab `49,152`, RoPE base `10000`, explicit BF16 compute + FP32 master weights/moments). Ten physical reasoning blocks are strictly distinct from two visits.

## Mechanistic Hypotheses

Investigated root `SRS-004` across `6` interactive decisions, separating real read-only training telemetry, exact analytical finite oracles, and constructed mechanistic CPU controls.

## Learning Dynamics

Observed trajectory evidence:

- **Step 1** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Repeated-terminal auxiliary loss conflicts with M^2 != M. Uncertainty: effect magnitude at small aux_weight=0.25. Purpose: run low-weight 4-arm control.* -> Receipt `7fd231ae8f2f`
- **Step 2** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Even at aux_weight=0.25, terminal_repeated degrades OOD accuracy. Uncertainty: behavior at matched aux_weight=0.50. Purpose: run standard 4-arm control.* -> Receipt `6387424a5374`
- **Step 3** (`eval_rlt_supervision`, evidence=`constructed_mechanistic_control_cpu`): Proxy: *Evidence: Shuffled stepwise negative control failed (7.8% OOD), ruling out generic regularization. Uncertainty: does aux_weight=1.0 worsen repeated-terminal monotonically? Purpose: test high-weight dose response.* -> Receipt `f8fd369ff2d1`
- **Step 4** (`eval_xor_revocation`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Monotone dose-response collapse under terminal_repeated verified. Uncertainty: whether value-aware auxiliary targets also avoid bottleneck regret under revocation. Purpose: verify exact XOR revocation oracle.* -> Receipt `0942c6c4207d`
- **Step 5** (`eval_bayesian_alloc`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Exact step/value targets eliminate incompatible fixed points. Uncertainty: how to allocate scarce evaluation budget B=3 when step verifiers may be noisy. Purpose: solve exact Bayesian allocation for noisy step-label verifier.* -> Receipt `cc972cfa8930`
- **Step 6** (`eval_frc_audit`, evidence=`exact_analytical_finite_oracle`): Proxy: *Evidence: Calibration protects against biased step verifiers. Uncertainty: minimum queries under FRC equality oracle for 4 auxiliary loss candidates. Purpose: compute exact FRC query floor.* -> Receipt `88045dabea10`

## Alternative Recipes

Evaluated competing arms across matched budgets, including negative controls (`stepwise_shuffled`, `terminal_repeated`, under-rank `k=2`, and uncalibrated double-testing) without altering live training.

## Quantitative Forecasts

Chronology mode: `constructed_control_plus_exact_oracle_design`. All already-observed Step 1-383 metrics are treated strictly as retrospective. New prospective forecasts apply only to unacquired frozen Step-383 public-dev evaluations and future Stage-500M steps (> 383).

## Intervention Design

Every action executed through isolated read-only or CPU-only gym adapters with pre-declared decision proxies placed outside `<think></think>` and cryptographic observation receipts.

## Counterfactual Analysis

Counterfactual perturbations tested across budgets (`B=3` vs `B=2`), extrapolated visit depths (`K=3` vs `K=4`), auxiliary loss weights (`0.25, 0.50, 1.00, 1.50`), and noise/root scaling (`n=16` vs `n=60`).

## Failure Analysis

Preserved negative results and failure modes:

- Step 1 (aux=0.25, ood=3): terminal_repeated OOD acc=0.6172 & stepwise_shuffled OOD acc=0.2266 (vs stepwise_exact=1.0).
- Step 2 (aux=0.5, ood=3): terminal_repeated OOD acc=0.1953 & stepwise_shuffled OOD acc=0.0781 (vs stepwise_exact=1.0).
- Step 3 (aux=1.0, ood=3): terminal_repeated OOD acc=0.0703 & stepwise_shuffled OOD acc=0.0234 (vs stepwise_exact=1.0).

## Scientific Continuation

Revisions from independent observations:

- Step 1: Confirmed stepwise_exact > terminal_repeated on constructed depth-3 control (seed=137).
- Step 2: Confirmed stepwise_exact > terminal_repeated on constructed depth-3 control (seed=137).
- Step 3: Confirmed stepwise_exact > terminal_repeated on constructed depth-3 control (seed=137).
- Step 4: Exact revocation regret floor=1/32 (marginals 5/8, optimal actions wait/act).
- Step 5 (B=3): Exact Bayes optimal first action=test_target (value=891/2500), uncalibrated regret=81/250.
- Step 6: Completed `evalmath_frc_self_eval` (exact_analytical_finite_oracle) audit.

Advisory successor recipe:
```json
{
  "advisory_only": true,
  "parent_checkpoint_id": "aleph-direct-a-stage100m-tpu-v5e1-step0383-group_0383_bd4563db4b30",
  "proposed_action": "stepwise_exact_with_shuffled_negative_control",
  "changes": [
    "Reject repeated-terminal auxiliary supervision on multi-visit reasoning blocks.",
    "Pair every proposed intermediate/value auxiliary objective with a matched-weight shuffled negative control before promotion."
  ]
}
```

## Formal Mathematics

Analytical bounds verified with exact `fractions.Fraction` arithmetic (`allocation_v3`, `xor_memory_gym`, `evalmath_adapters`); constructed CPU controls explicitly labeled as `constructed_mechanistic_control_cpu` and never conflated with 1B proofs.

## Literature Synthesis

Follows arXiv:2611.33148 (CoT-Proxy): concise public decision proxies precede each action outside the student reasoning block, paired with independent gym observations and separate authorized open-teacher student policy transfer.

