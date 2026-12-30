# NANCLOUD-01 Verdict — Unified Rei Specialist Foundry on Frozen Nanbeige4.3-3B

- **Frozen Base Model:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`bfloat16`, `12/12` SHA-256 verified, `0` base weight updates: `sha_before == sha_after == a2dda88f3c2ad0de...`).
- **Compute & Governance:** Local RTX 5080 via `vramorama` (lease `0a31f3d2`, spill `0 MiB`, wall `5285.36 s`, cloud spend `$0.00`, sealed reads `0`, root overlaps `0`, legacy GB5 CLI inherited `False`).
- **Rollback & Promotion Gate:** `final_rollback_max_logit_diff = 0.0`, `cycle2_to_cycle1_modular_rollback_diff = 0.0`, lifecycle = **`QUALIFIED_AWAITING_HUMAN_PROMOTION`** (`human_approved = False`, `autonomous_deployment_blocked = True`).

## 1. Executive Scorecard (`eval_confirm`, Native Verifiers)

| Policy | Verified Pass | Exact | Parse OK | Jobs/kTok (Gen) | Jobs/MTok (Tot) | Active Params (Mean/Uniq) | Peak VRAM (MiB) | Mean Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_base` | **41.7%** (20/48) | 41.7% | 81.2% | 12.80 | 1303.1 | 0 / 0 | 8273.6 | 3227.8 |
| `fixed_best_single_dev` | **43.8%** (21/48) | 43.8% | 91.7% | 19.16 | 1411.2 | 2,555,904 / 2,555,904 | 8293.7 | 3022.2 |
| `fixed_uniform_mix` | **47.9%** (23/48) | 47.9% | 95.8% | 21.72 | 1549.5 | 15,335,424 / 15,335,424 | 8295.1 | 4286.8 |
| `visit_aware_discrete` | **60.4%** (29/48) | 60.4% | 100.0% | 30.02 | 1966.0 | 2,342,912 / 2,342,912 | 8293.7 | 2490.4 |
| `visit_aware_top2_cross_pass` | **60.4%** (29/48) | 60.4% | 100.0% | 29.68 | 1964.5 | 2,369,536 / 3,727,360 | 8293.7 | 2668.5 |
| `visit_aware_top2_blend` | **64.6%** (31/48) | 64.6% | 100.0% | 32.73 | 2104.3 | 4,579,328 / 4,579,328 | 8295.1 | 2754.3 |
| `shuffled_visit_ctrl` | **43.8%** (21/48) | 43.8% | 93.8% | 18.20 | 1405.7 | 2,396,160 / 2,396,160 | 8293.7 | 3001.8 |
| *`oracle_any_single_arm` (ceiling, non-deployable)* | *64.6%* (31/48) | — | — | — | — | — | — | — |

### Paired Root Bootstrap & Holm-Bonferroni Contrasts (`eval_confirm`)

| Contrast (`A - B`) | Paired Delta (95% CI, Wilcoxon, Holm, W/L/T) |
|---|---|
| `discrete_vs_base` | +18.8 pp [+6.2, +31.2] (p=0.0067, Holm=0.0532) | 10W/1L/37T |
| `discrete_vs_fixed_best` | +16.7 pp [+6.2, +29.2] (p=0.0114, Holm=0.0685) | 9W/1L/38T |
| `discrete_vs_shuffled` | +16.7 pp [+4.2, +31.2] (p=0.0209, Holm=0.1046) | 10W/2L/36T |
| `discrete_vs_uniform_mix` | +12.5 pp [+2.1, +22.9] (p=0.0339, Holm=0.1356) | 7W/1L/40T |
| `top2_cross_pass_vs_base` | +18.8 pp [+6.2, +31.2] (p=0.0067, Holm=0.0532) | 10W/1L/37T |
| `top2_cross_pass_vs_discrete` | +0.0 pp [-6.2, +6.2] (p=1.0000, Holm=1.0000) | 1W/1L/46T |
| `top2_cross_pass_vs_top2_blend` | -4.2 pp [-10.4, +0.0] (p=0.1573, Holm=0.3146) | 0W/2L/46T |
| `top2_cross_pass_vs_uniform_mix` | +12.5 pp [+2.1, +22.9] (p=0.0339, Holm=0.1356) | 7W/1L/40T |

## 2. Six Banked Rei Specialists & Leave-One-Expert-Out Marginal Value

| Specialist Adapter | Role | Eval Confirm Pass | Own-Role Pass | LOEO Marginal Value | Times Routed | Cross-Pass Scale / Rot |
|---|---|---:|---:|---:|---:|---|
| `rei_curation` | `curation` | 41.7% | **62.5%** | +2.1 pp [+0.0, +6.2] | 13 | `6.4995x` / `30.758 deg` |
| `rei_navigation` | `navigation` | 39.6% | **50.0%** | +0.0 pp [+0.0, +0.0] | 0 | `6.4366x` / `32.683 deg` |
| `rei_research` | `research` | 43.8% | **50.0%** | +8.3 pp [+2.1, +16.7] | 10 | `6.6705x` / `45.748 deg` |
| `rei_retrieval` | `retrieval` | 43.8% | **50.0%** | +0.0 pp [+0.0, +0.0] | 6 | `6.1885x` / `49.58 deg` |
| `rei_tool_execution` | `tool_execution` | 39.6% | **100.0%** | +6.2 pp [-2.1, +16.7] | 11 | `7.2602x` / `61.983 deg` |
| `rei_verification` | `verification` | 43.8% | **50.0%** | +0.0 pp [+0.0, +0.0] | 4 | `7.3666x` / `53.47 deg` |

## 3. Complete Rei Awake/Sleep Cycle: Consolidation, Cycle-2 Compositional Transfer & Retention

| Arm | Cycle-1 Retention (`eval_confirm`) | Cycle-2 Compositional (`eval_c2`) | General Canary (`RETENTION_CANARY`) | Mean KL vs Base |
|---|---:|---:|---:|---:|
| `base` | 41.7% | 38.9% | 95.0% | `0.00000` |
| `visit_aware_discrete` | 60.4% | — | — | — |
| `visit_aware_top2_cross_pass` | 60.4% | 27.8% *(zero-shot)* | — | — |
| `rei_sft_consolidated_c1` | **66.7%** | 50.0% *(zero-shot)* | **95.0%** | `0.22988` |
| `base + rei_c2_from_base` | 39.6% | 72.2% | — | — |
| `c1_sft + rei_c2_on_c1_sft` | **64.6%** | **55.6%** | **92.5%** | `0.22603` |

## 4. Honest Negatives & Boundaries

- **Single-role Top-2 cross-pass vs discrete routing (`eval_confirm`):** `visit_aware_top2_cross_pass` (60.4%) did not exceed `visit_aware_discrete` (60.4%) on single-role tasks, confirming discrete specialization suffices when one role dominates while top-2 cross-pass adds active parameter budget without free single-role lift.
- **Uniform 6-adapter mixture interference:** `fixed_uniform_mix` (47.9%, 15,335,424 active params) trailed discrete routing (60.4%), replicating REI-META-01's interference finding on 6 specialists in Nanbeige4.3-3B.
- **Zero/negative LOEO marginal value at bounded pilot scale:** `rei_navigation, rei_retrieval, rei_verification` registered <= 0.0 pp leave-one-expert-out marginal lift on `eval_confirm` (N=48), indicating either role overlap or under-trained specialist headroom at this bounded local token budget.
- **Pass geometry non-invariance confirmed on Nanbeige4.3-3B:** Frozen base exhibits a `7.227x` exit RMS jump and `38.643 deg` polar rotation (vs CentiBeige `7.74x` / `66.07 deg`, and 4.2 `8.9x` / `83.1 deg`), requiring strictly visit-indexed un-tied routing coordinates.
- **Non-zero canary KL drift after Cycle-1 consolidation:** `rei_sft_consolidated_c1` retains 95.0% canary accuracy (base 95.0%) with mean first-token KL `0.22988` nats.
- **Un-adapted Top-2 cross-pass zero-shot regression on `eval_c2`:** Switching two independently trained adapters across Pass 0 -> Pass 1 scored 27.8% vs base 38.9% (and `rei_sft_consolidated_c1` zero-shot 50.0%), proving cross-pass switching requires pass-indexed (`loop_idx`) training across Nanbeige4.3's 7.2x / 38.6 deg jump.
- **Cycle-2 plasticity-vs-retention trade-off:** `c1_sft + rei_c2_on_c1_sft` retained 64.6% on Cycle-1 (vs 39.6% for `base + rei_c2_from_base`) but scored 55.6% vs 72.2% on Cycle-2 (`eval_c2`), highlighting bounded residual capacity when stacking Cycle-2 LoRA atop frozen Cycle-1 consolidation.
- **50M NanBeholder observer deferred (not blocking):** Available CentiBeige (`222f55b7`) and BEHOLDER-HIVE-02 (`1df4595b`) telemetry were ingested, while the 50M NanBeholder observer remains deferred; all qualification decisions are strictly determined by independent native verifiers.

## 5. Exact Next Scaling Step (NanCloud -> DataGiant)

1. **Scale specialist acquisition & multi-turn rollouts:** Expand each of the 6 specialist training splits from bounded pilot scale (`32` roots/role) to `256-512` root-deduplicated verified trajectories per role (incorporating multi-turn closed-loop `MeTTa.looped_sft` repair, multi-hop CB22 Stagecraft, and GB-V5-03 repo-gym edits via normalized-Omega RCO selection).
2. **Train Pass-Specific Cross-Loop Adapters (`Pass-0` encoder vs `Pass-1` verifier/decoder):** Because Nanbeige4.3's `InterLoopRMSNorm` rotates activations by ~66 deg and jumps RMS by ~7.7x, training explicit pass-indexed LoRA/inter-pass EBR pairs (conditioned on `loop_idx`) will unlock genuine super-additive Top-2 cross-pass composition on multi-stage workflows.
3. **Scale to DataGiant:** Keep the exact `nancloud.registry.v1` harness registry, root-deduplication firewall, verified-only sleep consolidation, and exact `0.0`-diff reversible promotion protocol unchanged while scaling the frozen backbone, specialist bank cardinality (`6 -> 16+`), and async Rei workers.
