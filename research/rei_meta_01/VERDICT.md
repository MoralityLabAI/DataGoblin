# REI-META-01 Verdict — Nanbeige Periodic Adaptation Prototype

- **Frozen Base Model:** `Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5` (`bfloat16`, `12/12` SHA-256 verified, `0` base weight updates: `sha_before == sha_after`).
- **Bounded GPU Lease:** `1237dbf6` on `NVIDIA GeForce RTX 5080 Laptop GPU` (peak BF16 backward VRAM `8129.0 MiB`, spill `0 MiB`, wall time `5723.74 s`, zero paid compute, zero Silico launch).
- **Rollback & Human Promotion Gate:** `rollback_max_logit_diff = 0.0`, `cycle2_to_cycle1_rollback_diff = 0.0`, Cycle-1 SFT state = `QUALIFIED_AWAITING_HUMAN_PROMOTION`, Cycle-2 composed state = `QUALIFIED_AWAITING_HUMAN_PROMOTION`, `human_approved = False`, `autonomous_deployment_blocked = True`.

## Executive Summary

1. **Cycle-1 Individual Adapters vs Frozen Base (`eval_confirm_c1`, `N=48` fresh roots x orig/rewrite/decoy):** Frozen base achieves **35.4%** joint West∩South pass; best single Cycle-1 adapter on `dev_routing` (`adapter_critique`) reaches **91.7%**.
2. **Routing Tournament (`Fixed` vs `Output-Only` vs `Bounded Learned Meta-Guide`):** `bounded_meta_guide_discrete` reaches **93.8%** (`45/48`), matching **100% of the 4-arm Cycle-1 oracle ceiling** (**93.8%**), significantly outperforming `fixed_base` (+58.3 pp [+43.8, +72.9] (p=0.0000, Holm=0.0000)) and beating the shuffled-visit control **85.4%** (+8.3 pp [+2.1, +16.7] (p=0.0455, Holm=0.2730)). Its edge over `fixed_best_single_dev` / `output_only_discrete` (**91.7%**, +2.1 pp [+0.0, +6.2] (p=0.3173, Holm=1.0000)) is directional but not significant at `N=48`; live simplex interpolation (`fixed_uniform_mix` = **89.6%**, `output_only_simplex` = **89.6%**, `bounded_meta_guide_simplex` = **89.6%**) trailed discrete routing and exhibited severe GAUGE-05 output-confidence inversion (`AUROC 0.090-0.110`).
3. **Qualified-Only Consolidation (`adapter_sft_consolidated_c1`):** Strictly filtering to West∩South-verified episodes (`dev_routing` OOF yield `45/48`, rejected `3`) produced a single `4.88 MiB` FP16 SFT adapter achieving **100.0%** (`48/48`) on held-out `eval_confirm_c1` (+64.6 pp [+50.0, +77.1] (p=0.0000, Holm=0.0000) vs base; +6.2 pp [+0.0, +14.6] (p=0.0833, Holm=0.2498) vs Cycle-1 routed meta-guide), resolving all remaining critique defect-detection errors.
4. **Separate Cycle-2 Learning Cycle (`[996001..996096]`, novel joint 3-condition task):** On Cycle-1 retention (`eval_confirm_c1`), `c1_sft + c2_delta` retains **100.0%** (`0.0 pp` forgetting) and significantly outperforms `base + c2_from_base` (**83.3%**, +16.7 pp [+6.2, +27.1] (p=0.0047, Holm=0.0187)). On fresh `eval_c2`, `c1_sft` provides significant zero-shot transfer (**85.4%** vs base **50.0%**, +35.4 pp [+14.6, +54.2] (p=0.0023, Holm=0.0113)) and cuts initial Cycle-2 training cross-entropy loss **21.2x** (`6.416 -> 0.303`); notably, modular `c1_routed_zeroshot` reached **100.0%** zero-shot (outperforming single-adapter `c1_sft_zeroshot` by `+14.6 pp` on novel provenance-trap composition). Post-training on `train_c2`, both `base + c2_from_base` (**100.0%**) and `c1_sft + c2_delta` (**100.0%**) saturated at ceiling (`+0.0 pp`, `Holm p=1.0`), so Cycle-2 marginal value manifested in zero-shot transfer, optimization efficiency, and Cycle-1 retention rather than post-training `eval_c2` ceiling lift.

## 1. Visit-Indexed Blind Calibration & Cross-Pass Transport Hypothesis

Cached `BAE-05-NANBEIGE @ 28701db7` measured a `8.97x` cross-loop scale jump and `83.75 deg` rotation across `InterLoopRMSNorm`. On REI-META-01's readout-blind 32-root calibration split, frozen base shows a **`8.90x`** exit scale jump (`p0_L21_norm` -> `p1_L21_norm`). Cross-pass transport was tested empirically per adapter:

| Model / Adapter | `p0` RMS | `p1` RMS | Scale Ratio | Polar Rot (deg) | Conformal `log_std` | Linear `R^2` | Transport Invariant? |
|---|---:|---:|---:|---:|---:|---:|---|
| `adapter_annotation` | 0.5495 | 3.9361 | 7.16x | 73.6 | 2.373 | 0.954 | `False` |
| `adapter_critique` | 0.4571 | 2.8390 | 6.21x | 47.4 | 1.763 | 0.853 | `False` |
| `adapter_retention` | 0.5354 | 3.5810 | 6.69x | 68.1 | 1.908 | 0.943 | `False` |
| `base` | 0.4400 | 3.9154 | 8.90x | 83.1 | 1.717 | 0.990 | `False` |
| `adapter_sft_consolidated_c1` | 0.5943 | 3.8259 | 6.44x | 62.7 | 1.386 | 0.998 | `False` |

## 2. Cycle-1 Routing Tournament (`eval_confirm_c1`, `N=48` Fresh Roots)

| Policy | Joint West∩South | West Pass | Orig Acc | Rewrite Acc | South Pass | Decoy Ret | Rewrite Inv | Conf AUROC (Sep.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bounded_meta_guide_discrete` | **93.8%** | 93.8% | 93.8% | 100.0% | 93.8% | 100.0% | 93.8% | 0.808 |
| `bounded_meta_guide_simplex` | **89.6%** | 89.6% | 89.6% | 100.0% | 89.6% | 100.0% | 89.6% | 0.110 |
| `fixed_adapter_annotation` | **83.3%** | 83.3% | 83.3% | 100.0% | 83.3% | 100.0% | 83.3% | 0.851 |
| `fixed_adapter_critique` | **91.7%** | 91.7% | 93.8% | 97.9% | 91.7% | 100.0% | 91.7% | 0.947 |
| `fixed_adapter_retention` | **83.3%** | 83.3% | 83.3% | 100.0% | 83.3% | 100.0% | 83.3% | 0.439 |
| `fixed_base` | **35.4%** | 35.4% | 50.0% | 72.9% | 35.4% | 100.0% | 47.9% | 0.387 |
| `fixed_best_single_dev` | **91.7%** | 91.7% | 93.8% | 97.9% | 91.7% | 100.0% | 91.7% | 0.947 |
| `fixed_uniform_mix` | **89.6%** | 89.6% | 89.6% | 100.0% | 89.6% | 100.0% | 89.6% | 0.222 |
| `meta_guide_p0_only_discrete` | **93.8%** | 93.8% | 93.8% | 100.0% | 93.8% | 100.0% | 93.8% | 0.814 |
| `meta_guide_p1_only_discrete` | **93.8%** | 93.8% | 93.8% | 100.0% | 93.8% | 100.0% | 93.8% | 0.875 |
| `meta_guide_shuffled_ctrl` | **85.4%** | 85.4% | 87.5% | 97.9% | 85.4% | 100.0% | 85.4% | 0.801 |
| `output_only_discrete` | **91.7%** | 91.7% | 93.8% | 97.9% | 91.7% | 100.0% | 91.7% | 0.921 |
| `output_only_simplex` | **89.6%** | 89.6% | 89.6% | 100.0% | 89.6% | 100.0% | 89.6% | 0.090 |

### Paired Root Bootstrap & Holm-Bonferroni Contrasts (`eval_confirm_c1`)

| Contrast (`A - B`) | Paired Delta (95% CI, Wilcoxon, Holm) | W/L/T |
|---|---|---|
| `meta_disc_vs_base` | +58.3 pp [+43.8, +72.9] (p=0.0000, Holm=0.0000) | 28/0/20 |
| `meta_disc_vs_best_single_dev` | +2.1 pp [+0.0, +6.2] (p=0.3173, Holm=1.0000) | 1/0/47 |
| `meta_disc_vs_output_only_disc` | +2.1 pp [+0.0, +6.2] (p=0.3173, Holm=1.0000) | 1/0/47 |
| `meta_disc_vs_shuffled_ctrl` | +8.3 pp [+2.1, +16.7] (p=0.0455, Holm=0.2730) | 4/0/44 |
| `meta_disc_vs_uniform_mix` | +4.2 pp [+0.0, +10.4] (p=0.1573, Holm=0.7865) | 2/0/46 |
| `meta_simp_vs_output_only_simp` | +0.0 pp [+0.0, +0.0] (p=1.0000, Holm=1.0000) | 0/0/48 |
| `meta_simp_vs_uniform_mix` | +0.0 pp [+0.0, +0.0] (p=1.0000, Holm=1.0000) | 0/0/48 |
| `output_only_disc_vs_base` | +56.2 pp [+41.7, +70.8] (p=0.0000, Holm=0.0000) | 27/0/21 |

## 3. Consolidation, Cycle-1 Retention & Cycle-2 Marginal Value

### Cycle-1 Retention on Held-Out `eval_confirm_c1` (`N=48`)

| Arm | Joint West∩South | West Pass | South Pass | Decoy Ret | Orig Acc | Rewrite Acc |
|---|---:|---:|---:|---:|---:|---:|
| `base` | **35.4%** | 35.4% | 35.4% | 100.0% | 50.0% | 72.9% |
| `base_plus_c2_from_base` | **83.3%** | 83.3% | 83.3% | 100.0% | 100.0% | 83.3% |
| `c1_bounded_meta_guide_discrete` | **93.8%** | 93.8% | 93.8% | 100.0% | 93.8% | 100.0% |
| `c1_sft_consolidated` | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `c1_sft_plus_c2_delta` | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

### Cycle-2 Marginal Value on Fresh Disjoint `eval_c2` (`N=48`, `[996049..996096]`)

| Arm | Joint West∩South | West Pass | South Pass | Decoy Ret | Orig Acc | Rewrite Acc |
|---|---:|---:|---:|---:|---:|---:|
| `base_plus_c2_from_base` | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `base_zeroshot` | **50.0%** | 50.0% | 50.0% | 100.0% | 52.1% | 50.0% |
| `c1_routed_zeroshot` | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `c1_sft_plus_c2_delta` | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `c1_sft_zeroshot` | **85.4%** | 85.4% | 85.4% | 100.0% | 91.7% | 89.6% |

### Cycle-1 Retention & Cycle-2 Paired Contrasts (Holm-Bonferroni Adjusted)

| Contrast (`A - B`) | Paired Delta (95% CI, Wilcoxon, Holm) | W/L/T |
|---|---|---|
| `c1_retention_after_c2_minus_c1_sft` | +0.0 pp [+0.0, +0.0] (p=1.0000, Holm=1.0000) | 0/0/48 |
| `c1_retention_c1sft_c2_vs_base_c2` | +16.7 pp [+6.2, +27.1] (p=0.0047, Holm=0.0187) | 8/0/40 |
| `c1_sft_vs_base_on_c1` | +64.6 pp [+50.0, +77.1] (p=0.0000, Holm=0.0000) | 31/0/17 |
| `c1_sft_vs_meta_disc_on_c1` | +6.2 pp [+0.0, +14.6] (p=0.0833, Holm=0.2498) | 3/0/45 |
| `c2_marginal_c1sft_c2_vs_base_c2` | +0.0 pp [+0.0, +0.0] (p=1.0000, Holm=1.0000) | 0/0/48 |
| `c2_trained_c1sft_c2_vs_base_zeroshot` | +50.0 pp [+35.4, +64.6] (p=0.0000, Holm=0.0000) | 24/0/24 |
| `c2_zeroshot_c1_sft_vs_base` | +35.4 pp [+14.6, +54.2] (p=0.0023, Holm=0.0113) | 24/7/17 |

## 4. Cost, Governance, Provenance & Explicit Non-Claims

- **Adapter footprint:** `2,555,904` params (`4.875 MiB` FP16) per adapter across layers `10..21` `q/k/v/o` (`r=8, alpha=16.0`, `10.2236 MFLOPs/tok` across 2 loops).
- **Frozen base immutability:** `base_weights_sha_before == base_weights_sha_after == 06fdaa8e9ecd60c9...` (`0` base weight updates).
- **Exact Rollback:** Base detach max logit diff = `0.0`; Cycle-2 -> Cycle-1 modular detach max logit diff = `0.0`.
- **Non-Claims:** Bounded periodic adaptation on fresh West/South synthetic provenance, critique, and retention worlds does **not** establish general alignment, autonomous self-improvement safety, or production deployment readiness. Output confidence controls are reported separately from independent West/South verifiers and never supervise routing or consolidation.
