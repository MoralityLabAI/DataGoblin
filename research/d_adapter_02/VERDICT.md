# D-ADAPTER-02 Verdict — Per-Layer Locality Capacity Gate & Anti-Interference Specialist Training

- **Screening Policy:** `global_intertwiner_status = RETIRED`, `cheap_screen_methods = ['ordinary_adapter_sim', 'equal_rank_pca']`, `require_locality_capacity_gate_before_transport = True`.
- **Part A Locality Capacity Gate:** **`PASSING_SITES_FOUND`** (`24/24` `(visit, layer)` sites passed at `r <= 32`; local transport maps fitted: `4`).
- **Part B Anti-Interference A/B on Fresh `F1..F4` (`N=36`):** Frozen Base `19.4%` | Naive Combined `17.1%` (`18` pairs) | **Anti-Interference Combined `16.8%`** (`18` pairs, `-0.3 pp` vs naive, `-2.6 pp` vs base).
- **Exact Rollback & Base Integrity:** `base_weights_bit_identical = True`, `rollback_max_logit_diff = 0.0` (`Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d`).

## 1. Part A — Per-Layer / Per-Visit Locality Energy Curves & Live Single-Layer Causal Logit Patching

| Site | Act Shift E(r=16 / 32 / 64) | Single-Layer JVP Full E(r=16 / 32) | Adapter-Delta JVP E(r=16 / 32) | Live Causal Logit Cos(r=16 / 32) | Live Causal Logit Var(r=16 / 32) | Gate |
|---|---:|---:|---:|---:|---:|---|
| `p0_L10` | 0.969 / 0.985 / 0.995 | 0.728 / 0.726 | 0.165 / 0.191 | +0.799 / +0.818 | +0.623 / +0.661 | `PASS (r=8)` |
| `p0_L11` | 0.962 / 0.985 / 0.996 | 0.746 / 0.738 | 0.166 / 0.190 | +0.822 / +0.819 | +0.665 / +0.659 | `PASS (r=16)` |
| `p0_L12` | 0.948 / 0.981 / 0.995 | 0.725 / 0.727 | 0.154 / 0.209 | +0.747 / +0.781 | +0.519 / +0.589 | `PASS (r=16)` |
| `p0_L13` | 0.950 / 0.979 / 0.994 | 0.695 / 0.701 | 0.138 / 0.156 | +0.811 / +0.853 | +0.650 / +0.723 | `PASS (r=16)` |
| `p0_L14` | 0.965 / 0.985 / 0.996 | 0.710 / 0.718 | 0.154 / 0.200 | +0.868 / +0.880 | +0.729 / +0.752 | `PASS (r=8)` |
| `p0_L15` | 0.948 / 0.982 / 0.995 | 0.750 / 0.766 | 0.254 / 0.304 | +0.786 / +0.793 | +0.609 / +0.615 | `PASS (r=8)` |
| `p0_L16` | 0.945 / 0.979 / 0.995 | 0.788 / 0.799 | 0.334 / 0.397 | +0.862 / +0.872 | +0.737 / +0.757 | `PASS (r=4)` |
| `p0_L17` | 0.936 / 0.974 / 0.994 | 0.827 / 0.834 | 0.234 / 0.295 | +0.851 / +0.868 | +0.703 / +0.732 | `PASS (r=8)` |
| `p0_L18` | 0.933 / 0.975 / 0.993 | 0.861 / 0.867 | 0.289 / 0.334 | +0.758 / +0.788 | +0.541 / +0.594 | `PASS (r=16)` |
| `p0_L19` | 0.937 / 0.975 / 0.993 | 0.871 / 0.882 | 0.309 / 0.397 | +0.822 / +0.847 | +0.665 / +0.708 | `PASS (r=8)` |
| `p0_L20` | 0.939 / 0.978 / 0.995 | 0.898 / 0.902 | 0.234 / 0.300 | +0.765 / +0.816 | +0.571 / +0.640 | `PASS (r=8)` |
| `p0_L21` | 0.975 / 0.992 / 0.998 | 0.971 / 0.963 | 0.818 / 0.782 | +0.813 / +0.843 | +0.663 / +0.713 | `PASS (r=4)` |
| `p1_L10` | 0.950 / 0.979 / 0.994 | 0.752 / 0.760 | 0.169 / 0.204 | +0.894 / +0.917 | +0.753 / +0.806 | `PASS (r=8)` |
| `p1_L11` | 0.949 / 0.979 / 0.994 | 0.756 / 0.758 | 0.250 / 0.306 | +0.852 / +0.934 | +0.698 / +0.846 | `PASS (r=8)` |
| `p1_L12` | 0.941 / 0.974 / 0.993 | 0.740 / 0.745 | 0.163 / 0.202 | +0.934 / +0.957 | +0.822 / +0.883 | `PASS (r=8)` |
| `p1_L13` | 0.938 / 0.973 / 0.992 | 0.702 / 0.702 | 0.128 / 0.178 | +0.924 / +0.962 | +0.781 / +0.888 | `PASS (r=16)` |
| `p1_L14` | 0.955 / 0.982 / 0.995 | 0.717 / 0.729 | 0.218 / 0.287 | +0.930 / +0.947 | +0.831 / +0.868 | `PASS (r=4)` |
| `p1_L15` | 0.946 / 0.978 / 0.994 | 0.688 / 0.701 | 0.209 / 0.261 | +0.927 / +0.965 | +0.819 / +0.910 | `PASS (r=4)` |
| `p1_L16` | 0.938 / 0.977 / 0.994 | 0.736 / 0.734 | 0.182 / 0.253 | +0.908 / +0.933 | +0.734 / +0.800 | `PASS (r=16)` |
| `p1_L17` | 0.919 / 0.967 / 0.991 | 0.739 / 0.748 | 0.237 / 0.266 | +0.917 / +0.930 | +0.769 / +0.807 | `PASS (r=4)` |
| `p1_L18` | 0.921 / 0.970 / 0.993 | 0.747 / 0.749 | 0.143 / 0.196 | +0.942 / +0.950 | +0.862 / +0.880 | `PASS (r=4)` |
| `p1_L19` | 0.902 / 0.964 / 0.991 | 0.723 / 0.730 | 0.206 / 0.226 | +0.847 / +0.914 | +0.607 / +0.742 | `PASS (r=16)` |
| `p1_L20` | 0.905 / 0.964 / 0.992 | 0.743 / 0.759 | 0.218 / 0.263 | +0.870 / +0.928 | +0.712 / +0.825 | `PASS (r=16)` |
| `p1_L21` | 0.927 / 0.972 / 0.994 | 0.784 / 0.815 | 0.375 / 0.405 | +0.932 / +0.953 | +0.865 / +0.903 | `PASS (r=4)` |

- **Mechanistic split (`jvp_full` vs `jvp_delta`):** Only `1/24` site(s) clear `jvp_delta(r<=32) >= 0.50` (peak `p0_L21` at `0.782`); on the remaining sites, `jvp_full` is dominated by the frozen residual skip connection `I + J_base`, while single-layer forward activation shifts carry `58.9%-91.0%` of live single-layer causal logit variance.

### Cheap Screening Policy Benchmark (`D-ADAPTER-01` Fresh `N=45` Combinations, 0 JVPs)

| Cheap Screening Method | Fresh Pass rho | Fresh Synergy rho | Fresh NLL rho | Top-3 Mean Pass Regret | Top-3 Mean NLL Regret |
|---|---:|---:|---:|---:|---:|
| `ordinary_adapter_sim` | +0.318 | +0.189 | +0.076 | 0.0370 | 0.1386 |
| `equal_rank_pca` | +0.134 | +0.057 | +0.305 | 0.0648 | 0.0305 |
| `cheap_screen_sim_plus_pca` | +0.207 | +0.080 | +0.203 | 0.0648 | 0.0442 |

### Capacity-Gated Local Transport Audit

| Passing Site | Rank | Held-Out Local `D` Cos (Rel Err) | Identity Cos (Rel Err) | Shuffled Dir Cos (Rel Err) | Beats Id & Shuf |
|---|---:|---:|---:|---:|---|
| `p1_L16` | 16 | +0.9993 (0.0362) | +0.9981 (0.0598) | +0.9457 (0.3296) | `True` |
| `p1_L18` | 4 | +0.9996 (0.0281) | +0.9993 (0.0375) | +0.9876 (0.1563) | `True` |
| `p1_L20` | 16 | +0.9985 (0.0605) | +0.9971 (0.0791) | +0.9595 (0.2861) | `True` |
| `p1_L21` | 4 | +0.9977 (0.0715) | +0.9953 (0.1032) | +0.5233 (0.9682) | `True` |

- **Gated Local `D` vs Cheap Screening on Fresh `N=45`:** local `D` Pass rho `+0.000` (vs `ordinary_adapter_sim` `+0.318`, shuffled `+0.017`); local `D` NLL rho `+0.088` (vs `equal_rank_pca` `+0.305`, shuffled `+0.121`).

## 2. Part B — Explicit Anti-Interference & Retention Training A/B (4-Role Core Cohort, 22 Arms Each)

| Cohort | Fresh `F1..F4` Singles Pass (N=4) | Fresh `F1..F4` Blends Pass (N=6) | Fresh `F1..F4` Cross-Pass Pass (N=12) | **Fresh `F1..F4` All Combined (N=18)** | Fresh Combined NLL Gain | `eval_c1` Singles / Blends | Canary Acc (Singles / Blends) | Canary Mean KL (Singles / Blends) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` | 19.4% | — | — | **19.4%** | `+0.0000` | 34.7% / — | 95.0% / — | `0.0000` / — |
| `naive_nancloud02` | 18.1% | 18.5% | 16.4% | **17.1%** | `+1.0921` | 38.2% / 42.4% | 92.5% / 94.2% | `0.2695` / `0.1972` |
| **`anti_interference_v1`** | 18.1% | 17.1% | 16.7% | **16.8%** | `+1.0072` | 38.9% / 42.8% | 93.8% / 93.3% | `0.0107` / `0.0070` |

- **Retention & In-Domain Blending Gain:** Explicit KL anchoring + sibling preservation reduced `RETENTION_CANARY_40` mean KL vs frozen base by **`25.3x`** on singles (`0.2695` -> `0.0107`) and **`28.4x`** on blends (`0.1972` -> `0.0070`), while nudging in-domain `eval_c1` up (`38.2%` -> `38.9%` singles; `42.4%` -> `42.8%` blends, vs frozen base `34.7%`).

### Paired Contrasts (Holm-Bonferroni Adjusted)

| Contrast (`A - B`) | Paired Delta [95% CI] | Wilcoxon p | Holm p |
|---|---:|---:|---:|
| `ai_combined_vs_base_heldout_by_root` | -2.62 pp [-9.26, +2.78] | 0.3454 | 1.0000 |
| `ai_vs_naive_eval_c1_blends_by_root` | +0.46 pp [-7.87, +8.57] | 0.6959 | 1.0000 |
| `ai_vs_naive_heldout_combined_by_pair` | -0.31 pp [-2.16, +1.39] | 0.6542 | 1.0000 |
| `ai_vs_naive_heldout_combined_by_root` | -0.31 pp [-2.62, +2.01] | 0.8379 | 1.0000 |
| `naive_combined_vs_base_heldout_by_root` | -2.31 pp [-10.04, +4.32] | 0.5403 | 1.0000 |

## 3. Compute Accounting (`$0.00` Cloud Spend)

- **Part A Locality Sweep (24 `(visit, layer)` sites, `138240` single-layer JVPs + live single-layer causal patching):** `1673.29 s`.
- **Part B Training (4 anti-interference specialists, `2.56M` params each):** `3856.56 s`.
- **Part B Matched A/B Evaluation (`F1..F4`, `eval_c1`, `RETENTION_CANARY_40`):** `12248.59 s`.
- **Total Wall Time:** `12332.63 s` | **Peak VRAM:** `8333.9 MiB` | **Host RSS:** `357.6 MiB`.

## 4. Honest Negatives & Operational Policy

- **Capacity-gated local transport (`4` sites) did NOT beat cheap screening on fresh pass rate:** local `D` rho `+0.000` vs `ordinary_adapter_sim` `+0.318` (shuffled local `D` `+0.017`).
- **Combined anti-interference adapters still did not exceed frozen base on fresh `F1..F4`:** `16.8%` vs frozen base `19.4%` (naive `17.1%`).
- **No net combined pass-rate gain over naive specialists on fresh `F1..F4`:** anti-interference `16.8%` vs naive `17.1%`.
- **Global intertwiner policy:** Global multi-pass `D` fitting remains **RETIRED** (per D-ADAPTER-01 PR #395 @ `163c73d9`); ordinary adapter similarity + equal-rank PCA remain the default cheap screening baseline.
