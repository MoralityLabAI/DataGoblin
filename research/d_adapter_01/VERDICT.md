# D-ADAPTER-01 Verdict — Predicting Adapter Combinations from Intertwiners

- **Promotion Gate:** **`PROMOTION_DENIED_BELOW_BASELINE`** (`promoted = False`, `human_approved = False`, `all_technical_gates_passed = False`).
- **Pinned Motivation Bundle:** `MoralityLabAI/RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407` (`fixed/WITNESS.md@c591b4d9dcef`, `fixed/GAP.md@1dd2f3b3d494`, `FixedKP.lean@8986f98e3c55`, `Transport.lean@81035ecab942`) — motivation only, not a theorem about models.
- **Pinned Backbone & Adapters:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (base SHA-256 `a2dda88f3c2ad0de...`, `base_weights_bit_identical = True`), `9` frozen `NANCLOUD-02` specialists (PR #392 @ `ba6e15e0`, HF `AlephFunk/nancloud-02-nb43-adapters@cec94a67`).
- **Pre-Arena Cryptographic Lock:** `pre_arena_predictions.json` frozen at `2027-01-01T17:46:52.536648+00:00` (SHA-256 `fa47d9badcda2d49...`, valid=`True`, precedes arena start `2027-01-01T17:46:52.553243+00:00`=`True`).
- **Custody & Noncollapse:** `78` unique roots (`24` calib traces, `18` calib eval, `36` fresh held-out across 4 new families), `0` overlaps with `NANCLOUD-02`, `0` sealed reads; `91` compact rank-`16` intertwiners certified (`min_sigma_min = 0.5000 >= 0.5`, `max_cond = 3.9979 <= 4.0`, `all_certified = True`).

## 1. Fresh Combinations Leaderboard (`N = 45` Pairs Never Seen in Calibration, 4 Fresh Root Families)

Arena ground truth on `fresh_all` (`N = 45`): verified pass rate mean `18.1%` (range `8.3%`-`25.0%`, base `19.4%`), gold-NLL gain mean `+1.0932` (max `+1.1916`).

### 1a. Zero-Shot Structural Prediction -> Fresh Verified Pass Rate (N=45)

| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |
|---|---:|---:|---:|---:|---:|---:|
| **`intertwiner_d`** | **-0.368** [-0.615, -0.069] | -0.284 | -0.364 | 0.0833 | 0.0556 / 0.0648 | 0.0556 |
| `intertwiner_d_orth` | -0.362 [-0.618, -0.075] | -0.277 | -0.351 | 0.0833 | 0.0556 / 0.0648 | 0.0556 |
| `equal_rank_cca` | +0.224 [-0.090, +0.486] | +0.155 | +0.230 | 0.0833 | 0.0556 / 0.0741 | 0.0556 |
| `equal_rank_pca` | +0.054 [-0.259, +0.383] | +0.060 | +0.062 | 0.0556 | 0.0556 / 0.0741 | 0.0667 |
| `ordinary_adapter_sim` | +0.235 [-0.067, +0.530] | +0.182 | +0.269 | 0.0833 | 0.0556 / 0.0648 | 0.0444 |
| `shuffled_trace_d` | -0.304 [-0.588, +0.016] | -0.243 | -0.334 | 0.0833 | 0.0556 / 0.0648 | 0.0444 |
| `shuffled_dir_d` | -0.359 [-0.606, -0.057] | -0.273 | -0.325 | 0.0833 | 0.0556 / 0.0648 | 0.0667 |
| `shuffled_pred_null` | +0.001 [-0.295, +0.259] | +0.002 | +0.003 | 0.0694 | 0.0376 / 0.0671 | 0.0576 |

### 1b. Calibrated Equal-Capacity Transfer (4-Feature Ridge on C1 Calib) -> Fresh Verified Pass Rate (N=45)

| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |
|---|---:|---:|---:|---:|---:|---:|
| **`intertwiner_d`** | **-0.128** [-0.409, +0.197] | -0.095 | -0.142 | 0.0833 | 0.0556 / 0.0741 | 0.0611 |
| `intertwiner_d_orth` | -0.173 [-0.470, +0.130] | -0.118 | -0.161 | 0.0833 | 0.0833 / 0.0833 | 0.0667 |
| `equal_rank_cca` | -0.138 [-0.393, +0.146] | -0.097 | -0.128 | 0.0556 | 0.0556 / 0.0741 | 0.0611 |
| `equal_rank_pca` | -0.043 [-0.355, +0.252] | -0.039 | -0.041 | 0.0556 | 0.0556 / 0.0741 | 0.0611 |
| `ordinary_adapter_sim` | -0.103 [-0.392, +0.196] | -0.083 | -0.098 | 0.0833 | 0.0833 / 0.0833 | 0.0694 |
| `shuffled_trace_d` | -0.115 [-0.407, +0.186] | -0.079 | -0.124 | 0.0833 | 0.0833 / 0.0833 | 0.0611 |
| `shuffled_dir_d` | -0.049 [-0.348, +0.242] | -0.032 | -0.107 | 0.0833 | 0.0556 / 0.0741 | 0.0611 |
| `shuffled_pred_null` | +0.001 [-0.295, +0.259] | +0.002 | +0.003 | 0.0694 | 0.0376 / 0.0671 | 0.0576 |

### 1c. Zero-Shot Compatibility -> Fresh Verified Synergy Over Parent Mean (N=45)

| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |
|---|---:|---:|---:|---:|---:|---:|
| **`intertwiner_d`** | **-0.197** [-0.475, +0.096] | -0.137 | -0.232 | 0.1389 | 0.0694 / 0.1019 | 0.0833 |
| `intertwiner_d_orth` | -0.163 [-0.449, +0.129] | -0.114 | -0.209 | 0.0694 | 0.0694 / 0.0880 | 0.0806 |
| `equal_rank_cca` | +0.112 [-0.233, +0.445] | +0.074 | +0.192 | 0.1389 | 0.1111 / 0.1065 | 0.0750 |
| `equal_rank_pca` | +0.057 [-0.273, +0.375] | +0.056 | +0.124 | 0.1389 | 0.1111 / 0.1065 | 0.0889 |
| `ordinary_adapter_sim` | +0.189 [-0.138, +0.499] | +0.138 | +0.247 | 0.0417 | 0.0417 / 0.0509 | 0.0528 |
| `shuffled_trace_d` | -0.166 [-0.468, +0.141] | -0.114 | -0.222 | 0.0972 | 0.0000 / 0.0370 | 0.0694 |
| `shuffled_dir_d` | -0.195 [-0.484, +0.084] | -0.129 | -0.211 | 0.1528 | 0.0694 / 0.0926 | 0.0833 |
| `shuffled_pred_null` | -0.005 [-0.275, +0.244] | -0.003 | -0.005 | 0.0971 | 0.0649 / 0.0779 | 0.0675 |

### 1d. Zero-Shot Structural Prediction -> Fresh Continuous Gold-NLL Gain (N=45)

| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |
|---|---:|---:|---:|---:|---:|---:|
| **`intertwiner_d`** | **+0.180** [-0.129, +0.459] | +0.119 | +0.075 | 0.0393 | 0.0393 / 0.0543 | 0.0495 |
| `intertwiner_d_orth` | +0.188 [-0.122, +0.462] | +0.121 | +0.074 | 0.0393 | 0.0393 / 0.0526 | 0.0495 |
| `equal_rank_cca` | +0.432 [+0.157, +0.639] | +0.301 | +0.391 | 0.0469 | 0.0244 / 0.0373 | 0.0214 |
| `equal_rank_pca` | +0.482 [+0.194, +0.698] | +0.313 | +0.270 | 0.0587 | 0.0146 / 0.0305 | 0.0181 |
| `ordinary_adapter_sim` | +0.314 [+0.042, +0.601] | +0.215 | +0.142 | 0.0469 | 0.0000 / 0.0562 | 0.0542 |
| `shuffled_trace_d` | +0.205 [-0.096, +0.498] | +0.137 | +0.091 | 0.0689 | 0.0393 / 0.0507 | 0.0967 |
| `shuffled_dir_d` | +0.174 [-0.130, +0.459] | +0.109 | +0.085 | 0.0740 | 0.0393 / 0.0543 | 0.0495 |
| `shuffled_pred_null` | -0.001 [-0.235, +0.289] | -0.000 | +0.017 | 0.0947 | 0.0481 / 0.0829 | 0.0740 |

### 1e. Calibrated Equal-Capacity Transfer -> Fresh Continuous Gold-NLL Gain (N=45)

| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |
|---|---:|---:|---:|---:|---:|---:|
| **`intertwiner_d`** | **+0.577** [+0.354, +0.750] | +0.404 | +0.502 | 0.0469 | 0.0000 / 0.0292 | 0.0244 |
| `intertwiner_d_orth` | +0.591 [+0.364, +0.757] | +0.426 | +0.507 | 0.0469 | 0.0000 / 0.0292 | 0.0193 |
| `equal_rank_cca` | +0.546 [+0.296, +0.732] | +0.382 | +0.452 | 0.0469 | 0.0244 / 0.0373 | 0.0226 |
| `equal_rank_pca` | +0.303 [-0.003, +0.590] | +0.222 | +0.313 | 0.0000 | 0.0000 / 0.0231 | 0.0216 |
| `ordinary_adapter_sim` | +0.427 [+0.120, +0.651] | +0.286 | +0.373 | 0.0723 | 0.0244 / 0.0463 | 0.0244 |
| `shuffled_trace_d` | +0.474 [+0.217, +0.681] | +0.323 | +0.396 | 0.0797 | 0.0469 / 0.0483 | 0.0242 |
| `shuffled_dir_d` | +0.553 [+0.305, +0.737] | +0.388 | +0.480 | 0.0244 | 0.0000 / 0.0138 | 0.0127 |
| `shuffled_pred_null` | -0.001 [-0.235, +0.289] | -0.000 | +0.017 | 0.0947 | 0.0481 / 0.0829 | 0.0740 |

## 2. Fresh Combination Breakdown: Symmetric Blends (`N=27`) vs Cross-Pass (`N=18`)

| Method | Fresh Blends Pass rho (ZS / Cal) | Fresh Blends NLL rho (ZS / Cal) | Fresh Cross-Pass Pass rho (ZS / Cal) | Fresh Cross-Pass NLL rho (ZS / Cal) |
|---|---:|---:|---:|---:|
| `intertwiner_d` | -0.403 / -0.362 | +0.537 / +0.689 | +0.101 / +0.178 | +0.449 / +0.472 |
| `intertwiner_d_orth` | -0.406 / -0.409 | +0.557 / +0.725 | +0.149 / +0.104 | +0.395 / +0.455 |
| `equal_rank_cca` | -0.147 / -0.352 | +0.649 / +0.599 | +0.120 / -0.042 | +0.465 / +0.463 |
| `equal_rank_pca` | -0.326 / -0.390 | +0.691 / +0.214 | +0.136 / +0.106 | +0.009 / +0.443 |
| `ordinary_adapter_sim` | -0.055 / -0.280 | +0.421 / +0.486 | +0.342 / +0.074 | +0.181 / +0.305 |
| `shuffled_trace_d` | -0.253 / -0.311 | +0.640 / +0.611 | +0.141 / +0.065 | +0.401 / +0.273 |
| `shuffled_dir_d` | -0.330 / -0.287 | +0.577 / +0.696 | +0.013 / +0.106 | +0.406 / +0.395 |
| `shuffled_pred_null` | +0.026 / +0.026 | -0.000 / -0.000 | +0.030 / +0.030 | -0.020 / -0.020 |

## 3. Paired Bootstrap & Holm-Bonferroni Contrasts (`intertwiner_d` minus Baseline on Fresh N=45)

| Contrast (`D - Baseline`) | ZS Pass `d_rho` (Holm p) | Cal Pass `d_rho` (Holm p) | ZS NLL `d_rho` (Holm p) | Cal NLL `d_rho` (Holm p) |
|---|---:|---:|---:|---:|
| `intertwiner_d_vs_equal_rank_cca` | -0.591 (0.0900) | +0.010 (1.0000) | -0.252 (1.0000) | +0.031 (1.0000) |
| `intertwiner_d_vs_equal_rank_pca` | -0.422 (0.1620) | -0.086 (1.0000) | -0.302 (0.7700) | +0.274 (0.1600) |
| `intertwiner_d_vs_ordinary_adapter_sim` | -0.603 (0.0900) | -0.025 (1.0000) | -0.135 (1.0000) | +0.150 (0.5680) |
| `intertwiner_d_vs_shuffled_dir_d` | -0.009 (0.6840) | -0.079 (1.0000) | +0.006 (1.0000) | +0.023 (1.0000) |
| `intertwiner_d_vs_shuffled_trace_d` | -0.064 (0.1620) | -0.013 (1.0000) | -0.025 (1.0000) | +0.103 (0.5680) |

## 4. Single-Adapter Effect Prediction on Held-Out Root Families (`N=9` Global, `N=36` Adapter x Family Cells)

| Method | Global ZS -> Pass Delta rho | Global ZS -> NLL Gain rho | Family Cells ZS -> Pass Delta rho | Family Cells ZS -> NLL Gain rho |
|---|---:|---:|---:|---:|
| `intertwiner_d` | +0.128 | +0.450 | -0.255 | -0.110 |
| `intertwiner_d_orth` | +0.064 | +0.483 | -0.251 | -0.076 |
| `equal_rank_cca` | +0.450 | +0.100 | +0.151 | +0.236 |
| `equal_rank_pca` | +0.294 | +0.650 | +0.250 | +0.093 |
| `ordinary_adapter_sim` | -0.009 | -0.200 | +0.110 | -0.134 |
| `shuffled_trace_d` | -0.028 | +0.433 | -0.275 | -0.118 |
| `shuffled_dir_d` | -0.073 | +0.117 | -0.273 | -0.112 |

## 5. Held-Out Intervention Fidelity (Linearized JVP Commutativity + Live Causal Perturbations)

| Operator | Held-Out JVP Rel Err | Held-Out JVP Tangent Cos | Live Causal State Cos | Live Causal State Rel Err | Live Causal Logit-Shift Cos |
|---|---:|---:|---:|---:|---:|
| `intertwiner_d` | 1.3990 | +0.0266 | +0.0142 | 1.3330 | +0.0237 |
| `intertwiner_d_orth` | 1.3917 | +0.0412 | -0.0111 | 1.5109 | +0.0056 |
| `equal_rank_cca` | 1.4129 | +0.0014 | -0.0246 | 1.3783 | +0.0205 |
| `equal_rank_pca` | 1.4131 | +0.0004 | +0.0284 | 1.4510 | +0.0181 |
| `identity` | 1.3983 | +0.0265 | +0.0232 | 1.4491 | +0.0194 |
| `shuffled_trace_d` | 1.4033 | +0.0198 | +0.0432 | 1.2953 | +0.0154 |
| `shuffled_dir_d` | 1.4171 | -0.0063 | +0.0105 | 1.2758 | +0.0082 |

## 6. Compute Accounting (`$0.00` Cloud Spend)

- **Phase 1 JVP & State Extraction (`O(M)` for `base` + 9 adapters):** `3047.02 s` (`19584` exact forward-mode JVP probes, backend `['forward_ad_exact']`, AD-vs-FD cosine `0.94871`).
- **Phase 2 Intertwiner & Baseline Fitting (CPU NumPy) + Live Causal Interventions:** `253.29 s` (CPU fit) + `120.37 s` (GPU interventions).
- **Phase 3 Calibration Mini-Arena (`calib_eval`, 22 arms):** `861.39 s`.
- **Phase 4 Held-Out Arena (`heldout_arena`, 61 arms x 36 roots):** `4813.52 s` (`541,267` tokens, peak VRAM `9795.0 MiB`, host RSS `3010.2 MiB`).
- **Total Wall Time:** `9162.34 s` | **Amortized Prediction Speedup:** JVP prediction (`3300.3 s`) vs full 51-combination arena sweep (`4813.5 s`) = **`1.46x`**.

## 7. Honest Negatives, Boundaries & Gate Audit

- **Promotion Gate DENIED (`PROMOTION_DENIED_BELOW_BASELINE`):** Failed hard checks: `beats_all_baselines_fresh_combos_nll, beats_all_baselines_fresh_combos_pass, causal_intervention_fidelity_beats_baselines`. Intertwiner `D` is NOT promoted.
- **Zero-shot total verified pass rate (fresh N=45):** `intertwiner_d` (`rho=-0.368`, top-3 mean regret `0.0648`) did NOT beat all baselines (best baseline rho: `ordinary_adapter_sim` at `+0.235`; best top-3 regret: `ordinary_adapter_sim` at `0.0648`).
- **Calibrated transfer verified pass rate (fresh N=45):** `intertwiner_d` (`rho=-0.128`, top-3 mean regret `0.0741`) did NOT beat all baselines (best baseline rho: `shuffled_pred_null` at `+0.001`; best top-3 regret: `shuffled_pred_null` at `0.0671`).
- **Zero-shot synergy over parent mean (fresh N=45):** `intertwiner_d` (`rho=-0.197`, top-3 mean regret `0.1019`) did NOT beat all baselines (best baseline rho: `ordinary_adapter_sim` at `+0.189`; best top-3 regret: `shuffled_trace_d` at `0.0370`).
- **Zero-shot continuous gold-NLL gain (fresh N=45):** `intertwiner_d` (`rho=+0.180`, top-3 mean regret `0.0543`) did NOT beat all baselines (best baseline rho: `equal_rank_pca` at `+0.482`; best top-3 regret: `equal_rank_pca` at `0.0305`).
- **Calibrated transfer gold-NLL gain (fresh N=45):** `intertwiner_d` (`rho=+0.577`, top-3 mean regret `0.0292`) did NOT beat all baselines (best baseline rho: `shuffled_dir_d` at `+0.553`; best top-3 regret: `shuffled_dir_d` at `0.0138`).
- **Causal hidden-state intervention fidelity:** `intertwiner_d` cosine `+0.0142` vs best baseline `+0.0432`.
- **Rank-16 JVP subspace capture is partial:** mean energy captured inside `Q` was `13.3%` (Pass 0), `10.8%` (Pass 1), and `5.7%` (Full 2-pass); off-subspace tangent components are ignored by compact rank-`k` `D`.
- **Mechanistic diagnosis (`intertwiner_d` tracks `shuffled_dir_d`):** `intertwiner_d` and the coordinate-rotated control `shuffled_dir_d` (`R J_2 R^T`) tracked closely across tracks (ZS pass `-0.368` vs `-0.359`; Cal NLL `+0.577` vs `+0.553`, Holm `p=1.0000`), showing that after 34 coupled nonlinear layers a single constant rank-16 `D` sits near the `sqrt(2)` held-out orthogonality floor (`rel_err=1.3990`), so calibrated NLL signal came from parent prior + rotation-invariant marginal Jacobian scale rather than true matched-trace dynamical intertwining.
- **Compute-efficiency negative:** Exact `forward_ad` JVPs cost `3047.0 s` (`O(M)`), whereas static `ordinary_adapter_sim` (`0` forward passes) and `equal_rank_cca`/`pca` (`O(M)` plain activations) achieved higher zero-shot fresh-combination correlation and lower regret at >100x lower compute.
- **Epistemic boundary:** Astra's KdV/KP bundle (`fixed/WITNESS.md`, `fixed/GAP.md`, `FixedKP.lean`) is strictly structural motivation (repeatable translation, noncollapse gain, preserved flux), NOT a theorem about neural transformers.
