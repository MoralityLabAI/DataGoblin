# SE16-NATIVE: Residual-Retention Memory, Semantic Geometry, and Truth-Aware Adaptive Depth

- **Branch**: `research/se16-residual-retention`
- **Base Commit**: `af5a6519e3453cd4f045f8c5a1ae1aa8c0af11a6` (SE15-NATIVE)
- **Resource Contract Compliance**: CPU-only, 2 threads (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`), zero paid inference, zero remote downloads, frozen Aleph weights and native Floodgates KV runtime, active pretraining/GPU queues untouched.
- **Peak RSS by Process** (all strictly `< 1,536 MiB` / `1.5 GiB` cap):
  - Cached `aleph_1b_100m` extraction (reused from SE15): **`898.01 MiB`**
  - `aleph_1b_10m_v2` semantic extraction: **`643.29 MiB`**
  - Live dynamic-batch adaptive `aleph_1b_100m` execution: **`652.46 MiB`**
  - SE16 campaign orchestrator: **`314.32 MiB`**
- **Subsystem Promotion Decisions (Decoupled)**:
  - **Durable-memory & residual-retention subsystem**: Qualified mathematically and empirically (`10/10` theorem cases, `H=65,536` finite, `100%` tamper rejection, decoupled from adaptive-depth gating).
  - **Native adaptive-depth runtime promotion**: **`HELD`** (negative live net latency savings `-15.73 s` / `-16.85 s`, `0` / `4` `< 59` accepted truth exits, `25.0%` base checkpoint accuracy).

---

## Executive Summary of Verdicts

| Stage | Core Question | Verdict | Key Quantitative Evidence (Confirmation Splits) |
| :--- | :--- | :--- | :--- |
| **A. Overwrite Gym** | Does residual retention beat SE15 radial damping on overwrites while beating exact overwrite on noisy repeats? | **CONFIRMED (With Outlier Trade-Off)** | Lowest 200-step train loss (`clipped 0.0486`, `smooth 0.0500` vs `exact 0.0558`, `Arm F 0.0577`, `SE15 radial 0.0641`). Matched-strength clean overwrite residual: `smooth 0.2207` / `clipped 0.2500` vs `Arm F 1.7307` / `SE15 radial 2.8489` (`diff = -2.6282`, `8/8` lower). Learned noisy repeated obs error: `smooth 0.8785` / `clipped 0.8506` vs `exact 1.1995` (`diff = -0.3210`, `8/8` lower). Trade-off: `SE15 radial` resists single `10×` outlier spikes better (`0.865` vs `9.76`), while retention recovers faster on the next clean write (`0.238` vs `2.485` Arm F). All 5 gates finite at `H=65,536` (`asym` overflows step `1,295`). |
| **B. Retention Theorem** | Do $\|r_{\text{post}}\|_2 \le \gamma\tau$, $\|J_{\text{key}}\|_2 \le \alpha\gamma$, $\|J\|_2 \le \alpha$ hold in real arithmetic vs finite precision? | **PROVED & VALIDATED** | `10/10` real-arithmetic cases match `torch.func.jacrev` (`<= 2.22e-16`) & FD (`<= 1.67e-7`). Key norm drift $|\delta_k| \le 10^{-6}$ preserves bounds (`0.0` excess), while $\delta_k = 0.05$ causes `+2.99` residual excess. At $\|v\|=50$, `FP64`/`FP32`/`FP16` respect $\gamma\tau=0.25$ (`0.0` excess), while **`BF16` exceeds the real bound (`0.3789`, excess `+0.1289`)** due to 7-bit mantissa truncation. |
| **C. 8 KiB Allocation** | Does workload-adaptive 8 KiB allocation improve the durable/transient frontier? | **MIXED (Beats Cache-Only, Ties 4096/4096)** | Charging header + `24 B/slot` membrane/digest metadata + `4 B/slot` auxiliary index keeps all wire budgets `<= 8,192 B` (`100%` tamper rejection). `workload_adaptive` (`0.6245` macro frontier) **beats `cache_only_8192_0`** (`0.2207`, `diff = +0.4038`, 95% CI `[+0.3983, +0.4094]`, `8W/0L`), and edges `hybrid_4096_4096` (`0.6223`, `diff = +0.0022`, CI `[-0.0020, +0.0063]`, not significant at 95%). |
| **D. Semantic Geometry** | Do train-only anisotropy transforms unlock retrieval on frozen Aleph checkpoints? | **ENTITY RETRIEVAL YES; UNSEEN CLASS NO** | On `aleph_1b_100m`, `raw_cosine` collapses (`gap 0.0059`, `AUROC 0.541`, `R@1 12.5%`), whereas train-only **`shrinkage_whitening`** jumps to **`AUROC 0.945`, `MRR 0.766`, `R@1 62.5%`, `R@3 93.8%`** (`cache-only class acc 37.5% > plastic 25.0%`). However, **unseen-instance class inference stays at chance (`12.5%`)** across all 5 transforms and both `10M`/`100M` checkpoints. No post-100M local Aleph checkpoint exists yet. |
| **E. Truth-Aware Depth** | Does live adaptive execution save real latency at `< 5%` CP95 truth risk (`>= 59` exits)? | **PROMOTION HELD** | Live dynamic-batch execution on `aleph_1b_100m` exposes intermediate coda+LM-head & streaming overhead: `fixed_r4` **`61.73 s`** vs `distilled` **`77.46 s`** (`-15.73 s`, `0` exits) and `exact_verifier` **`78.58 s`** (`-16.85 s`, `4` exits, `CP95 52.7%`). Direct symbolic solving achieves **`100%` accuracy in `0.000073 s`**. On `KC-GYM-01` (`216` held-out tasks), `exact_verifier` meets `>= 59` exits & `CP95 < 5%` (`117` exits, `0` errors, `CP95 2.53%`), but direct symbolic solving is `4.4×` faster (`0.0125 s` vs `0.0549 s`). |

---

## Preserved Negative Results & Explicit Missing-Checkpoint Accounting

1. **Missing Local Post-100M Aleph Checkpoints**: Read-only disk inventory confirmed **no post-100M (`450M`/`1150M`) Aleph safetensors checkpoint exists locally** (`aleph-next-450m-work` and `aleph-next-1150m-work` contain corpus staging only). Stage D therefore compared the two complete local frozen checkpoints head-to-head:
   - `aleph_1b_10m_v2`: `sha256: 2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8`
   - `aleph_1b_100m`: `sha256: 1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991`
2. **Preserved SE14/SE15 Negatives**: Unrestricted state-dependent scalar gates violate non-expansiveness (`1.12–1.53`); `R=4` agreement is not a valid proxy for mathematical truth on `aleph_1b_100m`; equal-budget cache-only still beats plastic on durable fact class lookup (`37.5%` vs `25.0%`).
3. **SE16 New Negative #1 (Live Coda/Streaming Penalty Overturned SE15 Cached Timing Estimate)**: In SE15, summing cached full-depth timings estimated `+2.07 s` savings for distilled halting. Measuring **actual live dynamic-batch adaptive execution** in SE16 proved a **`-15.73 s` to `-16.85 s` net slowdown** relative to `fixed_r4` (`61.73 s` vs `77.46–78.58 s`) because checking intermediate logits invokes the 3-block coda + 49,152-vocab tied projection at passes `R=1..3`, while un-halted bucket members still force streaming all 10 recurrent blocks.
4. **SE16 New Negative #2 (Entity Retrieval vs Unseen Semantic Generalization)**: Whitening unlocks strong entity-level paraphrase matching (`AUROC = 0.945–1.000`), but **unseen-instance class inference remains at chance (`6.25%–12.5%`)** on both `10M` and `100M` checkpoints.
5. **SE16 New Negative #3 (BF16 Precision Drift)**: Real-arithmetic residual guarantees do not automatically hold in `BF16` (`measured r_post = 0.3789 > 0.2500` at `||v|| = 50`).

---

## Stage B: Formal Derivation & Validation of the Residual-Retention Theorem

### Smooth & Clipped Residual-Retention Updates

For unit key $\|k\|_2 = 1$ and strictly input-only parameters $\alpha \in [0, 1]$, $\gamma \in [0, 1]$, $\tau > 0$:
$$r = v - \alpha (k^\top S), \qquad q_{\text{smooth}}(r) = \frac{\gamma \tau}{\tau + \|r\|_2} r, \qquad q_{\text{clip}}(r) = \gamma \min\!\left(1, \frac{\tau}{\|r\|_2}\right) r,$$
$$S_{\text{next}} = \alpha S + k (r - q(r))^\top.$$

### Proof (Real Arithmetic)

1. **Post-Write Remaining Residual Bound ($\|r_{\text{post}}\|_2 \le \gamma \tau$)**:
   Since $\|k\|_2^2 = 1$,
   $$k^\top S_{\text{next}} = \alpha (k^\top S) + \|k\|_2^2 (r - q(r)) = (\alpha k^\top S + r) - q(r) = v - q(r),$$
   so the remaining residual $r_{\text{post}} = v - k^\top S_{\text{next}}$ equals $q(r)$ identically. Therefore:
   - Smooth: $\|r_{\text{post}}\|_2 = \frac{\gamma \tau \|r\|_2}{\tau + \|r\|_2} < \gamma \tau$ for all finite $r \in \mathbb{R}^m$ (with $r_{\text{post}} = 0$ at $r = 0$ and $\lim_{\|r\|_2 \to \infty} \|r_{\text{post}}\|_2 = \gamma \tau$).
   - Clipped: $\|r_{\text{post}}\|_2 = \gamma \min(\|r\|_2, \tau) \le \gamma \tau$ (tight for $\|r\|_2 \ge \tau$).

2. **Complete Fixed-Input ($\le \alpha$) and Key-Aligned ($\le \alpha\gamma$) Jacobian Bounds**:
   Decompose any perturbation $\delta S = P_\perp \delta S + k (\delta x)^\top$ where $P_\perp = I_d - k k^\top$ and $\delta x = (\delta S)^\top k \in \mathbb{R}^m$, so $\|\delta S\|_F^2 = \|P_\perp \delta S\|_F^2 + \|\delta x\|_2^2$. Since $\delta r = -\alpha \delta x$:
   $$\delta S_{\text{next}} = \alpha P_\perp \delta S + \alpha k (\delta x)^\top + k (\delta r - J_q(r)\delta r)^\top = \alpha P_\perp \delta S + \alpha k \big(J_q(r) \delta x\big)^\top.$$
   For smooth retention, $q_{\text{smooth}}$ is Fréchet differentiable at $r = 0$ with $J_q(0) = \gamma I_m$ (as $\|q(h) - \gamma h\|_2 / \|h\|_2 = \frac{\gamma \|h\|_2}{\tau + \|h\|_2} \to 0$). For $r \ne 0$ with $\hat{r} = r / \|r\|_2$:
   $$J_q(r) = \nu_{\text{tan}} I_m + (\nu_{\text{rad}} - \nu_{\text{tan}})\hat{r}\hat{r}^\top, \qquad \nu_{\text{tan}} = \frac{\gamma \tau}{\tau + \|r\|_2}, \qquad \nu_{\text{rad}} = \frac{\gamma \tau^2}{(\tau + \|r\|_2)^2}.$$
   Since $\gamma \in [0, 1]$ and $\tau > 0$, $0 < \nu_{\text{rad}} \le \nu_{\text{tan}} \le \gamma \le 1$. Thus:
   - **Key-aligned bound**: $\|\partial(k^\top S_{\text{next}})/\partial(k^\top S)\|_2 = \|\alpha J_q(r)\|_2 = \alpha \nu_{\text{tan}} \le \alpha \gamma$.
   - **Complete bound**: By Frobenius orthogonality,
     $$\left\|\frac{\partial S_{\text{next}}}{\partial S}\right\|_2 = \begin{cases} \alpha & d > 1, \\ \alpha \nu_{\text{tan}} \le \alpha \gamma & d = 1 \end{cases} \implies \left\|\frac{\partial S_{\text{next}}}{\partial S}\right\|_2 \le \alpha \le 1.$$
   For clipped retention, $\nu_{\text{rad}} = \nu_{\text{tan}} = \gamma$ for $\|r\|_2 < \tau$ and $\nu_{\text{rad}} = 0$, $\nu_{\text{tan}} = \gamma\tau/\|r\|_2 < \gamma$ for $\|r\|_2 > \tau$, giving the identical bounds $\le \alpha\gamma$ and $\le \alpha$ everywhere (including the Clarke generalized Jacobian at $\|r\|_2 = \tau$).

### Exact Validation (`jacrev` / FD), Key-Tolerance Drift & Quantized Precision Measurements

| Exact Validation Case | $d$ | $\|r_{\text{post}}\|_2$ / $\gamma\tau$ | $\|J_{\text{key}}\|_2$ / $\alpha\gamma$ | $\|J_{\text{full}}\|_2$ / $\alpha$ | Diff vs `jacrev` | Diff vs FD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `smooth_generic_d6_m4` | `6` | `0.2410` / `0.30` | `0.1121` / `0.57` | `0.9500` / `0.95` | `1.11e-16` | `1.66e-09` |
| `smooth_zero_residual` | `5` | `0.0000` / `0.35` | `0.7000` / `0.70` | `1.0000` / `1.00` | `2.78e-17` | `1.29e-08` |
| `smooth_tiny_residual_1e-6` | `5` | `7.0e-7` / `0.35` | `0.7000` / `0.70` | `1.0000` / `1.00` | `1.11e-16` | `1.67e-07` |
| `smooth_large_residual_1e3` | `5` | `0.3998` / `0.40` | `0.0004` / `0.80` | `1.0000` / `1.00` | `1.11e-16` | `6.71e-09` |
| `smooth_extreme_residual_1e6` | `5` | `0.4000` / `0.40` | `4.0e-7` / `0.80` | `1.0000` / `1.00` | `2.22e-16` | `4.99e-08` |
| `smooth_scalar_key_d1` | `1` | `0.2401` / `0.30` | `0.1078` / `0.54` | **`0.1078`** / `0.90` | `4.16e-17` | `1.26e-09` |
| `clipped_inside_ball` | `5` | `0.3000` / `1.20` | `0.5700` / `0.57` | `0.9500` / `0.95` | `2.78e-17` | `2.18e-09` |
| `clipped_outside_ball` | `5` | `0.1500` / `0.15` | `0.0001` / `0.57` | `0.9500` / `0.95` | `1.11e-16` | `5.90e-09` |
| `clipped_scalar_key_d1` | `1` | `0.2500` / `0.25` | `0.0002` / `0.45` | **`0.0002`** / `0.90` | `1.44e-16` | `5.09e-09` |

- **Normalized-Key Tolerance ($\|k\|_2 = 1 + \delta_k$, $\|v\| \approx 20$, $\gamma\tau = 0.25$)**: $|\delta_k| \le 10^{-6}$ gives `0.0` excess; $\delta_k = -10^{-3}$ gives `+0.0644` excess; $\delta_k = +0.01$ gives `+0.1872`; $\delta_k = +0.05$ gives `+2.9919` excess and raises key-aligned gain from `0.0072` to `0.1024`. Strict key normalization (`tol <= 1e-5`) is essential for the $\gamma\tau$ residual bound.
- **Floating-Point & Quantized Execution ($\|v\| = 50$, real bound $\gamma\tau = 0.25$)**:
  - `float64`: `0.2481` (excess `0.0`, state err `1.3e-6`)
  - `float32`: `0.2481` (excess `0.0`, state err `3.3e-6`)
  - `float16`: `0.2326` (excess `0.0`, state err `0.0243`)
  - **`bfloat16`**: **`0.3789` (excess `+0.1289` above real bound, state err `0.2950`)**
  - `int8_state_quantized`: `0.2453` (excess `0.0`, state err `0.6170`)

---

## Stage A: Stable Overwrite Gym (`n=8` Separately Stewarded Confirmation Roots)

Confirmation seeds frozen locally before tuning (`commitment_sha256: 414cc7828494cc8a76be60cb982e8cc5f4be0da370172919537ddc45aa9acf83`).

### Confirmation Results: Learned 200-Step AdamW vs Matched-Strength Control ($\alpha=0.99, \eta_{\text{eff}}=0.50$)

| Gate | Mode | Train Loss | Clean OW `r_post` | Spike Err (`10×`) | Recovery Err | Noisy Obs Err | Coll New/Old Cos | Orth Ret Cos | Regime Recall | Max `‖J‖₂` / `‖J_key‖₂` | State Energy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `se15_radial_damping` | Learned | `0.0641` | `1.2709` | `4.511` | `1.6816` | `0.8122` | `0.980 / 0.538` | `1.000` | `84.4%` | `0.930 / 0.708` | `9.60` |
| `constant_arm_f` | Learned | `0.0577` | `0.8309` | `7.641` | `1.7184` | `0.8890` | `0.985 / 0.522` | `1.000` | `87.5%` | `0.956 / 0.240` | `15.87` |
| **`smooth_residual_retention`** | Learned | `0.0500` | **`0.5052`** | `9.424` | **`0.5726`** | `0.8785` | `0.974 / 0.552` | `1.000` | `85.9%` | `0.977 / 0.481` | `24.12` |
| **`clipped_residual_retention`** | Learned | **`0.0486`** | **`0.4509`** | `9.550` | **`0.4509`** | `0.8506` | `0.957 / 0.581` | `1.000` | `85.9%` | `0.976 / 0.632` | `24.33` |
| `exact_key_overwrite` | Learned | `0.0558` | `0.0000` | `10.000` | `0.0000` | **`1.1995`** | `1.000 / 0.397` | `1.000` | `85.9%` | `0.978 / 0.000` | `35.88` |
| `se15_radial_damping` | Matched | `—` | `2.8489` | **`0.865`** | `0.6340` | **`0.4748`** | `0.865 / 0.739` | `1.000` | `62.5%` | `0.990 / 0.986` | `3.06` |
| `constant_arm_f` | Matched | `—` | `1.7307` | `5.019` | `2.4848` | `0.6079` | `0.936 / 0.649` | `1.000` | `84.4%` | `0.990 / 0.495` | `15.65` |
| **`smooth_residual_retention`** | Matched | `—` | **`0.2207`** | `9.762` | **`0.2377`** | `1.0483` | `0.994 / 0.477` | `1.000` | `84.4%` | `0.990 / 0.299` | `42.04` |
| **`clipped_residual_retention`** | Matched | `—` | **`0.2500`** | `9.750` | **`0.2500`** | `1.0045` | `0.986 / 0.506` | `1.000` | `84.4%` | `0.990 / 0.495` | `40.53` |
| `exact_key_overwrite` | Matched | `—` | `0.0000` | `10.000` | `0.0000` | `1.1995` | `1.000 / 0.401` | `1.000` | `81.3%` | `0.990 / 0.000` | `49.48` |

- **Paired Confirmation CIs**: `smooth_residual_retention` vs `se15_radial_damping` on clean overwrite `r_post`: `-0.7657` `[-0.7983, -0.7336]` (learned), `-2.6282` `[-2.6282, -2.6282]` (matched). `smooth_residual_retention` vs `exact_key_overwrite` on noisy repeated obs error: `-0.3210` `[-0.3666, -0.2637]` (learned), `-0.1512` `[-0.1706, -0.1264]` (matched).
- **`H=65,536` Erase-Only FP32 Stress**: All 5 gates 100% finite (`warm=7.6095 -> final=7.2672`); `asym_erase_reference` overflows FP32 at step `1,295` (`max=2.37e32`).

---

## Stage C: 8 KiB Memory Allocation Gym

Every allocation charges the `32 B` header, `24 B/slot` membrane/digest metadata, and `4 B/slot` auxiliary index inside the `8,192 B` wire budget; `4/4` (`100%`) tampered/unauthorized promotions were rejected by `ResearchMembrane.apply()`.

| Policy (Durable / Plastic) | Durable Slots | Plastic Dim | Aux Index Charged | Total Wire Bytes | Python Heap (`tracemalloc`) | Macro Durable Recall | Macro Transient Recall | Macro Combined Frontier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `plastic_only_0_8192` | `0` | `128` | `0 B` | `8,192 B` | `8,912 B` | `19.05%` | `100.00%` | `0.5953` |
| `hybrid_2048_6144` | `18` | `96` | `72 B` | `8,120 B` | `93,553 B` | `22.21%` | `100.00%` | `0.6110` |
| `hybrid_4096_4096` | `37` | `64` | `148 B` | `8,124 B` | `116,550 B` | `24.47%` | `100.00%` | `0.6223` |
| `hybrid_6144_2048` | `56` | `32` | `224 B` | `8,128 B` | `158,565 B` | `21.80%` | `99.48%` | `0.6064` |
| `cache_only_8192_0` | `75` | `0` | `300 B` | `8,132 B` | `202,140 B` | `10.81%` | `33.33%` | `0.2207` |
| **`workload_adaptive`** (`+16 B` ctrl) | adaptive | adaptive | adaptive | `<= 8,192 B` | dynamic | **`24.90%`** | **`100.00%`** | **`0.6245`** |

- **Paired Confirmation CIs**: `workload_adaptive` vs `cache_only_8192_0`: **`+0.4038`** `[+0.3983, +0.4094]` (`8W/0T/0L`). `workload_adaptive` vs `hybrid_4096_4096`: `+0.0022` `[-0.0020, +0.0063]` (`5W/1T/2L`, not statistically significant over fixed `4096/4096`, though `workload_adaptive` improves durable recall `+59%` relative on `N72_T128`: `10.76%` vs `6.77%`).

---

## Stage D: Semantic Geometry (`aleph_1b_100m` vs `aleph_1b_10m_v2` & Controls)

All 5 transforms were fitted strictly on the 16-pair training split and tuned on 16 calibration pairs before evaluating on 16 held-out confirmation pairs (`8` classes, `12.5%` chance).

| Checkpoint / Control | Geometry Transform | Match / Mismatch Cos (Gap) | Pair AUROC | Entity MRR | Entity `R@1` / `R@3` | Cache-Only Class Acc | Plastic Class Acc | Unseen-Instance Class Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`aleph_1b_100m`** | `raw_cosine` | `0.660 / 0.654` (`+0.006`) | `0.541` | `0.288` | `12.5% / 31.3%` | `12.5%` | `12.5%` | `12.5%` |
| **`aleph_1b_100m`** | `train_mean_centering` | `-0.435 / -0.461` (`+0.026`) | `0.571` | `0.289` | `12.5% / 25.0%` | `18.8%` | `12.5%` | `6.3%` |
| **`aleph_1b_100m`** | `pca_remove_dominant` (`k=4`) | `0.164 / -0.022` (`+0.187`) | `0.867` | `0.637` | `43.8% / 81.3%` | `18.8%` | `18.8%` | `12.5%` |
| **`aleph_1b_100m`** | **`shrinkage_whitening`** ($\lambda=0.05$) | `0.177 / -0.002` (`+0.179`) | **`0.945`** | **`0.766`** | **`62.5% / 93.8%`** | **`37.5%`** | `25.0%` | `12.5%` |
| **`aleph_1b_100m`** | `supervised_contrastive` | `-0.008 / -0.349` (`+0.341`) | `0.885` | `0.504` | `25.0% / 68.8%` | `25.0%` | `18.8%` | `12.5%` |
| **`aleph_1b_10m_v2`** | `raw_cosine` | `0.393 / 0.405` (`-0.013`) | `0.490` | `0.218` | `6.3% / 25.0%` | `12.5%` | `12.5%` | `6.3%` |
| **`aleph_1b_10m_v2`** | **`shrinkage_whitening`** ($\lambda=0.05$) | `0.238 / 0.003` (`+0.236`) | **`1.000`** | **`1.000`** | **`100.0% / 100.0%`** | `25.0%` | `12.5%` | `6.3%` |
| **`aleph_1b_10m_v2`** | `supervised_contrastive` | `-0.236 / -0.563` (`+0.328`) | `0.944` | `0.815` | `68.8% / 93.8%` | `68.8%` | `31.3%` | `6.3%` |
| Train-only synthetic | `pca_remove_dominant` (`k=2`) | `0.331 / 0.005` (`+0.326`) | `0.967` | `0.922` | `87.5% / 93.8%` | `68.8%` | `37.5%` | `25.0%` |
| Random orthogonal | `raw_cosine` | `0.351 / 0.004` (`+0.348`) | `0.983` | `0.969` | `93.8% / 100.0%` | `87.5%` | `56.3%` | `0.0%` |

**Key Geometric Insight**: Removing dominant anisotropic directions via train-only `shrinkage_whitening` transforms entity paraphrase retrieval from near-random (`AUROC 0.49–0.54`, `R@1 6.3–12.5%`) to strong retrieval (`AUROC 0.945–1.000`, `R@1 62.5–100.0%`). However, `unseen_instance_class_acc` stays at chance (`6.3–12.5%`) on both `10M` and `100M` checkpoints — proving the retrieval gain comes from de-anisotropizing lexical/entity identity rather than abstract semantic generalization. Equal-budget cache-only outperforms plastic across every transform.

---

## Stage E: Truth-Aware Adaptive Depth (Live Dynamic-Batch Execution & Symbolic Baseline)

### Track 1: Live Dynamic-Batch Execution on Frozen `aleph_1b_100m` (`n=32` Confirmation Arithmetic Tasks)

Stopping classifiers were trained strictly on **independent arithmetic ground truth** (`y_truth`) and thresholds were frozen on 32 calibration tasks (`th = 0.35`). Halted items were physically evicted from the active batch tensor between passes.

| Controller | Execution Mode | Task Exact Accuracy | Agreement w/ `R=4` | Accepted Exits (`>=59`?) | Truth Error (`CP95 Upper`) | Mean Passes | Live End-to-End Wall | Net Savings vs `R=4` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`direct_symbolic_solver`** | Live symbolic | **`100.00%`** | `—` | `32` (`100%`) | `0.00%` (`8.94%`) | `0.00` | **`0.000073 s`** | **`+61.73 s`** |
| `fixed_r2` | Live batched | `9.38%` | `34.38%` | `32` (`100%`) | `90.62%` (`97.40%`) | `2.00` | `38.04 s` | `+23.69 s` |
| `fixed_r4` | Live batched | `25.00%` | `100.00%` | `0` (`0%`) | `—` | `4.00` | **`61.73 s`** | `0.00 s` |
| `residual_only` (`th=0.35`) | Live dynamic | `25.00%` | `100.00%` | `0` (No) | `—` | `4.00` | `74.61 s` | **`-12.88 s`** |
| `distilled_stability_aware` (`th=0.35`) | Live dynamic | `25.00%` | `100.00%` | `0` (No) | `—` | `4.00` | `77.46 s` | **`-15.73 s`** |
| `exact_verifier_gated` | Live dynamic | `28.12%` | `96.88%` | `4` (No) | `0.00%` (`52.71%`) | `3.72` | `78.58 s` | **`-16.85 s`** |

### Track 2: `KC-GYM-01` (`216` Held-Out Test+Challenge Tasks Across All 3 Families)

| Controller | Exact Accuracy | Accepted Certified Exits (`>=59`?) | Errors Given Exit | `CP95 Upper` (`<5%`?) | Mean Passes | Live Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`direct_symbolic_solver`** | **`100.0%`** | `117` | `0` | `2.53%` | `1.00` | **`0.01252 s`** |
| `fixed_full_budget_r8` | `100.0%` | `—` | `—` | `—` | `8.00` | `0.10009 s` |
| `exact_verifier_gated` | `100.0%` | **`117`** (Yes) | **`0`** | **`2.53%`** (Yes) | `4.21` | `0.05486 s` |

- **Promotion Decision**: **`HELD`** (`native_adaptive_depth_promoted = false`, `durable_memory_subsystem_decoupled = true`). Training against independent truth stopped the distilled controller from emitting high-error exits, exposing two genuine engineering blockers: (1) `aleph_1b_100m` is too weak on arithmetic (`25%` at `R=4`) to produce `>= 59` truth-verified exits, and (2) intermediate coda + 49,152-vocab projections add `~16 s` of live overhead on CPU zero-mmap execution. Where an exact symbolic verifier can compute the answer directly, direct symbolic solving dominates adaptive neural looping by `4.4×` (`KC-GYM-01`) to `845,000×` (arithmetic).

---

## Reproducibility Commands

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se16_native/extract_se16_aleph10m.py \
  --checkpoint <local_aleph_1b_10m_v2_safetensors> \
  --tokenizer <local_smollm2_tokenizer_json> \
  --out-npz <local_scratch>/se16_aleph10m_sem_cache.npz \
  --out-meta <local_scratch>/se16_aleph10m_sem_meta.json --threads 2

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se16_native/run_se16_live_adaptive.py \
  --checkpoint <local_aleph_1b_100m_safetensors> \
  --tokenizer <local_smollm2_tokenizer_json> \
  --cache-npz <local_scratch>/se15_aleph100m_cache_v2.npz \
  --out-json <local_scratch>/se16_live_adaptive_aleph.json --threads 2

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se16_native/run_se16_campaign.py \
  --out-dir experiments/se16_native \
  --cache-100m-npz <local_scratch>/se15_aleph100m_cache_v2.npz \
  --meta-100m-json <local_scratch>/se15_aleph100m_meta_v2.json \
  --cache-10m-npz <local_scratch>/se16_aleph10m_sem_cache.npz \
  --meta-10m-json <local_scratch>/se16_aleph10m_sem_meta.json \
  --live-adaptive-json <local_scratch>/se16_live_adaptive_aleph.json \
  --confirm-seeds-file <local_se16_custody_seeds_json> \
  --threads 2 --train-steps 200

python experiments/se16_native/audit_se16_receipts.py \
  --dir experiments/se16_native \
  --confirm-seeds-file <local_se16_custody_seeds_json>

ruff check .
pytest research/agent_authority/test_generate.py tests/test_stable_erase.py \
  tests/test_se13_native.py tests/test_se14_native.py tests/test_se15_native.py tests/test_se16_native.py -v
```
