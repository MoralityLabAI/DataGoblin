# DG-BET-SCALE-01 — Multidimensional Scaling Laws for Recurrent Pretraining

**Status:** Complete CPU-only empirical synthesis, statistical cross-validation, and preregistered tournament design (`0` paid compute launched).  
**Primary Question:** Can we predict unseen generalization, training efficiency, and post-SFT retention better with a **multidimensional scaling surface** than with a conventional 1D compute curve $L(C)$ or 2D parameter/token curve $L(N, D)$ alone?

---

## Executive Verdict

**Yes — selectively, on strictly identified axes, with documented boundaries and banked negative results.**  
Evaluating unseen out-of-sample performance across **three empirical panels** while rigorously eliminating checkpoint autocorrelation and sibling-model pseudo-replication yields four core findings:

1. **Physical Capacity vs. Active Compute ($N_{\text{phys}}$ vs. $N_{\text{act}}$) Breaks 1D Compute Curves Across Open Base Models (`Panel A`, 28 models / 18 independent families):**
   - Conventional Chinchilla $(N_{\text{act}}, D)$ and 1D proxy compute $6 N_{\text{act}} D$ perform poorly out-of-sample across sparse MoE + dense base models (Leave-One-Family-Out CV $R^2 = -0.011$ on `UncheatableEval All`, $-0.216$ on `Code`, $-0.145$ on `Internal Code 16K`).
   - Incorporating physical parameter capacity $N_{\text{phys}}$ (`M1b(N_phys, D)` or `M2(N_phys, N_act, D)`) cuts LOFO-CV MSE by **+48.2% to +54.9%** on `UncheatableEval All` ($p_{\text{boot}} = 0.010$, 12/18 independent families) and by **+64.7% to +79.5%** across all four benchmarks on the strict non-imputed cohort ($n = 16$ models with published/approximate token counts; $p_{\text{boot}} \in [0.0012, 0.0258]$).
   - **Banked nuance:** Adding $N_{\text{act}}$ *on top of* $(N_{\text{phys}}, D)$ does **not** beat `M1b(N_phys, D)` out-of-sample across the full 28-model panel (`-14.7%` rel. MSE, $p = 0.899$). Generalization scales predominantly with stored capacity $N_{\text{phys}}$, while training FLOPs scale with $N_{\text{act}}$ — explaining why sparse MoEs dominate `loss vs. 6*N_act*D` plots.
2. **Recurrent Executed Depth ($L_{\text{exec}} > L_{\text{phys}}$) Breaks Even the $(N_{\text{phys}}, N_{\text{act}}, D)$ Surface (`Panel A OOD` + `BabyGoblin 100M`):**
   - Trained strictly on all 27 non-looped models, `M2(N_phys, N_act, D)` mispredicts the sole looped Transformer in Prime's benchmark — **Inkling 2 Mini** ($N_{\text{phys}} = 26.4\text{B}, N_{\text{act}} = 5.4\text{B}$) — by **$-2.13\text{ SD}$ (`All`), $-4.47\text{ SD}$ (`Code`), $-2.09\text{ SD}$ (`Papers`), and $-2.68\text{ SD}$ (`Internal Code 16K`)**, directly validating Prime Intellect's caveat that $6 N_{\text{act}} D$ omits loop multiplicity, pruning, and distillation.
   - At fixed $(N_{\text{phys}} = 1.00\text{B}, L_{\text{exec}} = 24, D = 100\text{M})$, reordering only the Loop Schedule Algebra (LSA) schedule (`Direct` $P_1(A_5B_5)^2Y_2D_1$ vs. `A2` $P_1A_5^2B_5^2Y_2D_1$) leaves raw `dev_panel` nearly tied (`-0.0046 nats/tok`) and favors Direct on raw GB-V5 (`17/15`), yet flips cleanly to a **40/40 GB-V5 post-SFT likelihood sweep** (`-0.040 to -0.043 nats/B`, 36% larger SFT drop, `2.5–4×` fewer degenerate loops) — though behavioral task success remains floor-saturated (`0/40` vs. `0/40`, single-seed screen).
3. **Domain-Aligned Corpus Quality & LR/Merge Geometry Break 1D Token Scaling at Fixed $(N_{\text{phys}}, L_{\text{exec}})$ (`Panel B` & `Panel C`):**
   - On **INTELLECT-5-mini** (`82` raw + `76` EMA checkpoints, $0.07\text{T} \to 5.5\text{T}$), residual autocorrelation collapses naive $n = 82$ to **$N_{\text{eff}} = 16.0$ (`All`) and $4.0$ (`Code`)** (`5.1×–20.5×` pseudo-replication if treated i.i.d.). A pure power law fitted on $D \leq 3.0\text{T}$ predicts the unseen constant-LR phase ($3.0\text{T}–4.4\text{T}$) to **`0.00025 nats/B` RMSE**, then misses the $4.4\text{T} \to 5.5\text{T}$ LR-decay phase by `35×` (`0.00867 nats/B` RMSE, `-0.0138 nats/B` bonus, $\Delta\mathrm{BIC}_{N_{\text{eff}}} = -34.98$), while the raw-minus-EMA stability gap collapses `45%` (`0.00986 -> 0.00543 nats/B`).
   - On **Aleph-A-1B** (`s32..s104`, fixed $N_{\text{phys}}=1\text{B}, L_{\text{exec}}=24$), adding corpus-quality and LR/merge descriptors (`S3`) cuts block-clustered Leave-One-Block-Out CV MSE by **+87.3%** on `research_taste_gold` ($p < 0.0002$, 18/22 blocks; prospective `s85..s101` RMSE `0.0660 -> 0.0432`) and **+39.4%** on `teichai_frontier_gold` ($p = 0.0278$, 15/22 blocks), confirmed by the prospective A/B/A negative control (`s82->s91`: `+97.3 mnats` regression at `0%` personal sieve; `s91->s92` re-entry: `-43.3 mnats` in 1 shard).
   - **Banked negative:** On `open_swe_resolved`, the same descriptors **fail** to beat `log(D)` (`-12.5%` rel. MSE, $p = 0.894$), and unregularized first-difference mixture regression fails on `delta_overall` (`-16.2%`, $p = 0.806$) — proving corpus-quality descriptors are **domain-aligned vectors, not a universal scalar multiplier**.
4. **Functional Observables vs. Ordinary Diagnostics & SLT Status:**
   - Pre-SFT **BPD Stage A cross-visit gradient cosine** (`0.678` vs. `0.475`) and **Floodgates paired-token cosine** (`0.906` vs. `0.811`) predicted BabyGoblin's post-SFT plasticity flip when raw GB-V5 NLL pointed the wrong way, and **delayed full-continuation BPD control variates** reduced initial RL gradient variance by `94.6%` (`0.1164 -> 0.0063`, `BPD-LOOP-RL-03R`).
   - Conversely, four BPD/TGR geometric candidates are **banked negatives**: `CURV-01` escort curvature (`5.81e-6 nats`), `TGR-HYBRID-MUON-01` Fisher/quantum polar hybrid (lost to plain polar Muon), `TGR-FOURIER-LOOP-01` Lipschitz guard (`0%` terminal coverage vs. `48.95%` ordinary margin skip), and static pre-AdamW BPD loss weighting (cancelled to `10^-4..10^-3 nats` inside AdamW's $\sqrt{v_t}$).
   - **SLT / Local Learning Coefficient ($\hat{\lambda}$)** is treated strictly as an **untested hypothesis (`H-SLT-RECURRENT-01`)**, not an established scaling law, with an explicit preregistered falsifier.

---

## 1. Mathematical Formulation of the Multidimensional Scaling Surface

### 1.1 Why Conventional $(N, D)$ Curves Fail Under Sparsity and Recurrence

Standard Kaplan / Chinchilla scaling collapses architecture and compute into a 2D separable power law:
$$L(N, D) = E + A N^{-\alpha} + B D^{-\beta}, \qquad C_{\text{proj}} = 6 N D.$$

This representation breaks down along **six orthogonal physical and statistical axes** relevant to sparse MoE and recurrent/weight-shared pretraining:

1. **Capacity–Compute Decoupling ($N_{\text{phys}}, N_{\text{act}}, C_{\text{tok}}$):**
   - For a **sparse MoE** with total physical parameters $N_{\text{phys}}$ and routed active parameters $N_{\text{act}} < N_{\text{phys}}$, define the sparsity ratio $S_{\text{MoE}} = N_{\text{phys}} / N_{\text{act}} > 1$. Standard proxy compute $C_{\text{proj}} = 6 N_{\text{act}} D$ tracks FLOPs/token, while stored representational capacity tracks $N_{\text{phys}}$.
   - For a **weight-shared recurrent Transformer** with $L_{\text{phys}}$ unique physical blocks executed $L_{\text{exec}} > L_{\text{phys}}$ times per token under a Loop Schedule Algebra (LSA) word $w$, define the depth recurrence multiplier $R_{\text{depth}} = L_{\text{exec}} / L_{\text{phys}}$. Separating tied embeddings $N_{\text{emb}}$ from physical block weights $N_{\text{blk}} = N_{\text{phys}} - N_{\text{emb}}$, the **effective executed parameter count** per token is:
     $$N_{\text{exec}} = N_{\text{emb}} + R_{\text{depth}} \cdot N_{\text{blk}}, \qquad C_{\text{exec}} \approx 6 \left(R_{\text{depth}} N_{\text{blk}}\right) D + C_{\text{attn}}(T_{\text{ctx}}, L_{\text{exec}}, D).$$
   - For **Aleph-A-1B** ($N_{\text{phys}} = 999{,}352{,}320$, $N_{\text{emb}} = 49{,}152 \times 2{,}048 = 100{,}663{,}296$, $L_{\text{phys}} = 14$, $L_{\text{exec}} = 24$), $R_{\text{depth}} = 24/14 = 1.7143$, giving $N_{\text{blk,exec}} = 1.5406\text{B}$ and $N_{\text{exec}} = 1.6413\text{B}$ (**$1.642\times$** naive $N_{\text{phys}}$). Treating a looped model as $6 N_{\text{phys}} D$ understates its non-embedding matrix FLOPs by $1.54\times$ (and omits quadratic attention growth across $L_{\text{exec}}$ visits at long context $T_{\text{ctx}}$).
   - **Measured vs. Projected Compute Invariant:** Hardware wall time $C_{\text{meas}}$ (H100-hours, TPU-v5e-1 CU/shard, goodput) differs systematically from $C_{\text{proj}}$ due to routing imbalance, communication overhead, activation rematerialization, and optimizer dispatch count (e.g., DataGoblin's `DG-TPU-MUON-03..05` reduced TPU cost `21.89 -> 16.44 CU/shard` at **zero change** to $C_{\text{proj}}$). Every index row therefore separates `projected_proxy_flops` from `measured_compute`.

2. **Generalized Low-Dimensional Scaling Surface:**
   To evaluate out-of-sample generalization without over-parameterization on finite panels, we test nested log-space tangent surfaces and bounded additive power-law surfaces:
   $$\log L_k(\mathbf{z}) = \beta_0 + \beta_a \log N_{\text{act}} + \beta_s \log\!\left(\frac{N_{\text{phys}}}{N_{\text{act}}}\right) + \beta_r \log\!\left(\frac{L_{\text{exec}}}{L_{\text{phys}}}\right) + \beta_d \log D_{\text{eff}} + \boldsymbol{\beta}_q^\top \mathbf{q}_k + \boldsymbol{\beta}_{\text{opt}}^\top \mathbf{u}_{\text{opt}},$$
   and the Chinchilla-generalized sparse surface:
   $$L(N_{\text{phys}}, N_{\text{act}}, D) = E + A\, N_{\text{act}}^{-\alpha} \left(\frac{N_{\text{phys}}}{N_{\text{act}}}\right)^{-\gamma} + B\, D^{-\beta}.$$
   Notice that $\beta_a \log N_{\text{act}} + \beta_s \log(N_{\text{phys}} / N_{\text{act}}) = (\beta_a - \beta_s)\log N_{\text{act}} + \beta_s \log N_{\text{phys}}$. Thus testing $\beta_s = 0$ isolates whether $N_{\text{phys}}$ adds predictive power beyond $(N_{\text{act}}, D)$, while testing $\beta_a = \beta_s$ isolates whether $N_{\text{act}}$ adds predictive power beyond $(N_{\text{phys}}, D)$.

3. **Unit Normalization Invariant (Strict Byte-Equivalence):**
   All cross-tokenizer perplexity comparisons are normalized to **nats per UTF-8 byte**:
   $$L_{\text{nats/byte}} = L_{\text{bpb}} \cdot \ln 2 \approx 0.69314718 \cdot L_{\text{bpb}}, \qquad L_{\text{nats/byte}} = \frac{L_{\text{nats/tok}}}{\bar{b}_{\text{tok}}},$$
   where $\bar{b}_{\text{tok}} = \text{total scored UTF-8 bytes} / \text{total scored labels}$ is required to be **empirically measured on the exact eval split**. Where $\bar{b}_{\text{tok}}$ is verified (`Prime` native `bpb`; `BabyGoblin dev_panel` = $3{,}841{,}735 / 1{,}003{,}191 = 3.829515\text{ B/tok}$; `GB-V5 pub32` = $121{,}093 / 36{,}018 = 3.362013\text{ B/tok}$), exact `nats/byte` is recorded. Where exact UTF-8 byte counts are absent on disk (`Aleph-A-1B dev_panel_gold`), `loss_nats_per_byte` is strictly `null` (`nats/token` only) — never fabricated.

4. **Anti-Pseudo-Replication Estimator ($N_{\text{eff}}$ and Cluster-Bootstrapped CV):**
   - **Across models (`Panel A`):** Sibling models from the same lab/family share corpora, tokenizers, and recipes. We partition the 28 Prime models into **18 independent model families** and perform strict **Leave-One-Family-Out CV (LOFO-CV)**, computing uncertainty via $B = 5{,}000$ **family-cluster paired bootstraps** on $\Delta \mathrm{MSE}_g = \mathrm{MSE}_{g,\text{base}} - \mathrm{MSE}_{g,\text{cand}}$ and two-sided family-level Wilcoxon tests.
   - **Within a training run (`Panels B & C`):** Adjacent checkpoints share almost all weights and cumulative tokens. For residual series $\{r_t\}_{t=1}^n$ with lag-1 autocorrelation $\hat{\rho}_1$, the Bartlett AR(1) effective sample size is:
     $$N_{\text{eff}} = \mathrm{clip}\!\left(n \cdot \frac{1 - \hat{\rho}_1}{1 + \hat{\rho}_1},\; 1,\; n\right), \qquad \mathrm{BIC}_{N_{\text{eff}}} = N_{\text{eff}} \ln(\mathrm{RSS}/n) + k \ln N_{\text{eff}}.$$
     On `Panel C`, we additionally apply **Leave-One-Block-Out CV (LOBO-CV)** over 22 DiLoCo rounds/serial blocks, **prospective temporal holdout** (`train <= s82 -> predict s85..s101`), and **first-differencing** ($\Delta L_t = L_t - L_{t-1}$) to eliminate level autocorrelation completely.

---

## 2. Extracted Prime Intellect `INTELLECT-5-mini` Data & Cross-Program Comparison

### 2.1 Prime `INTELLECT-5-mini` Published Facts vs. Explicit Unknowns

Source: [Prime Intellect Pretraining Blog (Dec 22, 2026)](https://www.primeintellect.ai/pretraining), verbatim snapshot pinned in [`Bet/dg_bet_scale_01/data/raw/prime_intellect5_snapshot.json`](dg_bet_scale_01/data/raw/prime_intellect5_snapshot.json).

- **Published & Measured:** `INTELLECT-5-mini` = `87B` total / `3.6B` active MoE parameters ($24.17\times$ sparsity), `5.5T` training tokens ($\text{TPP} = 1{,}528$ tok/active param), trained in `5.5 days` on `1,024 × H100` (`135,168` gross H100-hours; **`91.6%` goodput** = `123,813.9` effective H100-h), proxy FLOPs $6 N_{\text{act}} D = 1.188 \times 10^{23}$ (`1.19e23` published), LR decay interval `4.4T → 5.5T` tokens (`1.1T` decay tail), evaluated at `16K` context on `5,525 / 7,500` conservatively decontaminated `UncheatableEval` documents (`7` tabs) + Prime's `Internal Code Benchmark` (`28` base models total) + `82` raw / `76` EMA intermediate checkpoints (`0.07T → 5.5T`).
- **Explicitly Unknown / Undisclosed (`null` in index — NEVER inferred from throughput):**
  `L_phys`, `L_exec`, `d_model`, MoE expert count & top-$k$, optimizer family (Muon vs. AdamW) and hyperparameters, peak/min LR values, global batch size, pretraining context-length schedule, unique-vs-repeated token ratio, domain mixture weights, realized MFU, downstream benign task accuracy, and post-SFT retention.
- **Token-Count Measurement Qualifiers Preserved:** Among the 28 models, `16` have `approximate` published token counts, `7` have `partial` lower bounds (`Ling 3.0 Flash`, `Laguna M.1`, `Nemotron 3.5 Super VL`, `Qwen3-Coder-Next`, `MiniCPM5`, `Nemotron 3.5 Lightning`), and `5` have `assumed` counts imputed at $\text{TPP}=1{,}528$ (`Inkling 2 Mini`, `Gemma 4 31B`, `Gemma 4 26B-A4B`, `Qwen3.5 35B-A3B`, `Hy4 Flash`). Sensitivity analyses restrict strictly to the `16` `approximate` models.

### 2.2 Cross-Program Comparison Table (Representative Slice; Full 36 Rows in `data/comparison_table.csv`)

| Model / Milestone | Class | $N_{\text{phys}}$ | $N_{\text{act}}$ / $N_{\text{exec}}$ | $L_{\text{phys}} \to L_{\text{exec}}$ | Tokens $D$ (Qual.) | Projected Proxy FLOPs | Measured Compute | Loss (`nats/byte` or `nats/tok`) | Benign Task / Post-SFT Retention |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **INTELLECT-5-mini** | Sparse MoE | 87.0B | 3.6B / 3.6B | `null` | 5.5T (`approx`) | `1.19e23` ($6N_{\text{act}}D$) | `135,168 H100-h` (`91.6%` gp) | `0.3840` All / `0.2415` Code / `0.2403` IntCode (`nats/B`) | `null` (undisclosed) |
| **DeepSeek-V4 Pro** | Sparse MoE | 1600B | 49.0B / 49.0B | `null` | 33.0T (`approx`) | `9.70e24` ($6N_{\text{act}}D$) | `null` | `0.3552` All / `0.2417` Code / `0.2263` IntCode (`nats/B`) | `null` |
| **Marin Mochi** | Sparse MoE | 535B | 23.0B / 23.0B | `null` | 18.2T (`approx`) | `2.51e24` ($6N_{\text{act}}D$) | `null` | `0.3629` All / `0.2647` Code / `0.2359` IntCode (`nats/B`) | `null` |
| **Olmo 3 32B** | Dense | 32.0B | 32.0B / 32.0B | `null` | 5.8T (`approx`) | `1.11e24` ($6N_{\text{act}}D$) | `null` | `0.4307` All / `0.3249` Code / `0.3035` IntCode (`nats/B`) | `null` |
| **Marin 32B** | Dense | 32.0B | 32.0B / 32.0B | `null` | 6.44T (`approx`) | `1.24e24` ($6N_{\text{act}}D$) | `null` | `0.4396` All / `0.3125` Code / `0.2964` IntCode (`nats/B`) | `null` |
| **Inkling 2 Mini** | **Looped** | **26.4B** | 5.4B / **`null`** | `null` (looped) | 8.25T (`assumed`) | `2.67e23` *(biased low)* | `null` | `0.3873` All / **`0.2141` Code** / `0.2399` IntCode (`nats/B`) | `null` |
| **BabyGoblin Direct 100M** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.0001T (`exact`) | `9.24e17` ($6N_{\text{blk,exec}}D$) | `4.85h` TPU v5e-1 | `1.1874` `dev_panel` (`nats/B`, `4.5471 nats/tok`) | `0/40` GB-V5; SFT `-0.1258 nats/B`, `12.5%` loops |
| **BabyGoblin A2 100M** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.0001T (`exact`) | `9.24e17` ($6N_{\text{blk,exec}}D$) | Mixed contended *(uncomparable)* | `1.1862` `dev_panel` (`nats/B`, `4.5425 nats/tok`) | `0/40` GB-V5; SFT **`-0.1708 nats/B` (40/40 sweep)**, `3.1%` loops |
| **Aleph-A-1B s18 (AdamW)** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.00266T (`exact`) | `2.46e19` ($6N_{\text{blk,exec}}D$) | TPU v5e-1 / H100 | `2.5860 nats/tok` (`dev_panel_gold`; `nats/B=null`) | Pretrain anchor for Muon tournament (`+67.3%` drop) |
| **Aleph-A-1B s82 (DiLoCo)** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.00909T (`exact`) | `8.41e19` ($6N_{\text{blk,exec}}D$) | Het DiLoCo (`16.4 CU/sh` TPU) | `2.0924 nats/tok` (`rt=3.0730`) | Peak personal-sieve regime |
| **Aleph-A-1B s91 (A/B/A)** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.01000T (`exact`) | `9.25e19` ($6N_{\text{blk,exec}}D$) | Het DiLoCo (`0%` pers. sieve) | `2.1631 nats/tok` (`rt=3.1703`, **`+97.3 mnats`**) | Prospective negative control |
| **Aleph-A-1B s104 (Final)** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | 0.01131T (`exact`) | `1.05e20` ($6N_{\text{blk,exec}}D$) | A100 serial anneal `2.5e-5` | `2.0031 nats/tok` (`rt=2.9180`) | Base `2K`: `0/48` LMCB, `0/96` MRMB, `0/64` DB |
| **Aleph s104 + 8K Pilot64** | Recurrent LSA | 0.999B | 0.999B / **1.641B** | `14 -> 24` | `11.31B + 8.39M` | `1.05e20` (`seq=8192`) | `772s` H100 (`10.9k pos/s`) | `1.5183` last-8 train NLL (`8K`) | Arm A: `15/96` LMCB (`6/72` solv), `54/96` MRMB; Arm B collapsed LMCB `0/72` solv |

---

## 3. Out-of-Sample Scaling Surface Validation (Panels A, B, and C)

![Cross-Model Scaling Surface](dg_bet_scale_01/figures/fig1_cross_model_scaling_surface.png)

### 3.1 Panel A: Cross-Model LOFO-CV (Prime 28 Base Models, 18 Independent Families)

| Cohort & Benchmark | $M_0(6N_{\text{act}}D)$ RMSE / $R^2$ | $M_1(N_{\text{act}},D)$ RMSE / $R^2$ | $M_{1b}(N_{\text{phys}},D)$ RMSE / $R^2$ | $M_2(N_{\text{phys}},N_{\text{act}},D)$ RMSE / $R^2$ | $M_2$ vs. $M_1$ Rel. MSE ($p_{\text{boot}}$, Fam Wins) | $M_2$ vs. $M_{1b}$ Rel. MSE ($p_{\text{boot}}$) |
|---|---:|---:|---:|---:|---:|---:|
| **Full 28 (18 fam) — UE All** | `0.02253` / `+0.162` | `0.02474` / `-0.011` | **`0.01662` / `+0.544`** | `0.01780` / `+0.477` | **`+48.2%`** (`p=0.0230`, `12/18`) | `-14.7%` (`p=0.899`, **NEG**) |
| **Full 28 (18 fam) — UE Code** | `0.02885` / `-0.024` | `0.03143` / `-0.216` | **`0.02571` / `+0.187`** | `0.02668` / `+0.124` | `+27.9%` (`p=0.1314`, `11/18`) | `-7.7%` (`p=0.493`, **NEG**) |
| **Full 28 (18 fam) — UE Papers** | `0.01928` / `+0.127` | `0.02069` / `-0.005` | **`0.01447` / `+0.509`** | `0.01511` / `+0.464` | **`+46.7%`** (`p=0.0298`, `12/18`) | `-9.1%` (`p=0.966`, **NEG**) |
| **Full 28 (18 fam) — IntCode 16K** | `0.01964` / `+0.058` | `0.02166` / `-0.145` | **`0.01615` / `+0.363`** | `0.01689` / `+0.304` | `+39.2%` (`p=0.0928`, `13/18`) | `-9.3%` (`p=0.414`, **NEG**) |
| **Strict 16 (12 fam) — UE All** | `0.02537` / `+0.110` | `0.02822` / `-0.102` | `0.01301` / `+0.766` | **`0.01278` / `+0.774`** | **`+79.5%`** (**`p=0.0012`**, `10/12`) | `+3.4%` (`p=0.33`, NS) |
| **Strict 16 (12 fam) — UE Code** | `0.03171` / `-0.146` | `0.03458` / `-0.363` | `0.02166` / `+0.465` | **`0.02053` / `+0.519`** | **`+64.7%`** (**`p=0.0158`**, `7/12`) | `+10.2%` (`p=0.262`, NS) |
| **Strict 16 (12 fam) — UE Papers** | `0.02059` / `+0.085` | `0.02287` / `-0.129` | **`0.01161` / `+0.709`** | `0.01257` / `+0.659` | **`+69.8%`** (**`p=0.0074`**, `8/12`) | `-17.3%` (`p=0.992`, **NEG**) |
| **Strict 16 (12 fam) — IntCode 16K** | `0.02408` / `-0.087` | `0.02576` / `-0.244` | `0.01640` / `+0.495` | **`0.01443` / `+0.609`** | **`+68.6%`** (**`p=0.0258`**, `9/12`) | `+22.6%` (`p=0.132`, NS) |

*Nonlinear Chinchilla check:* Bounded multi-start `NL2_sparse` reproduces the exact same pattern over `NL1_Nact_D`: `+49.1%` MSE cut on full `UE All` (`p=0.0198`) and `+82.9%` (`p=0.0018`, Wilcoxon `p=0.0269`) on strict `UE All`.

**Held-Out Looped Transformer Test (`Inkling 2 Mini` scored OOD against all 27 non-looped models):**

| Benchmark | Observed (`nats/B`) | $M_1(N_{\text{act}},D)$ Pred ($z$) | $M_2(N_{\text{phys}},N_{\text{act}},D)$ Pred ($z$) | Interpretation |
|---|---:|---:|---:|---|
| `UncheatableEval All` | `0.38731` | `0.40647` (`-0.85 SD`) | `0.41942` (**`-2.13 SD`**) | Outperforms sparse MoE/dense surface |
| `UncheatableEval Code` | **`0.21409`** | `0.28068` (`-2.58 SD`) | `0.29486` (**`-4.47 SD`**) | Extreme outlier: `L_exec` + distillation |
| `UncheatableEval Papers` | `0.34810` | `0.36524` (`-0.89 SD`) | `0.37597` (**`-2.09 SD`**) | Outperforms sparse MoE/dense surface |
| `Internal Code 16K` | `0.23990` | `0.26446` (`-1.30 SD`) | `0.27480` (**`-2.68 SD`**) | Matches `87B` INTELLECT-5-mini at `26.4B` $N_{\text{phys}}$ |

**Key Structural Insight:** Sparse MoEs break 1D $(N_{\text{act}}, D)$ curves because $N_{\text{phys}} \gg N_{\text{act}}$ increases stored capacity at low per-token FLOPs. Looped Transformers break **both** $(N_{\text{act}}, D)$ **and** $(N_{\text{phys}}, D)$ in the orthogonal direction because $L_{\text{exec}} > L_{\text{phys}}$ (plus pruning/distillation) converts per-token compute into effective depth capacity without increasing $N_{\text{phys}}$. Neither $N_{\text{phys}}$ nor $N_{\text{act}}$ alone suffices across both families.

---

### 3.2 Panels B & C: Longitudinal Checkpoints, Pseudo-Replication, LR Decay, and Data Quality

![Longitudinal Scaling Dynamics](dg_bet_scale_01/figures/fig2_aleph_data_quality_vs_powerlaw.png)

#### Panel B (`INTELLECT-5-mini`, 82 Raw + 76 EMA Checkpoints, $0.07\text{T} \to 5.5\text{T}$)
- **Pseudo-Replication Quantification:** Pure power-law residuals exhibit strong lag-1 autocorrelation ($\hat{\rho}_1 = 0.674$ `All`, $0.907$ `Code`, $0.669$ `Papers`), reducing naive $n = 82$ to **$N_{\text{eff}} = 16.0$ (`All`), $4.0$ (`Code`), $16.2$ (`Papers`)** — a **$5.1\times$ to $20.5\times$ inflation** if checkpoints were treated as independent.
- **Forward-Chaining Holdout (`train <= 3.0T`):** On `UncheatableEval All`, the power law forecasts unseen stable-phase checkpoints ($3.0\text{T}–4.4\text{T}$) to **`0.00025 nats/B` RMSE** (near-zero bias `+0.00018`), then under-predicts the $4.4\text{T} \to 5.5\text{T}$ LR-decay drop by **`-0.01382 nats/B`** (`RMSE = 0.00867`, `35×` worse!). Adding a 1-parameter LR-decay hinge reduces full-run RMSE by `69.4%` with $\Delta\mathrm{BIC}_{N_{\text{eff}}} = -34.98$ (decisive even at penalized $N_{\text{eff}} = 16.0$). *Honest domain caveat:* On `Papers`, the hinge fails $\mathrm{BIC}_{N_{\text{eff}}}$ ($\Delta\mathrm{BIC} = +2.65$), and on `Code`/`Papers` early $0.07\text{T}–3.0\text{T}$ curvature slightly overshoots `3.0T–4.4T` (`+0.0099` / `+0.0095 nats/B` bias), likely reflecting undisclosed curriculum/mixture shifts.
- **EMA-minus-Raw Stability Gap:** Across all three domains, $L_{\text{raw}}(D) - L_{\text{EMA}}(D)$ persists at `0.0084–0.0099 nats/B` during constant LR and drops `38%–48%` during LR decay (`0.00986 -> 0.00543` All, `0.00959 -> 0.00592` Code, `0.00838 -> 0.00437` Papers; reaching `~0` at `5.44T`), directly exposing LR-noise variance headroom inside the run.

#### Panel C (`Aleph-A-1B`, `s32..s104`, Fixed $N_{\text{phys}}=1\text{B}, L_{\text{exec}}=24$, 22 Independent Blocks)
- **Where Extra Dimensions Strongly Win Out-of-Sample:**
  - `research_taste_gold`: `S0(log D)` LOBO-CV RMSE = `0.03516` → `S1(+LR/merge)` `0.02410` → `S2(+data quality)` `0.02284` → **`S3(full)` `0.01251`** (**`+87.3%` MSE reduction**, $p_{\text{boot}} < 0.0002$, `18/22` blocks; `S3` also beats `S1` by **`+73.1%`**, $p < 0.0002$, proving data quality adds independent explanatory value *beyond* LR/merge!). Prospectively (`train <= s82 -> predict s85..s101`), `S2` cuts RMSE `34.5%` (`0.06595 -> 0.04317`).
  - `teichai_frontier_gold`: `S3` cuts LOBO-CV RMSE `0.02715 -> 0.02115` (**`+39.4%` MSE**, $p = 0.0278$, `15/22` blocks).
  - First-differenced single-shard innovations (`s33..s101`, $\hat{\rho}_1 = -0.260, N_{\text{eff}} = 38.0/38$): `personal_sieve_frac` correlates significantly with `delta_rt` ($r = -0.423, p = 0.0081$).
- **Where Extra Dimensions Fail / Tie (Banked Negatives):**
  - `open_swe_resolved`: `S3` degrades LOBO-CV (`0.02879 -> 0.03053`, `-12.5%` MSE, $p = 0.894$, `10/22` blocks) — personal-sieve prose descriptors do not govern SWE code loss!
  - `overall_nll_tok`: `S1(+LR/merge)` gives a borderline `+25.9%` MSE drop ($p = 0.0648$), while `S3` is non-significant (`+22.4%`, $p = 0.132$). Prospectively on `s85..s101`, `S2` trained under constant LR fails to predict the `10×` LR anneal (`0.05128` vs. `0.03453`).
  - Unregularized 3-feature linear mixture regression on noisy first-differenced `delta_overall` and `delta_tc` degrades LOBO-CV (`-16.2%` / `-16.6%`, $p \approx 0.81$).

![Out-of-Sample Validation Summary](dg_bet_scale_01/figures/fig3_loro_cv_model_comparison.png)

---

## 4. Optimizer Geometry, Context Length, & Functional Observables (BPD / TGR / SLT)

### 4.1 Optimizer Geometry & Context-Length Dimensions

- **Muon vs. AdamW (`DG-MUON-TOURNAMENT-01`, fixed `2.66B` Aleph-A-1B checkpoint):** On bit-identical corpus order and `lr = 2.5e-4`, Prime-RL v0.12.0 Muon delivered **`+67.3%` larger held-out NLL reduction** than AdamW (`-0.016987` vs. `-0.010151 nats/tok` across all 4 gold lanes), while saving **`3.35 GiB` host RSS** (`11.68` vs. `15.03 GiB`) at `+1.2%` wall time (`562.7s` vs. `555.7s`).
- **Banked Negative Optimizer Sweeps:**
  - `DG-MUON-02G`: Equal-budget polynomial-schedule sweep on `lag2_shift` reserved orbits **FAILED** (`Incumbent 8x` `0.07267` vs. `Default FP16 6x` `0.07481`, $p = 0.672$; RMS-matched `0.07877`, $p = 0.891$).
  - `TGR-HYBRID-MUON-01`: Plain polar Muon beat raw gradients `9.2×` (`0.005154` vs. `0.047697`), while adding Fisher/quantum metric preconditioning slightly degraded performance (`0.005280`).
  - **Heterogeneous DiLoCo Outer Averaging (`het_diloco_replicates.json`):** At fixed token exposure (`s48->s50`), `alpha=0.8` outer averaging of A100 + TPU workers (`cos_a100_vs_tpu = 0.1126` on 2D Muon weights) beat the serial A100 control by **`-59.56 mnats`** (`2.1698` vs. `2.2293 nats/tok`).
- **Context Length (`2K -> 8K`) & Behavioral Mode-Collapse (`aleph-ab-25m-8k`):**
  - Extending `Aleph-A-1B s104` from `seq_len = 2048` (`0/48` LMCB, `0/96` MRMB, `0/64` DistillBench) to `seq_len = 8192` (`rope_theta = 1e6`, `4.18M` sup. tokens, `772s` H100) lifted `arm_a_pilot64_8k` to `15/96` LMCB confirm (`6/72` solvable), `54/96` MRMB dev, and `8/64` DistillBench dev (`p <= 0.008` McNemar).
  - **Retention / Collapse Warning:** Rebalanced `arm_b_rebalanced_pilot64_8k` hit `96/96` MRMB `act_exact` (`87/96` `act_ev_exact`, custody safety failures `93 -> 2`) yet suffered **total solvable-task collapse on LMCB (`0/72` solvable, `24/24` abstain)**, while ALL arms remained `0/40` on OOD MeTTa grammar editing — proving aggregate accuracy and language loss both hide catastrophic task-mode collapse!

### 4.2 BPD / TGR Functional Observables vs. Ordinary Stability & Margin Diagnostics

| Observable | Class | Source Pin | Verdict vs. Ordinary Diagnostics |
|---|---|---|---|
| **Held-out NLL (`nats/byte`)** | Ordinary baseline | Prime + BabyGoblin + Aleph | **Necessary, insufficient:** missed A2's 40/40 SFT flip; blind to `ker(lm_head)` dark fibers & abstention collapse; in `bet_lsa` 3-seed damping (`ab5089e2`), the lower-`nats/B` arm lost checked reasoning in `3/3` seeds (`2.8825 -> 2.8713 nats/B` vs. `12.85% -> 12.63%`). |
| **EMA–Raw Gap & DiLoCo Merge** | Ordinary stability | Prime 76 EMA + Aleph `round_1` | **Strong baseline:** tracks LR-induced weight oscillation directly (`45%` collapse across LR decay; `-59.6 mnats` merge gain). |
| **Logit Margin Selective Skip** | Ordinary margin | `TGR-FOURIER-LOOP-01..03` | **Beats analytic bounds:** saved `48.95%` counterfactual steps at `0.256%` mismatch vs. `0%` terminal coverage for Lipschitz bounds. |
| **BPD Stage A Grad Cos & Floodgates Cross-Visit Cos** | BPD functional | `BabyGoblin 2×2` (`7b6c25a5`) | **Promising screen (`n=1`):** pre-SFT `+0.204` grad cos & `+0.095` paired cos predicted `3.5×–15×` tighter drift, `4×` fewer loops, and `40/40` post-SFT sweep when raw GB-V5 failed. Needs fresh multi-seed confirmation; static pre-AdamW gating cancelled inside $\sqrt{v_t}$. |
| **Delayed Full-Continuation BPD Control Variate** | BPD functional | `BPD-LOOP-RL-03R` (`1c6ee94a`) | **Verified variance cut (`-94.6%`), gate failed:** `0.1164 -> 0.0063` initial variance (bias `<1e-12`), but seed 107 missed competence (`42.2%`), failing the 8/8 gate; offline counterfactuals only. |
| **Trajectory-Calibrated Attribution (`TCA`) & `PI_cell`** | BPD functional | `HUG-CAL-02` / Dark Fibers | **Essential confound control:** rotation null proved uncalibrated late-loop SVD norms measure dynamical fragility, not factor specificity. |
| **BPD-ECA Linear Probes** | BPD functional | `BPD-ECA-01..04` | **Banked negative:** linear posterior probes pass while causal/behavioral headroom gates fail (`HEADROOM_OR_GEOMETRY_GATE_BLOCKED`). |
| **CURV-01 Escort Curvature ($\gamma$)** | BPD geometric | `CURV-01` | **Banked negative:** `5.81e-6 nats` gain, parity-blind, zero incremental value. |
| **TGR Hybrid Metric Polar & Fourier Lipschitz** | TGR geometric | `TranscendgramReals@f21b2125` | **Banked negatives:** plain polar beat hybrid metric; deterministic Lipschitz guard gave `0%` coverage. |
| **Cyborg Scale Sham-Max Tail** | BPD EvalMath | `BPD-CYBORG-SCALE-CONF-01` | **Depth-variance warning:** `A2_depth3` passed `5/5`, deeper `A3_depth5` failed `SC5` due to extreme-tail sham variance. |

### 4.3 Singular Learning Theory (SLT) Status: Strictly a Hypothesis, NOT a Scaling Law

Weight-shared recurrent models ($L_{\text{exec}} > L_{\text{phys}}$) and sparse MoEs ($N_{\text{phys}} > N_{\text{act}}$) possess non-identifiable parameter symmetries, fixed-point manifolds, and readout nullspaces (`ker(lm_head)`), making SLT's Real Log Canonical Threshold / local learning coefficient ($\lambda$) a conceptually appealing candidate for effective model complexity. **However, SLT is NOT an established scaling law in this study:**
1. Zero empirical LLC / SGLD posterior-volume estimates have been measured on `Aleph-A-1B`, `BabyGoblin`, or `INTELLECT-5-mini`.
2. Three related geometric proxies we *did* measure (`CURV-01`, `TGR-HYBRID-MUON-01`, `HUG-CAL-02` uncalibrated SVD) failed to outperform ordinary diagnostics or plain polar Muon.
3. **Preregistered Falsifier (`H-SLT-RECURRENT-01`):** An empirical SGLD estimate $\hat{\lambda}$ (at $\leq 10\%$ compute overhead) must reduce Leave-One-Architecture-Out CV RMSE for held-out loss residuals or post-SFT adaptation gain by **$\geq 5\%$** (cluster-bootstrapped one-sided $p < 0.05$ across $\geq 6$ architectures $\times \geq 2$ seeds) *above* the ordinary + Floodgates baseline `(\log N_phys, \log N_exec, \log D, grad_norm, upd_rms, EMA_gap, Floodgates_cos)`. Otherwise, reject `H-SLT-RECURRENT-01` as operationally dominated.

---

## 5. Smallest Decisive Preregistered Follow-Up Experiment (`10M → 100M → 1B` Ladder)

Full machine-readable specification: [`Bet/dg_bet_scale_01/TOURNAMENT_PREREG.json`](dg_bet_scale_01/TOURNAMENT_PREREG.json).  
**Zero paid compute has been launched.** An explicit EvalMath preflight check ([`evalmath_preflight_receipt.json`](dg_bet_scale_01/data/evalmath_preflight_receipt.json)) on the existing single-seed BabyGoblin 100M screen returns **`statistical_gate: BLOCKED` / `confirmation_authorized: false`** (`sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor`), confirming we must execute Rung 2 before opening any sealed confirmation cohort.

![Recurrent Plasticity & Preregistered Ladder](dg_bet_scale_01/figures/fig4_recurrent_plasticity_and_ladder.png)

### 5.1 Orthogonal Discrimination Matrix (Matched Tokenizer, Corpus Order, & Fresh Step-0 Seeds)

1. **`H1` (Executed Depth $L_{\text{exec}}$ vs. Physical Params $N_{\text{phys}}$):** Compare `Dense-14L` ($N_{\text{phys}} = 1.00\text{B}, L_{\text{exec}} = 14$, scored at **both** token-matched `100M` and **FLOP-matched `171M`**) against `Direct-24V` ($P_1(A_5B_5)^2Y_2D_1$, $L_{\text{exec}} = 24$).
2. **`H2` (LSA Nesting & Recurrence Gap at Identical $N_{\text{phys}}, L_{\text{exec}} = 24$, and Parameter Ownership):** Compare `Direct-24V` (gap 10), `A2-24V` ($P_1A_5^2B_5^2Y_2D_1$, gap 5), `Nested-MC-24V` ($P_1((A_2)^2B_3M_1)^2C_7$), and `Flat-Matched-24V` ($P_1A_2^4B_3^2M_1^2C_7$, isolating nesting strictly).
3. **`H3` (Optimizer Geometry & AdamW-Non-Invariant BPD):** Pair `Direct-24V + AdamW` vs. `Direct-24V + Prime-v012-Muon`, and compare post-SFT `Uniform` vs. **AdamW-non-invariant BPD** (per-visit LR multipliers & matched-param rank allocation, bypassing $\sqrt{v_t}$ cancellation) vs. `Shuffled-Credit`.
4. **`H4` (Data Quality / Repetition Axis):** Pair `Direct-24V` on `1.0× unique curated` vs. `2.0× repeated / lower-curation` at exact matched $D = 100\text{M}$.
5. **`H5` (Functional Observables vs. Ordinary Diagnostics + `H-SLT-RECURRENT-01`):** Log exact `nats/byte` (measured UTF-8 bytes on every split), `grad_norm`, `upd_rms`, `EMA-raw gap`, `logit margin`, and read-only `Floodgates`/`Stage A`/`TCA` on every checkpoint across all arms/seeds, plus optional $\leq 5\%$ SGLD $\hat{\lambda}$ pilot at Rung 2.

### 5.2 Economical Exposure Ladder & Anti-Infant-Extrapolation Guard

| Rung | Tokens / Arm | Design & Estimated Cost *(Info Only)* | Developmental & Retention Checks | Strict Stop/Go Gate |
|---|---:|---|---|---|
| **Rung 1: `10M`** | `10M` (`39` steps) | 5 arms × 1 seed (`~0.25 H100-h`) | Parity, NaN check, exact $C_{\text{meas}}$ vs. $C_{\text{proj}}$, telemetry | **Plumbing ONLY.** *Anti-infant guard:* citing BabyGoblin's step-47 reversal, **NEVER prune or crown architectures on 10M loss.** |
| **Rung 2: `100M`** | `100M` (`383` steps; Dense also `171M`) | 7 arms × **2 fresh step-0 seeds** (`~14 H100-h`) | Exact `nats/B` (`dev_panel`), `lag2_shift` depth shift, counterfactual state tracking (`arXiv:2609.33144`), solvable/abstain split, `READOUT-05` swap audit, matched SFT + `retention_guard`, EvalMath `n_dev=96`, `64` shams | Advance at most **2 finalists** (`Direct-24V` + top challenger) ONLY if challenger beats FLOP-matched `Dense-14L` AND clears $\geq 0.015\text{ nats/B}$ post-SFT gain OR $\geq 5\text{pp}$ verified solvable accuracy across **both seeds** without abstention collapse. Otherwise **HALT & bank negative result (`~80%` compute saved).** |
| **Rung 3: `1B`** | `1B` (`3,815` steps) | 2 finalists × 2 seeds (`~55 H100-h`, conditional) | `10×` scale-transfer check off `0%` behavioral floor + `2K -> 8K` RoPE extension + single-shot `EvalMath confirm.py` on **sealed `n=128` independent roots** ($\alpha=0.05$, Holm-Bonferroni, 95/95 sham floor) | Publish full confirmatory outcome (positive or negative); zero refit after unsealing. |

---

## 6. Reproducibility, Source Pins, & Banked Negative Results Index

- **Reproduction scripts & tests:** [`Bet/dg_bet_scale_01/README.md`](dg_bet_scale_01/README.md) (`build_scaling_index.py`, `fit_scaling_surfaces.py`, `analyze_functional_observables.py`, `generate_plots.py`, `pytest -q Bet/dg_bet_scale_01/test_dg_bet_scale_01.py`).
- **Source pins & SHA-256 digests:** [`Bet/dg_bet_scale_01/SOURCE_PINS.json`](dg_bet_scale_01/SOURCE_PINS.json).
- **Machine-readable indices:** [`multidimensional_scaling_index.json`](dg_bet_scale_01/data/multidimensional_scaling_index.json), [`comparison_table.csv`](dg_bet_scale_01/data/comparison_table.csv), [`prime_intellect5_normalized.json`](dg_bet_scale_01/data/prime_intellect5_normalized.json), [`datagoblin_receipts_index.json`](dg_bet_scale_01/data/datagoblin_receipts_index.json), [`surface_fit_results.json`](dg_bet_scale_01/data/surface_fit_results.json), [`functional_observables_analysis.json`](dg_bet_scale_01/data/functional_observables_analysis.json).
- **Consolidated Banked Negative Results (Preserved Explicitly):**
  1. Adding $N_{\text{act}}$ on top of $(N_{\text{phys}}, D)$ does not improve LOFO-CV across Prime's 28-model cohort (`-14.7%` rel. MSE on All, $p = 0.899$).
  2. Data-quality personal-sieve descriptors fail out-of-sample on `open_swe_resolved` (`-12.5%` rel. MSE, $p = 0.894$) and unregularized first-differenced `delta_overall` (`-16.2%`, $p = 0.806$).
  3. Static pre-AdamW BPD loss gating on BabyGoblin 100M SFT was cancelled to `10^-4..10^-3 nats` inside AdamW's $\sqrt{v_t}$ (`0.005%` update L2 difference); behavioral task accuracy remained `0/40` vs. `0/40`.
  4. `DG-MUON-02G` polynomial schedule sweep failed its reserved-orbit superiority gate ($p = 0.672$ / $0.891$).
  5. `TGR-HYBRID-MUON-01` Fisher/quantum metric polar failed to beat plain polar Muon (`0.00528` vs. `0.00515`).
  6. `TGR-FOURIER-LOOP-01` deterministic Lipschitz guards had `0%` terminal coverage (dominated by ordinary margin skipping).
  7. `CURV-01` escort curvature gain was `5.81e-6 nats` (parity-blind); `BPD-ECA-01..04` linear probes failed behavioral headroom; `BPD-LOOP-RL-03R` failed its 8/8 seed promotion gate (seed 107 at `42.2%`).
  8. `Aleph-8K arm_b_rebalanced` collapsed LMCB solvable accuracy to `0/72` (`24/24` abstain) while hitting `96/96` MRMB action accuracy; all 8K arms scored `0/40` on OOD MeTTa grammar editing.
