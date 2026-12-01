# SE15-NATIVE: Semantic Memory Qualification and Provably Stable Plasticity

- **Branch**: `research/se15-semantic-memory`
- **Base Commit**: `cf5cfcbccb604596e71a4b7d543d6f1c2c907f65` (SE14-NATIVE)
- **Certificate Gym**: `MoralityLabAI/SelfModels@5c6ebaf639f116d5516d01811e720c8044588e7f` (`KC-GYM-01`, exact Python parity `648/648`)
- **Resource Contract Compliance**: CPU-only, 2 threads (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`), zero paid inference, zero remote downloads, frozen `aleph_1b_100m` backbone (`sha256: 1f226c60...`) and native Floodgates KV runtime.
- **Peak RSS**: Extraction **`898.01 MiB`**, Campaign **`313.18 MiB`** (both strictly `< 1,536 MiB` / `1.5 GiB` cap).
- **Runtime Promotion Decision**: **`HELD`** (not authorized — see Stage E).

---

## Executive Summary of Verdicts

| Stage | Core Question | Verdict | Key Quantitative Evidence |
| :--- | :--- | :--- | :--- |
| **A. Boundaries** | Reproduce SE14 & enforce unseen `CausalSwitches` + train-only carrier fit? | **PASS (Boundary Enforced)** | SE14 audit `10/10 PASS`. On unseen `CausalSwitches` (zero eval answers inserted), plastic radial `71.88%` vs nearest-neighbor cache `95.31%` (`diff = -0.2344`, 95% CI `[-0.3281, -0.1484]`); same-key positive control `72.66%` vs `100.0%`. |
| **B. Equal-Byte Factorial** | Does hybrid beat equal-byte cache-only across `N ∈ {12, 39, 78, 156}`? | **MIXED (Clear Trade-off)** | Packed binary cache fits `39` slots in `4,088 B` (`93,440 B` Python heap) and `78` slots in `8,144 B` (`240,787 B` heap). For `N > 39`, `D` (8192 B cache-only) **beats** `C` (hybrid) on durable recall (`100%` vs `50.48%` at `N=78`; `50.0%` vs `26.44%` at `N=156`). However, `D` has **`0.0%` transient working recall** while `C` keeps **`96.88%–98.44%`**. Trained vs untrained projection (`C` vs `F`) shows no gain on isotropic keys (`+0.0032` at `N=156`, CI `[-0.0040, +0.0112]`). |
| **C. Radial Residual Gate** | Is `c = η / (1 + λ‖r‖)` provably non-expansive (`‖J‖₂ ≤ α`) and stable? | **PROVED & VALIDATED** | Exact radial/tangential Jacobian verified against `torch.func.jacrev` (`max_diff = 1.29e-16`) and FD (`<= 1.73e-7`) across `8/8` cases (`r=0`, `1e-6`, `1e3`, `1e6`, `α=1`, `d=1`, `λ=0`). `H=65,536` erase-only finite (`gain ≤ 1.0`, final norm `7.22 ≤ 8.00`; asym overflows at step `1,281`). Over 200 AdamW steps (`H=1024..8192`), `max_J = 0.9917` (confirm) vs unrestricted state gate `1.1173` (dev) / `1.0174` (confirm). |
| **D. Semantic Transfer** | Do frozen `aleph_1b_100m` activations transfer across disjoint paraphrases, and does plastic beat cache-only? | **NEGATIVE / NULL** | On `16` held-out disjoint confirmation pairs (`8` classes, `12.5%` chance), frozen `aleph_1b_100m` is heavily anisotropic (`cos = 0.9954`): zero-memory `12.5%`, cache-only `18.75%`, plastic `12.5%`, hybrid `18.75%`. **Plastic does NOT beat cache-only** on real Aleph, train-only synthetic, or random orthogonal carriers. `KC-GYM-01`: `648/648` verified (`448` counterexamples/abstentions logged). |
| **E. Cheap Adaptive Depth** | Does offline JVP distillation save real latency at acceptable verified truth risk? | **PROMOTION HELD** | Offline JVP distillation (`train MAE = 0.1149`) uses **0 extra inference passes** (`0.38 ms` overhead) and saves **`2.07 s`** on 32 confirmation math tasks with `0/7` `R=4` disagreements (`21.88%` coverage). **However**, `6/7` (`85.71%`, `CP95 = 99.27%`) of those early exits are **wrong vs independent arithmetic truth** because `aleph_1b_100m` itself is only `25.0%` accurate at `R=4` (`9.38%` at `R=2`). `R=4` agreement ≠ mathematical truth. |

---

## Preserved SE14 Negative Results & SE15 Blocked/Negative Findings

1. **Preserved SE14 Negative #1 (Unrestricted State-Dependent Gates Expand)**: In SE14, sharp state-dependent scalar gates (`slope=4.0`) produced full state-dependent Jacobians up to `1.530` (`59.4%` expansive steps) despite unit frozen erase gain. SE15 Stage C confirms trained unrestricted state-dependent gates still exceed `1.0` (`1.1173` dev, `1.0174` confirm), motivating the provably non-expansive radial residual gate.
2. **Preserved SE14 Negative #2 (Online Finite-Difference JVP Latency Penalty)**: In SE14, online JVP (`18.65 s/prompt`) made adaptive halting `~2.0×` slower than fixed `R=4` (`282–298 s` vs `142.34 s`). SE15 Stage E eliminates online JVP completely (`0` extra passes, `+2.07 s` net savings vs `R=4`), but exposes a deeper blocker: **the underlying 100M-token frozen checkpoint lacks sufficient arithmetic competence (`25.0%` at `R=4`) for agreement-distilled early exits to satisfy truth-risk bounds**.
3. **SE15 Negative #1 (No Genuine Semantic Paraphrase Transfer on `aleph_1b_100m`)**: Frozen width-2048 pass-2 activations on 48 disjoint entity fact/paraphrase pairs remain near-collinear (`mean cos = 0.9954`) under train-only ridge projection; confirmation paraphrase accuracy (`18.75%` cache/hybrid, `12.5%` plastic vs `12.5%` chance) does **not** establish native semantic memory transfer.
4. **SE15 Negative #2 (Radial Gate Overwrite Damping Trade-off)**: While strictly non-expansive, `c = η / (1 + λ‖r‖)` damps large-residual overwrites (`12.5%` vs `25.0%` at `H=8192` confirmation), matching theoretical prediction when `v_new = -v_old` creates large `‖r‖`.

---

## Stage A: Experimental Boundaries & SE14 Reproduction

- **SE14 Reproduction**: Independent SE14 audit reproduced **`PASS (10/10 checks)`**.
- **Confirmation Custody**: 8 new SE15 confirmation seeds were frozen locally outside Git before tuning (`commitment_sha256: 91b67f2126c603b07ba83bbf7f40fd45f2cdb06bbaeac1f2268ad534dde297d2`, `raw_seeds_committed: false`). Development roots: `[301..308]`.
- **Unseen `CausalSwitches` Protocol**: Independently generated and verified via `datagoblin.environments.causal_switches.{generator,verifier}`. Evaluation answers are **never** inserted into memory prior to querying (`unseen_eval_answers_inserted_into_memory = false`); same-key associative retrieval is reported separately as a positive control.

| Cohort (`n=8` roots) | Unseen Plastic Radial | Unseen Cache Nearest | Paired Diff (`Plastic - Cache`, 95% CI) | Positive Control (Same-Key Plastic / Cache) |
| :--- | :---: | :---: | :---: | :---: |
| Development | `80.21%` | `92.45%` | `-0.1224` `[-0.1641, -0.0833]` (`0W / 0T / 8L`) | `87.50%` / `100.00%` |
| Confirmation | `71.88%` | `95.31%` | `-0.2344` `[-0.3281, -0.1484]` (`0W / 0T / 8L`) | `72.66%` / `100.00%` |

---

## Stage B: Equal-Byte 6-Arm Factorial & Packed Serialization

### Actual Packed Binary Serialization vs Retained Process Memory

`PackedINT8DurableCache` serializes active records to an exact fixed-format binary blob (`32 B` header + `104 B/slot` = `24 B` slot header with `record_id`, `epoch`, `key_scale`, `val_scale`, `8 B` canonical SHA-256 content digest prefix + `64 B` INT8 key + `16 B` INT8 value). Every promotion computes `canonical_record_digest(...)`, embeds it in `ResearchProposal.payload["canonical_record_digest"]`, and requires an independently verified `EvidenceVerification` receipt from `ResearchMembrane.apply()`.

| Cache Budget | Max Slots | Exact Packed Wire Bytes | Round-Trip & Digest Verified | Python Retained Heap (`tracemalloc`) | Packed Blob SHA-256 (prefix) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `4,096 B` | `39` | **`4,088 B`** (`<= 4,096`) | `True` | `93,440 B` (`22.9×` wire) | `4f10f69d9d49718a...` |
| `8,192 B` | `78` | **`8,144 B`** (`<= 8,192`) | `True` | `240,787 B` (`29.6×` wire) | `8ae7584b3654b819...` |

### Persistent-Byte-Matched vs Parameter-Matched Accounting

| Arm | Persistent Total (Full) | Plastic State | Packed Cache | Projection Trained | Trainable Proj Params |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A` Existing scalar-aligned | `8,192 B` | `8,192 B` | `0 B` | Yes | `8,192` (`128×64`) |
| `B` Arm F plastic-only 8192 | `8,192 B` | `8,192 B` | `0 B` | Yes | `8,192` |
| `C` Arm F hybrid 4096+4096 | `8,184 B` | `4,096 B` | `4,088 B` | Yes | `8,192` |
| `D` Cache-only 8192 | `8,144 B` | `0 B` | `8,144 B` | Yes | `8,192` |
| `E` Cache-only 4096 | `4,088 B` | `0 B` | `4,088 B` | Yes | `8,192` |
| `F` Hybrid untrained frozen proj | `8,184 B` | `4,096 B` | `4,088 B` | **No** | **`0`** |

### Confirmation Capacity Sweep (`N ∈ {12, 39, 78, 156}`, `n=8` frozen roots)

| `N` | Arm | Evictions | Exact Durable | Paraphrased | Overwrite | Near-Neighbor | Unseen False Hit | Recent Plastic |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12` | `A` / `B` | `0` / `0` | `51.0%` / `61.5%` | `52.1%` / `57.3%` | `90.6%` / `98.4%` | `44.8%` / `58.3%` | `0.0%` / `0.0%` | `96.9%` / `96.9%` |
| `12` | `C` / `D` / `E` / `F` | `0` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.0%` | `98.4%` / `0.0%` / `0.0%` / `98.4%` |
| `39` | `A` / `B` | `0` / `0` | `63.8%` / `48.1%` | `58.3%` / `42.3%` | `98.4%` / `98.4%` | `35.4%` / `46.9%` | `0.0%` / `0.0%` | `95.3%` / `98.4%` |
| `39` | `C` / `D` / `E` / `F` | `0` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.0%` | `96.9%` / `0.0%` / `0.0%` / `98.4%` |
| `78` | `A` Existing scalar | `0` | `45.03%` | `39.58%` | `100.0%` | `36.46%` | `0.0%` | `93.75%` |
| `78` | `B` Plastic-only 8192 | `0` | `30.45%` | `25.00%` | `100.0%` | `46.88%` | `0.0%` | `96.88%` |
| `78` | `C` Hybrid 4096+4096 | `47.0` | `51.28%` | `50.48%` | `100.0%` | `68.75%` | `0.0%` | `96.88%` |
| `78` | `D` Cache-only 8192 | `0.0` | **`100.00%`** | **`100.00%`** | `100.0%` | **`100.00%`** | `0.0%` | **`0.00%`** |
| `78` | `E` Cache-only 4096 | `47.0` | `50.00%` | `50.00%` | `100.0%` | `66.67%` | `0.0%` | **`0.00%`** |
| `78` | `F` Hybrid untrained | `47.0` | `51.12%` | `51.60%` | `100.0%` | `67.71%` | `0.0%` | `98.44%` |
| `156` | `A` Existing scalar | `0` | `27.16%` | `21.63%` | `100.0%` | `22.92%` | `0.0%` | `92.19%` |
| `156` | `B` Plastic-only 8192 | `0` | `17.39%` | `14.58%` | `100.0%` | `31.25%` | `0.0%` | `98.44%` |
| `156` | `C` Hybrid 4096+4096 | `125.0` | `26.52%` | `26.44%` | `100.0%` | `66.67%` | `0.0%` | `98.44%` |
| `156` | `D` Cache-only 8192 | `86.0` | **`50.00%`** | **`50.00%`** | `100.0%` | `66.67%` | `0.0%` | **`0.00%`** |
| `156` | `E` Cache-only 4096 | `125.0` | `25.00%` | `25.00%` | `100.0%` | `66.67%` | `0.0%` | **`0.00%`** |
| `156` | `F` Hybrid untrained | `125.0` | `26.60%` | `26.12%` | `100.0%` | `67.71%` | `0.0%` | `95.31%` |

**Paired Confirmation CIs (Paraphrased Recall)**:
- `C` vs `D` (`8192 B` cache-only): `N=78` -> `-0.4952` `[-0.5000, -0.4888]` (`0W/0T/8L`); `N=156` -> `-0.2356` `[-0.2396, -0.2324]` (`0W/0T/8L`).
- `C` vs `F` (untrained frozen proj): `N=78` -> `-0.0112` `[-0.0224, -0.0016]`; `N=156` -> `+0.0032` `[-0.0040, +0.0112]` (`4W/0T/4L`).

---

## Stage C: Provably Non-Expansive Adaptive Radial Residual Gate

### Update & Exact Jacobian Theorem

For unit key $\|k\|_2 = 1$ and strictly input-only parameters $\alpha \in [0, 1]$, $\eta \in [0, 1]$, $\lambda \ge 0$, define:
$$r = v - \alpha k^\top S, \qquad c(r) = \frac{\eta}{1 + \lambda \|r\|_2}, \qquad S_{\text{next}} = \alpha S + c(r) k r^\top.$$

**Theorem (Complete Fixed-Input Contraction $\le \alpha$):**
Let $P_\perp = I - k k^\top$. Any state perturbation $\delta S \in \mathbb{R}^{d \times m}$ decomposes Frobenius-orthogonally as $\delta S = P_\perp \delta S + k (\delta x)^\top$ where $\delta x = (\delta S)^\top k \in \mathbb{R}^m$, so $\|\delta S\|_F^2 = \|P_\perp \delta S\|_F^2 + \|\delta x\|_2^2$. Since $\delta r = -\alpha \delta x$, differentiating $g(r) = c(r) r = \frac{\eta}{1 + \lambda \|r\|_2} r$ gives:
$$\delta S_{\text{next}} = \alpha P_\perp \delta S + \alpha k \big((I_m - J_g(r))\delta x\big)^\top.$$
In the radial/tangential basis of $r$ (with $\hat{r} = r / \|r\|_2$ for $r \ne 0$, and Fréchet derivative $J_g(0) = \eta I_m$ at $r = 0$ since $\|g(h) - \eta h\|_2 / \|h\|_2 = \frac{\eta \lambda \|h\|_2}{1 + \lambda \|h\|_2} \to 0$):
$$J_g(r) = \mu_{\text{tan}} I_m + (\mu_{\text{rad}} - \mu_{\text{tan}}) \hat{r}\hat{r}^\top, \qquad \mu_{\text{tan}} = \frac{\eta}{1 + \lambda \|r\|_2}, \qquad \mu_{\text{rad}} = \frac{\eta}{(1 + \lambda \|r\|_2)^2}.$$
Because $\eta \in [0, 1]$ and $\lambda \|r\|_2 \ge 0$, both eigenvalues satisfy $0 \le \mu_{\text{rad}} \le \mu_{\text{tan}} \le \eta \le 1$. Therefore $I_m - J_g(r)$ is symmetric positive semidefinite with spectrum in $[1 - \eta, 1] \subseteq [0, 1]$, hence $\|(I_m - J_g(r)) \delta x\|_2 \le \|\delta x\|_2$ and:
$$\|\delta S_{\text{next}}\|_F^2 = \alpha^2 \|P_\perp \delta S\|_F^2 + \alpha^2 \|(I_m - J_g(r))\delta x\|_2^2 \le \alpha^2 \|\delta S\|_F^2 \implies \left\|\frac{\partial S_{\text{next}}}{\partial S}\right\|_2 \le \alpha \le 1.$$

### Analytical Derivative Validation (`jacrev` & Central Finite Differences)

| Test Regime | $\alpha$ | $\eta$ | $\lambda$ | $\|r\|_2$ | $\mu_{\text{rad}}$ | $\mu_{\text{tan}}$ | $\|\partial S_{\text{next}}/\partial S\|_2$ | Max Diff vs `jacrev` | Max Diff vs FD | Bound $\le \alpha$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `generic_d6_m4` | `0.92` | `0.75` | `1.5` | `4.25` | `0.0138` | `0.1017` | `0.9200` | `1.11e-16` | `1.54e-09` | PASS |
| `alpha_one_boundary` | `1.00` | `1.00` | `2.0` | `2.58` | `0.0264` | `0.1625` | `1.0000` | `1.11e-16` | `2.14e-09` | PASS |
| `zero_residual_exact` | `1.00` | `0.80` | `3.0` | `0.00` | `0.8000` | `0.8000` | `1.0000` | `5.55e-17` | `1.81e-08` | PASS |
| `tiny_residual_1e-6` | `1.00` | `0.80` | `3.0` | `1e-06` | `0.8000` | `0.8000` | `1.0000` | `1.29e-16` | `1.73e-07` | PASS |
| `large_residual_1e3` | `1.00` | `0.90` | `1.0` | `1e+03` | `9.0e-7` | `0.0009` | `1.0000` | `1.11e-16` | `1.40e-09` | PASS |
| `extreme_residual_1e6` | `1.00` | `0.90` | `1.0` | `1e+06` | `9.0e-13` | `9.0e-7` | `1.0000` | `1.11e-16` | `2.21e-09` | PASS |
| `scalar_d1_contraction` | `1.00` | `0.80` | `1.0` | `1.76` | `0.1048` | `0.2895` | `0.8952` | `1.11e-16` | `1.11e-09` | PASS |
| `lambda_zero_arm_f` | `1.00` | `0.70` | `0.0` | `3.63` | `0.7000` | `0.7000` | `1.0000` | `1.11e-16` | `2.12e-09` | PASS |

### `H=65,536` Erase-Only Stress & 200-Step Matched AdamW Comparison (`H=1024..8192`)

- **`H=65,536` Erase-Only FP32 Stress**: `radial_residual_gate`, `constant_arm_f`, `regularized_state_gate`, and `unrestricted_state_gate` all remained finite through `65,536` steps (warm norm `8.0021` -> final norm `7.2183`, max local gain `1.0000`), whereas `asym_erase_reference` overflowed FP32 at step **`1,281`** (`max_sampled_norm = 4.75e32`, local gain `1.1544`).
- **200-Step Matched AdamW (`n=8` roots per cohort)**:

| Gate Variant | Dev Train Loss | Conf Train Loss | Dev Max Full `‖J‖₂` | Conf Max Full `‖J‖₂` | Conf `H=8192` Recent Recall | Conf `H=8192` Overwrite | Conf `H=8192` Energy | Conf `H=8192` Eval Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `constant_arm_f` | `0.0475` | `0.0460` | `0.9933` | `0.9933` | `90.63%` | `25.0%` | `7.32` | `0.049 s` |
| `unrestricted_state_gate` | `0.0442` | `0.0429` | **`1.1173`** (`>1`) | **`1.0174`** (`>1`) | `90.63%` | `25.0%` | `4.13` | `0.077 s` |
| `regularized_state_gate` | `0.0474` | `0.0460` | `0.9924` | `0.9919` | `90.63%` | `25.0%` | `7.25` | `0.077 s` |
| `radial_residual_gate` | `0.0473` | `0.0460` | **`0.9920`** (`≤1`) | **`0.9917`** (`≤1`) | `89.06%` | `12.5%` | `6.53` | `0.133 s` |

---

## Stage D: Genuine Semantic Transfer & KC-GYM Exact Checkers

48 natural-language fact presentations and disjoint paraphrased queries (`8` balanced domain classes, `12.5%` chance) were partitioned **before extraction** into disjoint `train (16)` / `calibration (16)` / `confirmation (16)` splits. Ridge regularization and hybrid cosine thresholds were tuned strictly on calibration and frozen before confirmation.

| Representation | Frozen `(reg, min_cos)` | Conf Fact–Query Mean Cos | Zero-Memory Linear Acc | Cache-Only Acc | Trained Plastic Acc | Hybrid Acc | Plastic > Cache? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real frozen `aleph_1b_100m` (pass 2)** | `(50.0, 0.50)` | `0.9954` | `12.50%` | `18.75%` | `12.50%` | `18.75%` | **False** |
| Train-only synthetic carrier | `(1.0, 0.50)` | `0.1781` | `18.75%` | `31.25%` | `18.75%` | `25.00%` | **False** |
| Random orthogonal carrier | `(1.0, 0.50)` | `0.2883` | `12.50%` | `31.25%` | `12.50%` | `31.25%` | **False** |

- **Honest Assessment**: Frozen `aleph_1b_100m` does **not** yet exhibit strong linearly separable entity-to-paraphrase transfer under 16-shot ridge supervision (`18.75%` vs `12.5%` chance), and trained plastic memory does **not** beat cache-only. Native semantic memory integration is **not claimed**.
- **KC-GYM-01 Exact Checkers**: `648/648` exact smoke parity (`smoke_passed = True`), `648/648` admitted verified answers, **`448`** counterexamples and sound abstentions recorded (6 sample invariant counterexample paths included in `SE15_STAGE_D_SEMANTIC.json`).

---

## Stage E: Cheap Adaptive Depth (Offline JVP Distillation, Zero Extra Pass)

96 independently verifiable single-digit arithmetic tasks (`32` train with offline 2-direction JVP, `32` calibration, `32` confirmation — zero JVP at eval) were evaluated using SmolLM2 trailing-space prompts (`" = "`) so the next token is directly a digit `0..9`. Frozen `aleph_1b_100m` accuracy across passes `R=1..4` on all 96 tasks was `[7.29%, 12.50%, 12.50%, 18.75%]`, with `R=2` vs `R=4` agreement `34.38%`.

### Held-Out Confirmation Results (`n = 32` Arithmetic Tasks, Frozen Calibration Thresholds)

| Controller | Extra Inference Passes | Task Exact Correctness | Agreement with `R=4` | Accepted Exits (`Coverage`) | Cond. Truth Error (`CP95 Upper`) | Cond. `R=4` Disagree | Mean Passes | Controller Overhead | End-to-End Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_r2` | `0` | `9.38%` | `34.38%` | `32` (`100.0%`) | `90.62%` (`97.40%`) | `65.62%` | `2.00` | `0.0000 s` | `21.44 s` |
| `fixed_r4` | `0` | `25.00%` | `100.00%` | `0` (`0.0%`) | `—` | `—` | `4.00` | `0.0000 s` | `39.65 s` |
| `residual_only` (`th=0.65`) | `0` | `25.00%` | `100.00%` | `0` (`0.0%`) | `—` | `—` | `4.00` | `0.0002 s` | `39.65 s` |
| `distilled_stability_aware` (`th=0.50`) | `0` | `25.00%` | `100.00%` | `7` (`21.88%`) | **`85.71%` (`99.27%`)** | **`0.00%`** | `3.78` | `0.0004 s` | **`37.58 s`** (`-2.07 s`) |
| `exact_verifier_gated` | `0` | **`28.12%`** | `96.88%` | `4` (`12.50%`) | **`0.00%` (`52.71%`)** | `25.00%` | `3.72` | `0.00003 s` | **`37.11 s`** (`-2.54 s`) |

- **KC-GYM-01 Exact Verifier Held-Out Halting (`72` test+challenge tasks)**: `15/72` certified exits, **`0/15` errors** (`CP95 upper = 18.10%`), verifier wall `0.00032 s`.
- **Promotion Gate**: **`HELD`** (`promotion_authorized = false`). Offline distillation eliminated SE14's `2×` overhead and achieved real net latency savings (`2.07 s`) at `0%` `R=4` disagreement, **but** independent truth risk (`85.71%`, `CP95 = 99.27%`) proves that `R=4` agreement cannot substitute for verified task correctness on an undertrained base model. Runtime promotion remains blocked until either (a) a task-competent checkpoint raises base accuracy so distilled exits meet verified truth-risk bounds, or (b) exact verifier gating is paired with high-coverage symbolic checkers.

---

## Reproducibility Commands

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se15_native/extract_se15_aleph.py \
  --checkpoint <local_aleph_1b_100m_safetensors> \
  --tokenizer <local_smollm2_tokenizer_json> \
  --out-npz <local_scratch>/se15_aleph100m_cache_v2.npz \
  --out-meta <local_scratch>/se15_aleph100m_meta_v2.json \
  --threads 2

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se15_native/run_se15_campaign.py \
  --out-dir experiments/se15_native \
  --cache-npz <local_scratch>/se15_aleph100m_cache_v2.npz \
  --meta-json <local_scratch>/se15_aleph100m_meta_v2.json \
  --confirm-seeds-file <local_se15_custody_seeds_json> \
  --se14-confirm-seeds-file <local_se14_custody_seeds_json> \
  --threads 2 --train-steps 200

python experiments/se15_native/audit_se15_receipts.py \
  --dir experiments/se15_native \
  --confirm-seeds-file <local_se15_custody_seeds_json>

ruff check .
pytest research/agent_authority/test_generate.py tests/test_stable_erase.py \
  tests/test_se13_native.py tests/test_se14_native.py tests/test_se15_native.py -v
```
