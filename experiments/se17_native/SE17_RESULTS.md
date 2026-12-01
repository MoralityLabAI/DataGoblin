# SE17-NATIVE: Precision-Certified, Evidence-Conditioned Recurrent Memory

- **Branch**: `research/se17-precision-evidence-memory`
- **Base Commit**: `33925fcd46adeb5c38110b8cb8670dd438e9a7a8` (SE16-NATIVE)
- **Resource Contract Compliance**: CPU-only, 2 threads (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`), zero paid inference, zero model downloads, frozen `aleph_1b_100m` weights (`sha256: 1f226c60...`) and native Floodgates KV runtime, active pretraining preserved.
- **Peak RSS by Process** (all strictly `< 1,536 MiB` / `1.5 GiB` cap):
  - Expanded 96-entity frozen `aleph_1b_100m` extraction: **`638.09 MiB`**
  - SE17 campaign + exact dyadic precision probe: **`313.41 MiB`**
- **Native Adaptive-Depth Promotion**: **`HELD`** (not rerun on unchanged weak `100M` checkpoint; no post-`100M` Aleph safetensors checkpoint exists locally).

---

## Epistemic Taxonomy: Guarantees vs Postconditions vs Diagnostics vs Learned Measurements

| Evidence Tier | What Is Established in SE17 | Scope & Explicit Limitations / Abstentions |
| :--- | :--- | :--- |
| **1. Proven Real-Arithmetic Guarantees** | Stage A norm-corrected retention guarantees $\|r_{\text{post}}\|_2 \le \gamma\tau$, $\|J_{\text{key}}\|_2 \le \alpha\gamma$, $\|J_{\text{full}}\|_2 \le \alpha$ for **all nonzero non-unit keys** $k \ne 0$. Stage C bounded-write retention guarantees $\|\Delta S_{\text{write}}\|_F \le B$, $\|J_{\text{full}}\|_2 \le \alpha$ everywhere, and $\|r_{\text{post}}\|_2 \le \gamma\tau \iff \|r\|_2 \le B\|k\|_2 + \gamma\tau$. | Holds in **exact real arithmetic** only. Does **NOT** imply finite-precision non-expansiveness. Explicitly abstains from certifying $\|r_{\text{post}}\|_2 \le \gamma\tau$ when $\|r\|_2 > B\|k\|_2 + \gamma\tau$ or when $k$ is degenerate ($\|k\|_2 < 10^{-6}$). |
| **2. Exact Finite-Precision Postconditions** | Stage B decodes genuinely serialized states (`FP64`, `FP32`, `FP16`, `BF16`, `INT8`, `INT4`) bit-exactly into Python `fractions.Fraction` dyadic rationals and verifies $\sum_j (v_j - (k^\top \tilde{S})_j)^2 \le (\gamma\tau)^2$ with **zero verification rounding**. | Per-write certificate only. Escalates precision on failure (`64/64` certified with `3.39` mean fallbacks/write); explicitly **abstains** (`64/64` under `160 B` cap) when escalation exceeds the byte budget. |
| **3. Numerical & Memory Diagnostics** | Stage B measures cumulative rounding drift across `H = 1024, 8192, 65536`. Stage D asserts genuine wire serialization `<= 8,192 B` after every one of `31,680` transitions (`max = 8,176 B`) and computes the 2D `(durable, transient)` Pareto frontier. | Low-bit storage accumulates non-zero state error vs `FP64` (`0.1115` BF16, `0.2705` INT8-row at `H=65,536`). Causal online precision fallback (`27.78%` durable, `100%` transient) beat our static-per-workload heuristic offline oracle (`25.80%`), showing the heuristic oracle was not globally optimal over dynamic mixed-precision schedules. |
| **4. Learned-Model & Frozen-Backbone Measurements** | Stage C 200-step AdamW pilots across 6 gates (`n=8` dev + `n=8` stewarded confirm roots). Stage E expanded 96-entity frozen `aleph_1b_100m` whitened retrieval (`32/32/32` splits) across `2048-d` and `16/32/64/128-d` compressed/INT8 caches. | Repeated unverified conflicting writes still flip memory sign across all 6 gates (`-1.0` cos after 3 writes) because per-step $B$ does not bound cumulative unverified drift. Stage E `train_only_unseen_class_acc` (`62.5%`) is **confounded by `cls_id % 4` template pairing** and is **not claimed** as unseen semantic generalization. |

---

## Stage A: Norm-Corrected Retention for Arbitrary Nonzero Keys

### Update & Real-Arithmetic Proof

For arbitrary nonzero key $k \in \mathbb{R}^d \setminus \{0\}$ (rejecting $\|k\|_2 < 10^{-6}$ or nonfinite keys), $\alpha, \gamma \in [0, 1]$, $\tau > 0$:
$$r = v - \alpha (k^\top S), \qquad q(r) = \frac{\gamma \tau}{\tau + \|r\|_2} r, \qquad S_{\text{next}} = \alpha S + \frac{k}{\|k\|_2^2}(r - q(r))^\top.$$

1. **Exact Residual Cap ($\|r_{\text{post}}\|_2 < \gamma\tau$ for any $k \ne 0$)**:
   $$k^\top S_{\text{next}} = \alpha k^\top S + \frac{k^\top k}{\|k\|_2^2}(r - q(r)) = v - q(r) \implies \|r_{\text{post}}\|_2 = \|q(r)\|_2 = \frac{\gamma\tau\|r\|_2}{\tau + \|r\|_2} < \gamma\tau.$$
2. **Complete Fixed-Input Non-Expansiveness ($\|J_{\text{full}}\|_2 \le \alpha$) & Key-Aligned Bound ($\|J_{\text{key}}\|_2 \le \alpha\gamma$)**:
   Let $\hat{k} = k / \|k\|_2$, $P_\perp = I_d - \hat{k}\hat{k}^\top$, and $\delta S = P_\perp \delta S + \hat{k}(\delta y)^\top$ where $\delta y = (\delta S)^\top \hat{k}$. Since $k^\top \delta S = \|k\|_2 (\delta y)^\top$, we have $\delta r = -\alpha \|k\|_2 \delta y$, and the $\|k\|_2$ factors **cancel identically**:
   $$\delta S_{\text{next}} = \alpha P_\perp \delta S + \alpha \hat{k}(\delta y)^\top + \frac{\hat{k}}{\|k\|_2}\big((I_m - J_q(r))(-\alpha \|k\|_2 \delta y)\big)^\top = \alpha P_\perp \delta S + \alpha \hat{k}\big(J_q(r)\delta y\big)^\top.$$
   Because $J_q(r)$ is symmetric with eigenvalues $\nu_{\text{rad}} = \frac{\gamma\tau^2}{(\tau+\|r\|)^2} \le \nu_{\text{tan}} = \frac{\gamma\tau}{\tau+\|r\|} \le \gamma \le 1$ (and $J_q(0) = \gamma I_m$), $\|J_{\text{key}}\|_2 = \alpha \nu_{\text{tan}} \le \alpha\gamma$ and $\|J_{\text{full}}\|_2 = \alpha$ (for $d>1$) or $\alpha\nu_{\text{tan}} \le \alpha\gamma$ (for $d=1$), **independent of $\|k\|_2$**.

### Validation (`jacrev` / FD) & SE16 vs SE17 Key-Drift Comparison

- **Degenerate-key rejection**: Zero, `1e-12`-norm, and `NaN` keys all raise `DegenerateKeyError`.
- **Non-unit exact validation (`7/7` passed)**: Across $\|k\|_2 \in \{0.1, 0.2, 0.5, 3.5, 4.0, 5.0, 20.0\}$ (including $r=0$, $\|r\|=10^6$, $d=1$), `max_abs_diff_vs_jacrev <= 4.44e-15`, `max_abs_diff_vs_fd <= 1.27e-7`, and all three bounds hold strictly.
- **Direct SE16 vs SE17 comparison under key drift & quantization** ($\|v\| \approx 20$, cap $\gamma\tau = 0.25$):

| Key Perturbation | $\|k\|_2$ | SE16 `r_post` (Excess) | SE17 Norm-Corrected `r_post` (Excess) |
| :--- | :---: | :---: | :---: |
| `exact_unit` | `1.000000` | `0.248393` (`0.0000`) | `0.248393` (`0.0000`) |
| `drift_+1pct` / `drift_-1pct` | `1.01` / `0.99` | `1.2998` (`+1.05`) / `1.7814` (`+1.53`) | **`0.248393` (`0.0000`)** / **`0.248393` (`0.0000`)** |
| `drift_+5pct` / `drift_-5pct` | `1.05` / `0.95` | `7.6443` (`+7.39`) / `7.7612` (`+7.51`) | **`0.248392` (`0.0000`)** / **`0.248393` (`0.0000`)** |
| `int8_quantized_key` / `bf16_quantized_key` | `1.00037` / `1.00059` | `0.1907` / `0.1568` (overshoot) | **`0.248393` (`0.0000`)** / **`0.248393` (`0.0000`)** |

---

## Stage B: Exact Numerical Postconditions (`se17_precision_probe.py`)

> **Probe Custody Note**: No external `se17_precision_probe.py` existed in base commit `33925fcd`; we authored and executed the deterministic reference probe in `experiments/se17_native/se17_precision_probe.py` (`sha256: 43a0fcebc5b1...`), emitting `SE17_PRECISION_PROBE_RECEIPT.json`.

### Arithmetic Precision vs Storage Precision Matrix (Canonical Fixed $\|k\|_2 = 1.35$, $\|v\|_2 = 126.26$, Cap $= 0.25$)

| Compute Precision | Storage Format | Stored Wire Bytes | Exact Dyadic Pass (`<= 0.25`)? | Exact Dyadic `r_post` | Exact Excess | State Error vs `FP64` | Dyadic Verify Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `fp64` | `1,032 B` | **PASS** | `0.248996` | `0.000000` | `0.000000` | `1.62 ms` |
| `fp32` | `fp32` | `520 B` | **PASS** | `0.248983` | `0.000000` | `1.06e-05` | `2.93 ms` |
| `fp32` | `fp16` | `264 B` | **PASS** | `0.242131` | `0.000000` | `0.022332` | `1.51 ms` |
| `fp16` | `fp16` | `264 B` | **PASS** | `0.242673` | `0.000000` | `0.037892` | `0.71 ms` |
| `fp32` | `bf16` | `264 B` | **FAIL** | `0.268147` | `+0.018147` | `0.139491` | `1.38 ms` |
| `bf16` | `bf16` | `264 B` | **FAIL** | `0.371889` | `+0.121889` | `0.398193` | `1.39 ms` |
| `fp32` | `int8_tensor` | `140 B` | **FAIL** | `0.272351` | `+0.022351` | `0.608388` | `0.99 ms` |
| `fp32` / `fp64` | `int8_row` | `200 B` | **FAIL** | `0.275176` / `0.275190` | `+0.025190` | `0.314868` | `1.34 ms` |
| `fp32` / `fp64` | `int4_row` | `104 B` | **FAIL** | `2.270010` | `+2.020010` | `6.298533` | `1.24 ms` |

- **Compute vs Storage Separation**: `fp64` compute + `int8_row` storage fails identically (`0.275190`) to `fp32` compute + `int8_row` (`0.275176`), proving **storage quantization** (not arithmetic rounding) dominates low-bit cap failure.
- **Escalation & Explicit Abstention (`64` mixed writes)**: Ladder `int4_row -> int8_row -> bf16 -> fp16 -> fp32 -> fp64` certified **`64/64`** (`int8_row: 2`, `bf16: 1`, `fp16: 31`, `fp32: 30`; `mean_fallbacks = 3.39/write`; `mean_dyadic_verify = 5.72 ms/write`). Under a tight `160 B` cap preventing escalation, **`64/64` explicitly abstained** (`ABSTAIN_BUDGET_EXCEEDED_ON_ESCALATION`).
- **Multi-Horizon Cumulative Rounding Drift (`H = 1024, 8192, 65536`, `||v|| ~ 2`, `all_finite = True`)**:

| Horizon `H` | `FP64` Norm | `FP32` Err vs `FP64` | `FP16` Err vs `FP64` | `BF16` Err vs `FP64` | `INT8_row` Err vs `FP64` | All Dyadic Postconditions Pass |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1,024` | `20.3789` | `4.31e-06` | `0.017299` | `0.153840` | `0.315651` | `True` |
| `8,192` | `21.2893` | `4.73e-06` | `0.016616` | `0.139523` | `0.289396` | `True` |
| `65,536` | `22.6679` | `4.11e-06` | `0.015234` | `0.111533` | `0.270464` | `True` |

---

## Stage C: Evidence-Conditioned Bounded Writes

### Update, Displacement Bound, Feasibility & Non-Expansiveness

With input-fixed trust budget $B \ge 0$, $s = \|r\|_2$, $L = B\|k\|_2$, $h(s) = \max\!\big(\frac{\gamma\tau s}{\tau+s},\; s - L\big)$, $q(r) = (h(s)/s) r$ (or $0$ if $s=0$), and $S_{\text{next}} = \alpha S + \frac{k}{\|k\|_2^2}(r - q(r))^\top$:
1. **Unconditional State Displacement Bound**: $\|\Delta S_{\text{write}}\|_F = \frac{s - h(s)}{\|k\|_2} = \frac{\min(s - \frac{\gamma\tau s}{\tau+s}, B\|k\|_2)}{\|k\|_2} \le B$.
2. **Exact Residual Cap Feasibility**: $\|r_{\text{post}}\|_2 = h(s) \le \gamma\tau \iff s - B\|k\|_2 \le \gamma\tau \iff \|r\|_2 \le B\|k\|_2 + \gamma\tau$. Whenever $\|r\|_2 > B\|k\|_2 + \gamma\tau$, the write enforces $\|\Delta S_{\text{write}}\|_F \le B$ and **explicitly abstains** from certifying the $\gamma\tau$ cap.
3. **Complete Non-Expansiveness ($\le \alpha$)**: On the retention branch, $J_q(r)$ has eigenvalues in $(0, \gamma]$; on the displacement-capped branch ($h(s)=s-L$), $\nu_{\text{tan}} = 1 - L/s \in (0, 1)$ and $\nu_{\text{rad}} = 1$, so $\|J_{\text{key}}\|_2 = \alpha$ and $\|J_{\text{full}}\|_2 \le \alpha \le 1$ everywhere.
4. **Membrane Trust Binding (`EvidenceBoundWriteGate`)**: Unverified, untrusted-verifier, and tampered-content writes are `100%` downgraded to `B_low = 0.75`; only independently verified `ResearchMembrane.apply()` receipts bound to canonical record SHA-256 authorize `B_high = 25.0`.

### 6-Gate 200-Step Confirmation Results (`n=8` Separately Stewarded Confirmation Roots)

| Gate Variant | Train Loss | Clean Recall | Noisy Obs Err | Unverified `10×` Spike Disp / Err | Verified Correction `r_post` (Steps) | Conflicting Retain Cos (3× Unver.) | Delayed Verif Err | Max Full `‖J‖₂` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `se15_radial_damping` | `0.0926` | `100%` | `0.7189` | `2.084` / `2.220` | `1.513` (`2.63`) | `-1.000` | `1.2216` | `0.8316` |
| `se16_smooth_retention` | `0.1668` | `100%` | `1.0880` | `9.823` / `9.844` | `0.155` (`1.00`) | `-1.000` | `0.1350` | `0.8205` |
| `se16_clipped_retention` | `0.1769` | `100%` | `1.0695` | `9.836` / `9.854` | `0.146` (`1.00`) | `-1.000` | `0.1461` | `0.8112` |
| `constant_arm_f` | `0.1426` | `100%` | `0.8773` | `7.059` / `7.083` | `1.427` (`2.25`) | `-1.000` | `0.7073` | `0.7723` |
| **`se17_bounded_write_retention`** | **`0.0671`** | `100%` | **`0.7015`** | **`0.750` / `0.869`** | **`0.339` (`1.00`)** | `-1.000` | `0.3164` | `0.9799` |
| `exact_key_overwrite` | `0.1698` | `100%` | `1.1790` | `9.972` / `10.000` | `0.000` (`1.00`) | `-1.000` | `0.0000` | `0.8324` |

- **Paired Confirmation CIs**: `se17_bounded_write_retention` vs `se16_smooth_retention` on spike corruption error: **`-8.9748`** `[-9.0615, -8.8614]` (`8/8` lower). `se17_bounded_write_retention` vs `se15_radial_damping` on verified correction `r_post`: **`-1.1736`** `[-1.4462, -0.8508]` (`8/8` lower).
- **Preserved Negative Finding (Cumulative Conflicting Writes)**: Three consecutive unverified conflicting writes (`3 × 0.75 = 2.25 > ||v₀||=1.0`) flip the sign (`cos = -1.0`) across all 6 gates, proving per-step $B$ must be paired with cumulative per-key trust accounting or durable membrane storage to block repeated conflicting unverified attacks.

---

## Stage D: Actual Fixed-Byte 8 KiB Serialized Memory & Pareto Frontier

Every single transition across 5 policies × 6 interleaved workloads × 8 confirmation roots (`31,680` transitions total) was genuinely serialized to wire bytes (`outer 8 B header + packed INT8 cache + 4 B/slot aux index + precision-specific serialized plastic tensor + 24 B causal controller metadata + 8 B/migration fallback log`) and asserted `<= 8,192 B` (`max_wire_bytes_observed = 8,176 B`).

| Policy | Causal (Past Only)? | Mean Durable Recall | Mean Transient Recall (Active Workloads) | Max Wire Bytes | Mean Migrations / Fallbacks | Pareto Non-Dominated? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `plastic_only_8192` | Yes | `8.70%` | `100.00%` | `8,144 B` | `0.0` / `0.0` | No |
| `cache_only_8192` | Yes | `24.10%` | `0.00%` | `8,140 B` | `0.0` / `0.0` | No |
| `fixed_hybrid_4096_4096` | Yes | `22.38%` | `100.00%` | `8,076 B` | `0.0` / `0.0` | No |
| `offline_oracle_upper_bound` (static-per-workload) | No | `25.80%` | `100.00%` | `7,816 B` | `0.0` / `0.0` | No |
| **`causal_online_allocator`** (`FP32->FP16->INT8`) | **Yes** | **`27.78%`** | **`100.00%`** | `8,172 B` | `1.5` / `1.5` | **YES (Dominates All)** |

- **Honest Oracle Caveat**: Our `offline_oracle_upper_bound` selected a single fixed partition per workload (choosing pure `cache_only` on `N72_T0`, getting `27.08%`). On `N72_T0`, `causal_online_allocator` started hybrid and dynamically downgraded its plastic tensor `FP32 -> FP16 -> INT8_row` upon cache pressure, retaining both `63` durable slots and a `1,288 B` INT8 plastic fallback (`36.98%`), proving that mixed-precision hybrid storage strictly expands the 8 KiB Pareto frontier beyond static partitions.

---

## Stage E: Expanded 96-Entity Whitened Retrieval Qualification

- **Checkpoint & Depth Status**: Frozen `aleph_1b_100m` (`sha256: 1f226c60...`); `post_100m_local_checkpoint_present = false`; native adaptive-depth promotion remains **`HELD`** (not rerun on unchanged weak `100M` checkpoint).
- **Panel**: `96` strictly disjoint entities (`32` train / `32` calibration / `32` confirmation, `8` balanced classes) with hard near-neighbor negatives (same domain class, different entity; and same syntactic template, different entity). Frozen SE16 `shrinkage_whitening` ($\lambda = 0.05$) fitted strictly on the 32-pair train split.

| Representation / Storage Arm | Dim | Wire Bytes (32 items) | Evictions (`4096 B`) | Hard-Neg Gap | `AUROC` (All / Hard) | Entity MRR | Entity `R@1` / `R@3` | Packed `4096 B` `R@1` / Class | Equal-Cap `32`-Slot `R@1` / Class |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical token Jaccard baseline | — | — | — | `0.079` | — | `0.3848` | `25.0% / 40.6%` | — | `25.0%` lookup |
| Raw `aleph_1b_100m` cosine | `2048` | — | — | `0.004` | `0.501 / 0.523` | `0.0854` | `0.0% / 0.0%` | — | — |
| **Frozen whitened full** | **`2048`** | — | — | **`0.161`** | **`0.984 / 0.972`** | **`0.9115`** | **`84.4% / 100.0%`** | — | — |
| Whitened SVD compressed | `16` | `1,568 B` | `0` | `0.113` | `0.651 / 0.674` | `0.2627` | `15.6% / 25.0%` | `15.6% / 15.6%` | `15.6% / 15.6%` |
| Whitened SVD compressed | `32` | `2,080 B` | `0` | `0.116` | `0.726 / 0.741` | `0.2738` | `15.6% / 21.9%` | `15.6% / 18.8%` | `15.6% / 18.8%` |
| Whitened SVD compressed | `64` | `3,104 B` | `0` | `0.173` | `0.814 / 0.824` | `0.3851` | `25.0% / 34.4%` | `25.0% / 28.1%` | `25.0% / 28.1%` |
| Whitened SVD compressed | `128` | `4,032 B` (`5,152 B` eq) | `7` (`0` eq) | **`0.204`** | **`0.906 / 0.908`** | **`0.6090`** | **`50.0% / 62.5%`** | `40.6% / 46.9%` | **`50.0% / 53.1%`** |

- **Key Stage E Findings & Honest Confound Disclosure**:
  1. **Full `2048-d` whitened retrieval strongly outperforms lexical overlap** (`R@1 = 84.4%` vs `25.0%`, `MRR = 0.9115` vs `0.3848`) and discriminates cleanly against both same-class hard negatives (`AUROC = 0.9717`) and same-template hard negatives (`matched = 0.1784` vs `same_template_neg = 0.0163`).
  2. **Dimensional compression is the bottleneck, NOT INT8 quantization**: At `128-d`, packed INT8 equal-capacity retrieval matches float `128-d` (`50.0%` `R@1`), whereas compressing `2048-d -> 64-d` via 32-pair train SVD drops `R@1` from `84.4%` to `25.0%` because `32` training pairs span at most `64` principal directions.
  3. **Explicit Unseen-Class Confound Abstention**: Although `train_only_unseen_class_acc` measured `62.5%` in the JSON receipt, `cls_id = idx % 8` and `q_tpl = (idx + 1) % 4` share modulus `4`, so query template identity leaks `2` bits of `cls_id`. We therefore **explicitly abstain from claiming unseen-instance semantic generalization** from this metric.

---

## Reproducibility Commands

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se17_native/extract_se17_expanded_sem.py \
  --checkpoint <local_aleph_1b_100m_safetensors> \
  --tokenizer <local_smollm2_tokenizer_json> \
  --out-npz <local_scratch>/se17_aleph100m_sem96_cache.npz \
  --out-meta <local_scratch>/se17_aleph100m_sem96_meta.json --threads 2

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python experiments/se17_native/run_se17_campaign.py \
  --out-dir experiments/se17_native \
  --sem96-npz <local_scratch>/se17_aleph100m_sem96_cache.npz \
  --sem96-meta <local_scratch>/se17_aleph100m_sem96_meta.json \
  --confirm-seeds-file <local_se17_custody_seeds_json> \
  --threads 2 --train-steps 200

python experiments/se17_native/audit_se17_receipts.py \
  --dir experiments/se17_native \
  --confirm-seeds-file <local_se17_custody_seeds_json>

ruff check .
pytest research/agent_authority/test_generate.py tests/test_stable_erase.py \
  tests/test_se13_native.py tests/test_se14_native.py tests/test_se15_native.py \
  tests/test_se16_native.py tests/test_se17_native.py -v
```
