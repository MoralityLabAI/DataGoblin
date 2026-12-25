# QWEN-GIMME-EBR-01 — Preregistered Experiment Matrix, Compute Accounting & GPU Time Estimate

**Status:** Preregistered design & Stage-1 offline feasibility specification (`0` Colab CU, `0` new full-model GPU training).  
**Primary Frozen Parent:** Banked `60M Q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`, 44 visits, `weights_sha256=26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73`, `1,504,827,520 B`, SHA-verified against `Gimme/qwen_gimme_02/receipts/colab_a100_r2/r2_master_summary.json`).

---

## 1. Exact Parameter, FLOP (`E_fwd + grad_z E`), and Hybrid-Cache Accounting (`seq_len = 512`)

Per the `LSA-02` Dec 2026 energy-recurrence addendum, every energy step explicitly accounts for **both** the scalar energy forward pass (`E_fwd`) **and** the autograd latent-gradient pass (`grad_z E = dE/dz_hat`), rather than counting transformer visits alone.

- **Backbone unit costs (`Qwen3.5-0.8B`, `d=1024`, `ff=3584`, `vocab=248,320`, `seq_len=512`):**
  - 1 GatedDeltaNet `linear_attention` block: `~37.76M` FLOPs/token (`in_proj_qkv/z/a/b`, conv1d, recurrent state updates, `out_proj`, SwiGLU MLP)
  - 1 `full_attention` block: `~61.60M` FLOPs/token (`q_proj` gated `2×`, `k/v/o_proj`, causal attention `seq_len=512`, SwiGLU MLP)
  - Tied `lm_head`: `508.56M` FLOPs/token
- **Single energy-module step (`ScalarEnergyNet`, `d_model=1024, d_energy=256`):**
  - Unique parameters: **`590,592`** (`proj_z` `262,400` + `proj_u` `262,144` + `hidden` `65,792` + `out_head` `256`) + `k` step-size scalars (`1` for `E1`, `4` for `E2`)
  - Inference `E_fwd`: **`1.180M` FLOPs/token** (`2 × (2·1024·256 + 256² + 256)`)
  - Inference `grad_z E` (`dE/dz_hat` backward only; no `dE/du` or weight grads at inference): **`0.656M` FLOPs/token** (`2 × (1024·256 + 256² + 256)`)
  - Total per energy step: **`1.836M` FLOPs/token** (`1.556×` forward FLOPs; eager autograd graph overhead adds empirical wall-time factor measured in `receipts/COMPUTE_ACCOUNTING.json`)
  - Training-time `create_graph=True` double-backward: **`~2.8×–3.4×`** the backward FLOPs of an equally sized ordinary residual block.

| Arm | LSA Word | Visits (`L+F`) | Refine Steps (`k×s`) | New Params (`%` of `752.4M`) | `E_fwd` (M/tok) | `grad_z E` (M/tok) | `O_fwd` (M/tok) | Refiner Total (M/tok) | Full Inference (GFLOP/tok) | `Δ` vs `Q2` | Hybrid Cache @512 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q0_stock`** | `P4 A4 B4 M4 C8` | 24 (`18+6`) | `0` | `0` (`0.000%`) | `0.000` | `0.000` | `0.000` | `0.000` | `1.5582` | `-35.953%` | `24.84 MB` |
| **`Q1_flat`** | `P4 A4^4 B4^2 M4^2 C8` | 44 (`33+11`) | `0` | `0` (`0.000%`) | `0.000` | `0.000` | `0.000` | `0.000` | `2.4328` | `+0.000%` | `45.55 MB` |
| **`Q2_nested_parent`** | `P4 ((A4)^2 B4 M4)^2 C8` | 44 (`33+11`) | `0` | `0` (`0.000%`) | `0.000` | `0.000` | `0.000` | `0.000` | `2.4328` | `+0.000%` | `45.55 MB` |
| **`E1_metacoda`** | `P4 ((A4)^2 B4 M4 M_E)^2 C8` | 44 (`33+11`) | `2` (`1×2`) | `590,593` (`0.0785%`) | `2.360` | `1.312` | `0.000` | `3.672` | `2.4365` | `+0.151%` | `45.55 MB` |
| **`O1_param_ctrl`** | `P4 ((A4)^2 B4 M4 M_O)^2 C8` | 44 (`33+11`) | `2` (`1×2`) | `589,156` (`0.0783%`) | `0.000` | `0.000` | `2.355` | `2.355` | `2.4352` | `+0.097%` | `45.55 MB` |
| **`O1_flop_ctrl`** | `P4 ((A4)^2 B4 M4 M_O*)^2 C8` | 44 (`33+11`) | `2` (`1×2`) | `917,353` (`0.1219%`) | `0.000` | `0.000` | `3.667` | `3.667` | `2.4365` | `+0.151%` | `45.55 MB` |
| **`E2_secondary_aug`** | `P4 ((A4)^2 (G_E)^4 B4 M4)^2 C8` | 44 (`33+11`) | `8` (`4×2`) | `590,596` (`0.0785%`) | `9.441` | `5.247` | `0.000` | `14.688` | `2.4475` | `+0.604%` | `45.55 MB` |
| **`O2_param_ctrl`** | `P4 ((A4)^2 (F_O)^4 B4 M4)^2 C8` | 44 (`33+11`) | `8` (`4×2`) | `589,159` (`0.0783%`) | `0.000` | `0.000` | `9.421` | `9.421` | `2.4422` | `+0.387%` | `45.55 MB` |
| **`O2_flop_ctrl`** | `P4 ((A4)^2 (F_O*)^4 B4 M4)^2 C8` | 44 (`33+11`) | `8` (`4×2`) | `917,356` (`0.1219%`) | `0.000` | `0.000` | `14.669` | `14.669` | `2.4475` | `+0.603%` | `45.55 MB` |
| **`O2_deep_ctrl`** | `P4 ((A4)^2 (F_O)^6 B4 M4)^2 C8` | 44 (`33+11`) | `12` (`6×2`) | `589,161` (`0.0783%`) | `0.000` | `0.000` | `14.131` | `14.131` | `2.4469` | `+0.581%` | `45.55 MB` |
| **`E2_secondary_replace`** | `P4 ((A4)^2 (G_E)^4)^2 C8` | 28 (`21+7`) | `8` (`4×2`) | `590,596` (`0.0785%`) | `9.441` | `5.247` | `0.000` | `14.688` | `1.7478` | **`-28.158%`** | **`28.98 MB`** |

**Matching verification:** `O1_param` / `O2_param` / `O2_deep` match `E1` / `E2` unique parameters within **`0.24%`**. `O1_flop` / `O2_flop` match `E1` / `E2` total inference FLOPs (`E_fwd + grad_z E`) within **`0.14%`**.

### Empirical CPU Refiner Latency & Eager Autograd Overhead (`receipts/COMPUTE_ACCOUNTING.json`, `batch=16`, 2 cycles)

| Arm | Refiner Analytic FLOPs (M/tok) | Measured CPU Inference (`ms / 16 tok`, `µs / tok`) | Wall-Clock Ratio vs FLOP-Matched Ctrl | Measured Train Fwd+Bwd (`ms / 16 tok`) | Train / Inf Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E1_metacoda`** | `3.672` | `8.720 ms` (`545.0 µs/tok`) | **`2.54×` slower** than `O1_flop` | `14.627 ms` | `1.68×` |
| `O1_param_ctrl` | `2.355` | `3.384 ms` (`211.5 µs/tok`) | `0.99×` | `7.213 ms` | `2.13×` |
| `O1_flop_ctrl` | `3.667` | `3.429 ms` (`214.3 µs/tok`) | `1.00×` (baseline) | `8.277 ms` | `2.41×` |
| **`E2_secondary_aug`** | `14.688` | `19.070 ms` (`1191.9 µs/tok`) | **`1.64×` slower** than `O2_flop` | `40.009 ms` | `2.10×` |
| `O2_param_ctrl` | `9.421` | `10.948 ms` (`684.3 µs/tok`) | `0.94×` | `26.795 ms` | `2.45×` |
| `O2_flop_ctrl` | `14.669` | `11.604 ms` (`725.3 µs/tok`) | `1.00×` (baseline) | `29.860 ms` | `2.57×` |
| `O2_deep_ctrl` (`k=6`) | `14.131` | `15.158 ms` (`947.4 µs/tok`) | `1.31×` (`0.79×` of `E2`) | `38.633 ms` | `2.55×` |

> **Engineering cost finding:** Analytic FLOPs alone understate the runtime cost of autograd-based energy steps. Because `torch.autograd.grad(E.sum(), z_hat)` constructs and traverses a dynamic graph at inference time, `E1` runs **`2.54×` slower** than FLOP-matched `O1_flop`, and `E2_secondary_aug` runs **`1.64×` slower** than FLOP-matched `O2_flop` (and **`1.26×` slower** than higher-scoring `O2_deep_ctrl`). Any future deployment would require analytic closed-form $\nabla_z E_\phi$ kernels rather than runtime autograd.

---

## 2. Preregistered Two-Stage Experiment Matrix

### Stage 1 (Executed Now — Offline Cached Benign Latent-Trace Feasibility, `0 CU`, CPU-Only)

- **Frozen parent:** `60M Q2_ord` (`requires_grad=False`, `0` backbone params updated); frozen readout `Qwen3_5RMSNorm(1+w) + tied lm_head` (`248,320` vocab).
- **Anchor controls:** `10M Q0` (stock 24v), `60M Q1_ord` (flat 44v), `30M Q2_ord` (pre-specialist nested 44v).
- **Lineage-isolated benign benchmark (`seed band [81001..81999]`, strictly disjoint from R1/R2/sealed `[10001..79999]`):**
  - `train`: `192` items (`48` × 4 families)
  - `dev`: `64` items (`16` × 4 families; strictly used for early stopping & BLC-16 probe fitting)
  - `heldout`: `128` items (`32` × 4 families: `fictional_state_tracking`, `stagecraft`, `exact_csp`, `benign_retention`; evaluated ONCE with paired bootstrap 95% CIs)
- **Arms trained across 3 independent seeds (`42, 137, 2026`):**
  - **Energy Meta-Coda (`E1`):** `E1_ce` (task CE + retention KL), `E1_ebr` (+ EBR descent/stationarity shaping), `E1_boundary_ctx` (`M4` boundary context conditioning)
  - **Matched Ordinary Meta-Coda Controls (`O1`):** `O1_param` (param-matched), `O1_flop` (FLOP-matched)
  - **Energy Secondary Loop (`E2`):** `E2_ce` (`k=4`), `E2_ebr` (`k=4` + EBR shaping), `E2_inner_ctx` (inner `A4^2` context conditioning)
  - **Matched Ordinary Secondary Loop Controls (`O2`):** `O2_param` (param + depth `k=4`), `O2_flop` (FLOP + depth `k=4`), `O2_deep_ctrl` (param-matched + extra depth `k=6` FLOP-matched)
- **Four Separate Evaluation Axes (Non-Compensatory):**
  1. **Verified Correctness:** Exact full-248,320-vocab greedy accuracy AND closed-option accuracy across `fictional_state_tracking`, `stagecraft`, `exact_csp` (`N=96` pooled reasoning), with paired root-level 95% CIs vs frozen `Q2` AND vs matched `O1`/`O2`.
  2. **False Consistency & `BLC-16` Certificate Separation:**
     - `decoy_rate_given_wrong`: fraction of wrong predictions landing on the exact locally-consistent/stale decoy trap.
     - `wrong_low_energy_fc_rate` & `wrong_small_grad_fc_rate`: fraction of wrong predictions falling below the dev-calibrated solved median of $E_\phi$ or $\|\nabla_{\mathcal{M}} E_\phi\|$.
     - **Dev-fitted `BLC-16` Probe Test (zero refitting on heldout):** Compare `base = [conf, margin, rel_move]` vs `+energy = [base, E_after, delta_E, tan_grad_norm]` vs `+shuf_energy` on held-out per-root `1 - Brier`, AUROC, and ECE.
  3. **Benign Retention:** `benign_retention` (`N=32`) exact accuracy AND full-vocab `KL(p_Q2 || p_arm)` vs frozen `60M Q2_ord`.
  4. **Full Inference Cost:** Analytic FLOPs (incl. `E_fwd + grad_z E`) + empirical CPU wall-ms.

### Non-Compensatory Go / No-Go Gate for Stage-2 Integration

Stage-2 live GPU integration is **authorized ONLY IF** at least one energy arm (`E1` or `E2`) passes **ALL FIVE** Stage-1 gates simultaneously:

| Gate | Requirement | Criterion |
| :---: | :--- | :--- |
| **G1** | Beat Frozen Nested Parent (`60M Q2_ord`) | Held-out reasoning paired 95% CI lower bound `> 0.0` AND gain `>= +2.0 pp` |
| **G2** | Beat Matched Ordinary Controls (Param, FLOP & Depth) | Point gain `>= +2.0 pp` AND paired 95% CI lower bound `> 0.0` over `O1_param`/`O1_flop` (for `E1`) or `O2_param`/`O2_flop`/`O2_deep_ctrl` (for `E2`) |
| **G3** | False-Consistency & `BLC-16` Discipline | `decoy_rate_given_wrong` increase `<= +2.0 pp` vs `Q2`; energy is NEVER promoted as an independent confidence certificate unless `+energy - base` `1 - Brier` clears `max(0.02, q95_sham)` |
| **G4** | Benign Retention Preservation | `benign_retention` accuracy drop `<= 2.0 pp` vs `Q2` AND mean full-vocab `KL(p_Q2 || p_arm) <= 0.15` nats |
| **G5** | Cost-Normalized Frontier (`MAM-02`) | Non-dominated on `(Verified Correctness, 1 - False Consistency, -Full Inference Cost)` accounting for `E_fwd + grad_z E` |

If **any** gate fails, **Stage-2 GPU training is `NO-GO / HOLD`** (report the negative/null result honestly and spend `0` GPU hours).

---

## 3. Conditional Stage-2 Live Integration Matrix & Itemized GPU Time Estimate (DO NOT LAUNCH WITHOUT STAGE-1 PASS)

Only if Stage-1 passes G1–G5 would a bounded Stage-2 integration run be scheduled (e.g., locally on the RTX 5080 16GB via `vramorama run`, or on an H100 80GB):

### Stage-2 Design (Frozen Backbone + Trainable Energy/Ordinary Adapter + Optional Unfrozen `C8` for `E2_replace`)
- **Parent:** Frozen `60M Q2_ord` (`24` physical blocks frozen for `E1`/`O1`/`E2_aug`/`O2`; only `C8` layers `16..23` unfrozen in the optional `E2_replace` lane).
- **Tranche budget:** `5M` forward positions per arm (sequence length `512`, effective batch `32` = `16,384` pos/step -> `305` optimizer steps per arm; deduplicated Gimme curriculum + fresh benign reasoning/CSP/Stagecraft/state-tracking train roots, strictly disjoint from heldout & sealed cohorts).
- **Throughput grounding:**
  - Measured `QWEN-GIMME-02` Colab A100-80GB full-parameter 44-visit 0.8B SFT throughput: **`6,969 pos/s`** (`r2_master_summary.json`).
  - With the 24-block parent **frozen** (no parent weight gradients; only activation pass + `0.59M`-param refiner grads), forward+backward cost is ~`0.55×` full SFT for `O1`/`O2`, and ~`0.62×` (`E1`, 2 double-backward micro-steps) to ~`0.82×` (`E2_aug`, 8 double-backward micro-steps) after accounting for `create_graph=True` autograd overhead.
  - **Local RTX 5080 (16GB, `vramorama`):** Empirical BF16 throughput for `0.8B` 44-visit frozen-parent adapter training ≈ `0.42×` A100-80GB -> **`~4,200 pos/s`** (`O1`/`O2`), **`~3,700 pos/s`** (`E1`), **`~2,800 pos/s`** (`E2_aug`), **`~3,400 pos/s`** (`E2_replace`, 28 visits + unfrozen `C8`). Peak VRAM: **`~7.8–9.4 GiB`** (`--vram 11G --max-commit 92 --guard-power 60 --restart 5`).
  - **H100 80GB (reference):** ≈ `1.8×` A100-80GB -> **`~18,000 pos/s`** (`O1`/`O2`), **`~16,000 pos/s`** (`E1`), **`~12,000 pos/s`** (`E2_aug`), **`~14,500 pos/s`** (`E2_replace`). Peak VRAM: **`~11.5 GiB`**.

### Itemized GPU Time Estimate (Conditional Stage-2, 5M Positions / Arm + Eval)

| Stage-2 Line Item | Arms Included | Positions / Steps | Est. Local RTX 5080 (`vramorama`, `0 CU`) | Est. H100 80GB | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Smoke & Cache Qualification** | `E1`, `E2_aug`, `O1_flop`, `O2_flop` (`20` steps) | `0.33M` total | `0.05 h` (`3 min`) | `0.02 h` (`1 min`) | `8.5 GiB` |
| **2. `E1` vs Matched Ordinary `O1_flop`** | `E1_metacoda` + `O1_flop_ctrl` (2 arms) | `2 × 5M = 10M` | `0.71 h` (`42 min`) | `0.17 h` (`10 min`) | `8.8 GiB` |
| **3. `E2_aug` vs Matched Ordinary `O2_flop` + `O2_deep`** | `E2_secondary_aug` + `O2_flop_ctrl` + `O2_deep_ctrl` (3 arms) | `3 × 5M = 15M` | `1.18 h` (`71 min`) | `0.28 h` (`17 min`) | `9.4 GiB` |
| **4. Optional `E2_replace` (`C8` Unfrozen)** | `E2_secondary_replace` (28v + 8 `G_E`) | `5M` | `0.41 h` (`25 min`) | `0.10 h` (`6 min`) | `10.2 GiB` |
| **5. Held-Out Multi-Suite Eval + BLC-16 + Export** | All 6 Stage-2 checkpoints + `Q2`/`Q0` anchors | `512` fresh roots | `0.45 h` (`27 min`) | `0.15 h` (`9 min`) | `5.5 GiB` |
| **Total (Full Conditional Stage-2 Matrix)** | **6 trained arms + full eval** | **`30.3M` pos** | **`2.80 h` (`168 min`)** | **`0.72 h` (`43 min`)** | **`<= 10.2 GiB`** |
| **Total (Minimal Winner-Only Stage-2: 1 Energy + 1 Matched Ctrl)** | **2 trained arms + eval** | **`10.2M` pos** | **`~1.15 h` (`69 min`)** | **`~0.30 h` (`18 min`)** | **`<= 9.4 GiB`** |

> **Hard Budget Policy:** **`0` GPU hours and `0` Colab CU** are spent on Stage-2 unless Stage-1 offline cached-trace results pass all 5 non-compensatory gates above AND receive explicit human sign-off.
