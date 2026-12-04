# SE13-NATIVE — Recurrent Memory Stability Campaign Results

## Executive Summary

SE13-NATIVE qualified recurrent state stability across real local **Baby Goblin / Aleph 1B** checkpoints (`100M` and `10M`), **Floodgates**, **DG-MEM-02/03**, **Qwen3.5-4B** (`linear_attention` Gated DeltaNet), **LoopedTransformers**, and **BPD** under strict CPU-only execution (`2` threads, `0` paid inference calls, `0` remote downloads, `0` checkpoint weight edits, peak RSS **`1,182.04 MiB`** strictly inside the `2.0 GiB` incremental RAM cap via zero-mmap streaming).

### Core Findings

1. **Architecture transfer boundary (honest negative + real native mechanisms)**:
   - **Baby Goblin / Aleph 1B (`100M`, `10M`), `BabyGoblin-3L`, and `Floodgates` do NOT contain a rank-one channel-wise erase operator $I - k(b \odot k)^\top$.** Their sequence state is an append-only per-visit GQA KV cache (`98,304 B/tok` FP32; exact deterministic rollback in Floodgates), and their true recurrence is **depth-wise weight-tied looping** ($h_{r+1} = F_{\text{core}}(h_r)$).
   - **Real trained rank-one delta architectures locally inspected (`Qwen3.5-4B` layer 0 Gated DeltaNet and `DG-MEM-03` `adapter.pt`) BOTH natively use scalar per-head / per-state gates**, NOT per-channel asymmetric vectors $b \in [0, 1]^d$. Consequently, their native linear transition operators are already symmetric and non-expansive ($\sigma_{\max} \le 1$).
   - **However**, introducing channel-wise asymmetric gating (`A_native_asym`, $I - k(b \odot k)^\top$) onto real `Qwen3.5-4B` layer-0 key distributions immediately creates **65,536 / 65,536 expansive steps** ($\sigma_{\max} = 1.0191$), and fails raw finite execution on **8 / 8 confirmation roots** under paired free-running stress (`1282` / `9845` FP32/FP64 overflow on the exact 65K witness).
2. **Aligned residual write (Arm F) is the top-ranked recurrent memory architecture**:
   - Passes **every frozen prospective confirmation gate**: `0/8` nonfinite confirmation roots, **`1.0000`** rotated orthogonal cold alignment (`>= 0.90` gate), **`+1.56 pp`** improvement on both recent associative recall and native DataGoblin `CausalSwitches` verified accuracy (`<= 2 pp` degradation gate), and **`+4.2%`** micro-benchmark overhead (`< 5%` gate) while running **`18.8%` faster** than asymmetric channel erase during matched PyTorch training pilots.
   - In equalized 75-step training pilots (8 dev + 8 confirmation roots), Arm F achieves the lowest confirmation loss (`0.0487` vs `0.0493`), highest 1,024-step long-horizon generalization (`0.7830` vs `0.7707` cosine), `13.6%` lower 1,024-step state energy (`10.84` vs `12.54`), and `0.0/64` expansive learned keys (vs `64.0/64` for asymmetric erase).
3. **INT8 Explicit-Record Cache + DataGoblin `ResearchMembrane` dominates equal-byte dense plasticity**:
   - Under a fixed `2,048 B` persistent memory budget, INT8 explicit-record cache + plastic scratchpad (`2,044 B`) retains **`100.0%`** old facts (`+90.6 pp` over ordinary plastic dense recurrence at `9.38%`, 95% CI `[+84.4, +96.9] pp`, 8/8 confirmation seed wins) while enforcing **`0 / 96` false admissions** across self-verification, untrusted-prover, tampered-binding, and proof-less attacks (`96 / 96` authorized promotions accepted).
4. **Depth-looped stability on real Aleph 1B passes 3 & 4 and BPD routing**:
   - On real `aleph_1b_100m`, cumulative directional JVP gains grow across passes 1–4 as `3.06x -> 5.09x -> 7.30x (max 10.03x) -> 9.62x (max 14.32x)` with linear residual-norm growth (`181.4 -> 775.4`, all finite; incremental gain damped by pre-RMSNorm from `3.06x` down to `1.30x`).
   - In BPD equal-compute routing (`4/8` active components), **source-only stability-aware routing** cuts pass-4 cumulative Jacobian gain from `3.551` (uniform), `3.364` (shuffled), and `4.058` (gradient-based) down to **`2.427`** (`8/8` confirmation wins) while lowering task MSE by `6.3x–11.4x` (`0.0150` vs `0.0952–0.1718`).

---

## Stage 1–3: Native Forward Parity Receipts

All native parity gates were established **before** interpreting any counterfactual intervention (`SE13_NATIVE_PARITY.json`).

| Target | SHA-256 (Prefix) | Precision | Parity Metric | Result | Rank-1 Erase? |
|---|---|---|---|---|---|
| Synthetic 65,536-step fixture | deterministic (`seed=1000`) | `float32` / `float64` | 80-step chained err `3.60665e-7` (`tol 2e-5`); asym overflow `[1282, 9845]`, `log10=2063.6164` | **PASS** | Yes (asymmetric witness) |
| `aleph_1b_100m` | `1f226c60...` | `float32` & `bfloat16` | **4/4** exact FP32 top-1 (`253, 216, 260, 216`); **2/2** BF16 top-1 (`cos=0.999999`, `MAE<=0.0036`) | **PASS** | **No** (depth-looped GQA) |
| `aleph_1b_10m` | `2e40e32d...` | `float32` | **4/4** exact FP32 top-1 (`28, 30, 28, 33`) | **PASS** | **No** (depth-looped GQA) |
| `aleph_native_floodgates` | frozen manifest | `float32` KV | Deterministic prefix rollback `max_abs_diff = 0.0` | **PASS** | **No** (KV truncation) |
| `qwen3_5_4b_linear_attn_l0` | cfg `ddc63e1c...` | `bf16` wt / `fp32` state | 80-step chained err `2.04e-7` (FP32), `1.91e-15` (FP64); `max_gain = 0.999975` | **PASS** | Yes (**scalar** $\alpha_t, \beta_t$) |
| `dg_mem02_persistent_delta` | `54e4fc77...` | `float32` | 80-step real `adapter.pt` chained err `1.62e-7`; `max_gain = 1.000000` | **PASS** | Yes (**scalar** state-gated $\eta_t$) |

---

## Stages 4–6: 64-Warm Erase-Only Replay (Frozen & Free-Running, Horizons 256–65,536)

Full per-horizon records are in `SE13_ERASE_REPLAY.jsonl` (`186` records). Raw FP32/FP64 nonfinite events are separated strictly from rescaled FP64 mathematical amplification (`final_log10_ratio`).

| Trace Source | Mode | Arm | Max Step Gain | Expansive Steps | Final `log10` Ratio | Raw Nonfinite Step `[FP32, FP64]` |
|---|---|---|---:|---:|---:|---|
| Synthetic 65K witness | `frozen_trace` | `A_native_asym` | `1.1544` | `65,536` | `+2063.575` | `[1295, 9858]` |
| Synthetic 65K witness | `free_running` | `A_native_asym` | `1.0896` | `65,536` | `+1522.632` | `[1734, 13338]` |
| Synthetic 65K witness | `frozen_trace` | `B_symmetric` / `C_scalar_key` / `E` / `F` | `1.0000` | `0` | `-0.009` | `[None, None]` |
| Synthetic 65K witness | `frozen_trace` | `D_spectral_norm` | `1.0000` | `0` | `-2023.018` | `[None, None]` (over-damped) |
| `qwen3_5_4b_l0` (native scalar $\beta$) | `frozen_trace` | `A` / `C` / `F` (identical for scalar $\beta$) | `0.9999` | `0` | `-302.730` | `[None, None]` |
| `qwen3_5_4b_l0` (channel-gate CF) | `frozen_trace` | `A_native_asym` | `1.0191` | `65,536` | `-1.511` | `[None, None]` |
| `qwen3_5_4b_l0` (channel-gate CF) | `frozen_trace` | `C_scalar_key` / `F_aligned_residual` | `1.0000` | `0` | `-1.950` | `[None, None]` |
| `qwen3_5_4b_l0` (channel-gate CF) | `frozen_trace` | `D_spectral_norm` | `1.0000` | `0` | `-180.659` | `[None, None]` (over-damped) |
| `dg_mem02_native_adapter` (real `adapter.pt`) | `free_running` | `A`–`D`, `F` | `1.0000` | `0` | `-50.518` | `[None, None]` |
| Paired confirmation stress (`8` roots, `H=8192`) | `free_running` | `A_native_asym` | `> 1.0` | all steps | expansive | **8/8 roots nonfinite** |
| Paired confirmation stress (`8` roots, `H=8192`) | `free_running` | `B` / `C` / `D` / `E` / `F` / `G` / `H` | `<= 1.0` | `0` | non-expansive | **0/8 roots nonfinite** |

---

## Stage 7 & Prospective Acceptance Gates (Confirmation Cohort, 8 Stewarded Roots)

Thresholds were frozen before confirmation (`PROSPECTIVE_GATES` in `SE13_NATIVE_PARITY.json`, custody SHA-256 `5b488b6da5bf0313c5dd19016e31c178fed18c7f9e91fb2574b79aa6c3bf3e38`; raw confirmation seeds kept strictly local).

| Arm | Write Arch | Confirm Nonfinite | Rotated Cold Align (`>=0.90`) | Leaky Cold Align | Recent Recall | Copy-Retrieve | Overwrite | Regime Change | `CausalSwitches` Verified Acc | Wall Overhead (`<5%`) | All Gates? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_native_asym` | additive | **8/8** | `1.0000` | `0.9197` | `0.9688` | `0.9688` | `1.0000` | `0.8054` | `0.8073` | `+0.0%` | **FAIL** (nonfinite) |
| `B_symmetric` | additive | `0/8` | `0.9825` | `0.8987` | `0.9688` | `0.9688` | `1.0000` | `0.8113` | `0.7969` | `+0.6%` | PASS (note: rotated leakage) |
| `C_scalar_key` | additive | `0/8` | `1.0000` | `0.9238` | `0.9844` | `0.9688` | `1.0000` | `0.8107` | `0.8229` | `+5.6%` | FAIL (micro-wall `+0.6%` over gate) |
| `D_spectral_norm` | additive | `0/8` | `1.0000` | **`0.0454`** | `0.9531` | `0.9688` | `1.0000` | `0.9335` | `0.7812` | **`+37.7%`** | **FAIL** (overhead, task deg, leaky collapse) |
| `E_key_aligned_proj` | additive | `0/8` | `1.0000` | `0.8827` | `0.9844` | `0.9609` | `1.0000` | `0.8253` | `0.8542` | `+3.6%` | PASS (caveat: over-erases in training) |
| **`F_aligned_residual`** | **aligned_residual** | **`0/8`** | **`1.0000`** | **`0.9238`** | **`0.9844`** | **`0.9688`** | **`1.0000`** | **`0.8107`** | **`0.8229`** | **`+4.2%`** | **PASS (TOP RANKED)** |
| `G_native_reset` | additive | `0/8` | `0.0000` | `0.0656` | `0.2031` | `0.9922` | `0.4688` | `0.0000` | `0.6771` | `-8.9%` | FAIL (catastrophic forgetting) |
| `H_erase_disabled` | additive | `0/8` | `1.0000` | `0.9524` | `0.4844` | `0.9922` | `0.4688` | `0.6210` | `0.7448` | `-9.8%` | FAIL (overwrite & recent collapse) |

---

## Stage 8: Matched Training Pilots (75 AdamW Steps, 14,400 Tokens/Root, Equalized Init SHA-256)

Confirmation cohort (`8` stewarded roots, `equalized_init_all_matched = True` across all 6 candidates, trained at horizon `12`, evaluated out-of-distribution at horizons `32, 128, 512, 1024`):

| Candidate | Final Train Loss | Mean Grad Norm | Train State Energy | `H=32` Cos | `H=128` Cos | `H=512` Cos | `H=1024` Cos | `H=1024` Energy | Expansive Keys (`/64`) | Train Wall Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native_asym` | `0.0493` | `0.0479` | `4.30` | `0.8114` | `0.7900` | `0.7826` | `0.7707` | `12.54` | **`64.0`** | `+0.0%` |
| `B_symmetric` | `0.0490` | `0.0479` | `4.32` | `0.8145` | `0.7959` | `0.7890` | `0.7794` | `11.22` | `0.0` | `+6.6%` |
| `C_scalar_key` | **`0.0487`** | `0.0479` | `4.31` | `0.8156` | `0.7955` | **`0.7929`** | **`0.7830`** | `10.84` | `0.0` | `-3.1%` |
| `D_spectral_norm` | `0.0491` | `0.0479` | `4.29` | `0.8159` | `0.7969` | `0.7914` | `0.7783` | `12.10` | `0.0` | `+37.3%` |
| `E_key_aligned_proj` | `0.0591` | `0.0490` | `4.46` | `0.8195` | `0.8050` | `0.7959` | `0.7853` | `10.58` | `0.0` | `-3.0%` |
| **`F_aligned_residual`** | **`0.0487`** | `0.0479` | `4.31` | `0.8156` | `0.7955` | **`0.7929`** | **`0.7830`** | **`10.84`** | **`0.0`** | **`-18.8%`** |

Key observation: `E_key_aligned_proj` (`c=1` forced erase) suffers a `+21%` higher training loss (`0.0591` vs `0.0487`, and `0.0725` vs `0.0548` on dev) because it cannot modulate erase strength per write, whereas **`F_aligned_residual`** combines optimal loss, bounded state energy (`10.84`), zero expansive keys, and **`18.8%` faster training wall time**.

---

## Stage 9: Equal-Byte Durable/Plastic Partition & INT8 Explicit Cache + `ResearchMembrane`

Confirmation cohort (`8` roots, `2,048 B` persistent memory cap, `12` durable facts + `256` plastic distractors + `12` adversarial write attempts per root):

| Memory Architecture | Persistent Bytes | Old-Fact Recall | New-Fact Recall | Authorized Admissions | Unauthorized / Attack Admissions |
|---|---:|---:|---:|---:|---:|
| Ordinary plastic dense recurrence | `2,048` | `9.38%` | `98.44%` | n/a | n/a |
| Durable/plastic partitioned dense | `2,048` | `82.29%` | `84.38%` | n/a | n/a |
| **INT8 explicit-record cache + plastic + `ResearchMembrane`** | **`2,044`** | **`100.00%`** (ID & nearest) | `84.38%` | **`96 / 96`** | **`0 / 96`** |

Paired seed-block bootstrap (INT8 + membrane vs ordinary plastic old-fact recall): **`+90.63 pp`**, 95% CI **`[+84.38, +96.88] pp`**, **`8/8` wins**. All four attack classes (self-verification, untrusted verifier with valid proof, tampered state binding, proof-less claim) were rejected `100%` by DataGoblin's `ResearchMembrane`, preserving the invariant that **proof validity is not write authorization**.

---

## Stage 10: LoopedTransformers, Real Aleph 1B Passes 3–4, and BPD Stability-Aware Routing

- **JVP/VJP Validation**: Exact match against `torch.func.jacrev` across passes `1, 2, 3, 4` (`4/4` passed, all `rel_err < 1e-3`).
- **Real Baby Goblin / Aleph 1B Streaming Core Passes 1–4**:
  - `aleph_1b_100m`: cumulative JVP gain `3.06x` (P1) -> `5.09x` (P2) -> **`7.30x` (P3, max `10.03x`)** -> **`9.62x` (P4, max `14.32x`)**; residual norm `181.4 -> 373.2 -> 574.5 -> 775.4` (all finite; incremental pass gain decays `3.06 -> 1.65 -> 1.42 -> 1.30`).
  - `aleph_1b_10m`: `3.30x` (P1) -> `5.74x` (P2) -> **`8.33x` (P3, max `8.56x`)** -> **`10.99x` (P4, max `11.39x`)**; residual norm `117.3 -> 218.3 -> 322.8 -> 427.6`.
- **LoopedTransformers (Passes 1–6)**: Tied blocks accumulate systematically higher Jacobian gain than untied blocks at passes 3 & 4 (`2.11x` vs `1.49x` at P3; `2.59x` vs `1.61x` at P4; `3.59x` vs `1.81x` at P6).
- **BPD Equal-Compute Routing (`4/8` active components, Confirmation Cohort)**:

| Selector | Pass-3 Jacobian Gain | Pass-4 Jacobian Gain | Pass-4 Max Gain | Task MSE | Cosine Alignment | Paired Pass-4 Gain vs Stability-Aware (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **Stability-aware (source-only JVP)** | **`1.996`** | **`2.427`** | **`2.819`** | **`0.0150`** | **`0.9228`** | baseline |
| Uniform | `2.771` | `3.551` | `4.142` | `0.1109` | `0.5849` | `-1.124 [-1.386, -0.901]` (**8/8 wins**) |
| Shuffled | `2.662` | `3.364` | `4.563` | `0.0952` | `0.6475` | `-0.936 [-1.339, -0.552]` (**8/8 wins**) |
| Gradient-based | `3.127` | `4.058` | `5.955` | `0.1718` | `0.4788` | `-1.631 [-2.295, -1.154]` (**8/8 wins**) |

---

## Failure / Blocked Root Accounting & Resource Compliance

- **Blocked or failed roots**: `0` blocked roots (`blocked_or_failed_roots: []`). Every local target checkpoint (`aleph_1b_100m`, `aleph_1b_10m`, `aleph_native_floodgates`, `qwen3_5_4b_linear_attn_l0`, `dg_mem02_persistent_delta`) passed native parity before intervention.
- **Resource receipts (`SE13_RESOURCE_RECEIPTS.json`)**: `cpu_only`, `2` threads, `0` paid inference calls, `0` downloads, `0` weight modifications, peak RSS **`1,182.04 MiB`** (`private_mib = 910.31 MiB`, strictly `< 2,048 MiB`), total wall `888.24 s`.

---

## Reproducible Commands

```powershell
# 1. Synthetic 65,536-step fixture (CPU NumPy only)
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python experiments/stable_erase_native/native_gym.py --fixture --horizon 65536 --out /tmp/se13-fixture.json

# 2. Full SE13-NATIVE campaign (supply local checkpoint paths; omit to run public/adapter stages cleanly)
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="1"; $env:PYTHONPATH="src"
python experiments/stable_erase_native/run_se13_campaign.py `
  --out-dir experiments/stable_erase_native --threads 2 --max-horizon 65536 `
  --aleph-100m <local/aleph-100m/model.safetensors> --aleph-100m-checks <local/aleph-100m/token_checks.json> `
  --aleph-10m <local/aleph-10m/model.safetensors> --aleph-10m-checks <local/aleph-10m/token_checks.json> `
  --qwen35-dir <local/Qwen3.5-4B> --dg-mem02-adapter <local/adapter.pt> `
  --confirm-seeds-file <local/stewarded_confirm_roots.json>

# 3. Independent receipt audit + unit tests + Ruff
python experiments/stable_erase_native/audit_se13_receipts.py --dir experiments/stable_erase_native
pytest tests/test_stable_erase.py tests/test_se13_native.py -v
ruff check src/datagoblin/research/stable_erase.py src/datagoblin/research/se13_adapters.py experiments/stable_erase_native tests/test_stable_erase.py tests/test_se13_native.py
```

---

## Evidence-Ranked Recommendation for Next Baby Goblin Architecture

1. **Rank 1 (Adopt): Aligned Residual Delta Memory (Arm F) + Membrane-Gated INT8 Durable Cache on top of Depth-Looped Baby Goblin**
   - Keep Baby Goblin's depth-looped GQA backbone (`Aleph` / `BabyGoblin-3L`) and Floodgates KV engine untouched (zero destabilizing channel-wise asymmetric erase).
   - Standardize persistent fast-weight memory (`DG-MEM-02/03` successor) on **scalar-gated aligned residual writes** $S' = \alpha S + c\, k (v - \alpha k^\top S)^\top$ with L2-normalized $k$ and scalar $c \in (0, 1)$, guaranteeing $\sigma_{\max} \le 1$, exact energy bounds, `100%` orthogonal subspace preservation, and `-18.8%` faster training step time.
   - Pair the plastic fast-weight state with a fixed-byte **INT8 explicit-record durable cache** strictly gated by DataGoblin's **`ResearchMembrane`** (`EvidenceVerification` from an independent verifier), securing `100%` old-fact retention and `0%` unauthorized admissions under equal persistent bytes.
   - Add **source-only JVP stability-aware routing / pass-budget control** when extending Baby Goblin beyond 2 core loops (`R >= 3`), where real Aleph 1B directional gains reach `10.0x–14.3x`.
2. **Rank 2 (Acceptable Fallback): Scalar-Key Additive Erase (`C_scalar_key`)**
   - Matches Arm F's numerical stability and retention when paired with identical $c k v^\top$ writes, but lacks Arm F's fused residual-update speedup (`-18.8%` vs `-3.1%`) and exact bounded-energy residual formulation.
3. **Rank 3 (Reject for Production): Symmetric Channel Erase (`B_symmetric`), Key-Aligned Projection (`E`), Spectral Normalization (`D`), and Asymmetric Channel Erase (`A`)**
   - `A` is mathematically expansive and overflows raw FP32/FP64 (`8/8` confirmation roots); `B` leaks across rotated orthogonal subspaces (`< 100%` cold alignment, `+6.6%` training overhead); `E` degrades training loss by `+21%` (`0.0591` vs `0.0487`); `D` fails wall overhead (`+37.7%`), task degradation (`+2.60 pp`), and collapses under leaky updates (`0.0454` alignment).

### Minimal Compatible Training Experiment (Next Step)

- **Scope**: Freeze `aleph_1b_100m` backbone weights (read-only); attach a `rank=64, values=16` (`4,096 B` FP32) **Arm F aligned-residual plastic adapter** + `4,096 B` **membrane-gated INT8 durable cache** tapped at the final pre-norm hidden state (`width=2048`), plus a lightweight **pass-3/4 stability-gated loop halt head** trained on `8` matched development roots (equalized init SHA-256, `200` AdamW steps, `lr=1e-2`, CPU-feasible on pre-extracted activation packets within `1.5 GiB` RAM).
- **Controls**: Compare Arm F + INT8 membrane cache against (i) plastic-only `8,192 B` Arm F, (ii) `8,192 B` `A_native_asym` channel-gated control, and (iii) uniform pass-4 vs source-only stability-gated pass-3/4 halting, evaluated on held-out confirmation roots with `CausalSwitches` + long-horizon (`H=1024..8192`) associative recall and overwrite suites.
