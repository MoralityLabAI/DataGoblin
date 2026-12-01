# SE14-NATIVE — Frozen Aleph Memory Integration and Certified Adaptive Depth

## Executive Summary

SE14-NATIVE builds on DataGoblin PR #225 (`72d3db95ddd04b02e4b35bd9a7a572d66300a31d`) and reuses `KC-GYM-01` (`MoralityLabAI/SelfModels@5c6ebaf639f116d5516d01811e720c8044588e7f`). All experiments ran **CPU-only on 2 threads**, with **zero paid inference**, **zero model downloads**, **frozen `aleph_1b_100m` backbone weights**, **native Floodgates KV semantics intact**, **variable-depth KV modifications excluded**, and **zero runtime promotion**.

Peak memory stayed strictly below the `1.5 GiB` (`1,536 MiB`) cap across both isolated phases:
- **Frozen `aleph_1b_100m` extraction subprocess**: peak RSS **`686.44 MiB`** (`0.67 GiB`), `4/4` exact native `R=2` top-1 parity; all backbone tensors released on process exit before adapter training.
- **SE14 training, evaluation, Jacobian & halting campaign**: peak RSS **`702.36 MiB`** (`0.69 GiB`).

All prospective acceptance gates passed (`all_acceptance_gates_passed = true`; independent audit **`9/9 PASS`**), while explicitly documenting two critical negative/safety findings that block premature runtime promotion.

---

## 1. Qualification

- **`research/agent_authority/` Ruff repair**: Fixed all **5 existing Ruff violations** (`I001` in `generate.py`; `I001` + 3× `E501` in `test_generate.py`) with zero behavior change (`2/2` tests pass; full-repo `ruff check .` passes with `0` errors).
- **SE13 reproduction**: Reproduced `native_gym.py --fixture --horizon 65536` (`PASS_REPLAY`, 80-step chained error `3.60665e-7 <= 2e-5`, asymmetric overflow `[1282, 9845]` FP32/FP64) and independent SE13 audit (`10/10 PASS`).
- **Frozen `aleph_1b_100m` width-2048 extraction**: Checkpoint SHA-256 `1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991` (`3,997,421,432 B`), `16` tokenized prompts (max context `11` tokens `<= 2048` native limit), passes `0..4` cached locally (outside git), `4/4` native `R=2` top-1 parity, `all_hidden_finite = true`, extraction wall `589.687 s`.
- **Dimension separation**: Sequence context length (`<= 11 <= 2048`), recurrent depth (`R in {1, 2, 3, 4}`), and memory-update horizon (`H in {1024, 2048, 4096, 8192}`) are strictly separated throughout.

---

## 2. Matched Memory Training (200 AdamW Steps, 8 Dev + 8 Frozen Confirmation Roots)

All four width-2048 adapters were trained for `200` AdamW steps (`28,800` tokens/root, shared frontend init SHA-256 per seed) on eight matched development roots (`201..208`) and a separately frozen eight-root confirmation cohort (custody commitment SHA-256 `3591f00...` recorded in `SE14_MEMORY_TRAINING.json`; raw confirmation seeds kept local). Where additive writes coincide (`write = c k v^T`), Stage 8 Arm C and Arm F are treated as equivalent mathematical controls.

### Persistent State vs Trainable Parameter & Optimizer Accounting

| Architecture | Plastic State | Durable INT8 Cache | Total Persistent State (`<= 8,192 B`) | Trainable Params (FP32) | AdamW Optimizer State (`m+v`) |
|---|---:|---:|---:|---:|---:|
| `existing_scalar_aligned` | `8,192 B` (`128x16`) | `0 B` | **`8,192 B`** | `148,819` (`595,276 B`) | `1,190,552 B` |
| `arm_f_plastic_only` | `8,192 B` (`128x16`) | `0 B` | **`8,192 B`** | `157,072` (`628,288 B`) | `1,256,576 B` |
| **`arm_f_hybrid_int8`** | `4,096 B` (`64x16`) | `4,088 B` (`39` slots) | **`8,184 B`** | `144,720` (`578,880 B`) | `1,157,760 B` |
| `asym_erase_stress_control` | `8,192 B` (`128x16`) | `0 B` | **`8,192 B`** | `157,072` (`628,288 B`) | `1,256,576 B` |

`arm_f_hybrid_int8` durable cache breakdown inside `4,096 B`: `32 B` header + `39` slots × `104 B/slot` (`64 B` INT8 key + `16 B` INT8 value + `8 B` FP32 scales + `4 B` int32 index + `12 B` epoch & receipt-prefix metadata) = **`4,088 B`**.

### Confirmation Training & Horizon Evaluation (`H = 1024, 2048, 4096, 8192`)

| Arm | 200-Step Loss | Train Wall / Root | Nonfinite Cells (`/32`) | `H=1024` Dur / Rec | `H=2048` Dur / Rec | `H=4096` Dur / Rec | `H=8192` Dur / Rec | `H=8192` Rot / OW / Reg | `H=8192` `CausalSwitches` | `H=8192` Eval Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `existing_scalar_aligned` | `0.0203` | `15.73 s` | `0/32` | `0.083 / 0.656` | `0.063 / 0.266` | `0.104 / 0.250` | `0.073 / 0.203` | `1.00 / 1.00 / 0.997` | `0.8555` | `0.795 s` |
| `arm_f_plastic_only` | `0.0213` | `16.66 s` | `0/32` | `0.083 / 0.406` | `0.083 / 0.250` | `0.094 / 0.141` | `0.063 / 0.078` | `1.00 / 1.00 / 0.998` | `0.8555` | `0.755 s` |
| **`arm_f_hybrid_int8`** | `0.0227` | `17.42 s` | **`0/32`** | **`1.000 / 0.578`** | **`1.000 / 0.313`** | **`1.000 / 0.203`** | **`1.000 / 0.266`** | **`1.00 / 1.00 / 0.997`** | **`1.0000`** | **`0.682 s`** |
| `asym_erase_stress_control` | `0.0214` | `19.97 s` | **`24/32`** | `0.104 / 0.406` | `0.104 / 0.203` (NF) | `0.073 / 0.156` (NF) | `0.073 / 0.125` (NF) | `1.00 / 1.00 / 0.998` | `0.8555` | `0.862 s` |

- **Paired seed-block bootstrap at `H = 8192` (confirmation)**:
  - `arm_f_hybrid_int8` vs `arm_f_plastic_only` durable recall: **`+93.75 pp`**, 95% CI `[+90.63, +97.92] pp` (`8/8` wins).
  - `arm_f_hybrid_int8` vs `existing_scalar_aligned` durable recall: **`+92.71 pp`**, 95% CI `[+86.46, +96.88] pp` (`8/8` wins).
  - `arm_f_hybrid_int8` vs `arm_f_plastic_only` recent recall: **`+18.75 pp`**, 95% CI `[+9.38, +28.13] pp` (`6` wins, `2` ties, `0` losses).
  - `arm_f_hybrid_int8` vs `arm_f_plastic_only` `CausalSwitches` verified accuracy: **`+14.45 pp`**, 95% CI `[+10.55, +18.36] pp` (`8/8` wins).
- **`ResearchMembrane` security**: **`384 / 384`** authorized promotions accepted and **`0 / 384`** unauthorized/attack admissions on confirmation (and `384/384` true, `0/384` false on development).
- **Timing separation**: Backbone extraction + pass-4 inference costs **`16.50 s/prompt`** (`589.69 s` total for 16 prompts), whereas adapter-only `H = 8192` evaluation takes **`0.682 s`** (`~4.1%` of single-prompt pass-4 backbone forward time).

---

## 3. Complete Recurrent Stability & BPD Routing

We separated the **frozen linear erase gain** $\sigma_{\max}(I - \eta k k^\top)$ from the **full nonlinear state-dependent Jacobian** $\sigma_{\max}(\partial S_{t+1} / \partial S_t)$ including derivatives $\partial \eta / \partial S$ through $\|k^\top S\|$ and $\|v - k^\top S\|$. JVP/VJP matched explicit `torch.func.jacrev` on `6/6` validation checks (`rel_err <= 1e-3`). All directional/finite-restart JVP values are recorded explicitly as lower-bound **estimates**, not guaranteed global spectral upper bounds.

| State-Gate Regime | Gate Slope on State Norms | Frozen Erase Gain (Max) | Full State-Dep Jacobian (Exact Max / Mean) | Full Jacobian Expansive Steps | Cumulative Trajectory JVP Est (Mean / Max) |
|---|---:|---:|---:|---:|---:|
| `calm_trained_gate` | `0.5` | `1.0000` | `1.0000` / `1.0000` | `0 / 64` (`0.0%`) | `0.7687` / `0.8345` |
| **`sharp_state_sensitive_gate`** | `4.0` | `1.0000` | **`1.5296`** / **`1.1247`** | **`38 / 64` (`59.4%`)** | **`1.1147` / `1.1858`** |

**Critical Safety Finding**: Even when the frozen linear erase operator is strictly non-expansive ($\sigma_{\max} = 1.0$), sharp state-norm sensitivity in scalar gates $\eta(x, \|k^\top S\|, \|v - k^\top S\|)$ induces expansive full-Jacobian steps (`59.4%` expansive, max `1.530`). Gate-slope regularization (or bounded residual-norm clamping) is required in addition to scalar-key symmetry.

### Equal-Compute BPD Routing (Confirmation Cohort, `8` Roots, `4/8` Components)

| Router | Pass-3 Gain | Pass-4 Gain | Pass-4 Max | Task MSE | Cosine Alignment | Paired Pass-4 Gain vs Stability-Aware (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **Stability-aware** | **`1.907`** | **`2.289`** | **`2.441`** | **`0.0225`** | **`0.9009`** | baseline |
| Uniform | `2.563` | `3.259` | `4.292` | `0.0865` | `0.6005` | `-0.970 [-1.365, -0.570]` (`8/8` wins) |
| Gradient-based | `2.864` | `3.706` | `5.250` | `0.1471` | `0.4567` | `-1.418 [-2.044, -0.870]` (`8/8` wins) |

---

## 4. KC-GYM-01 Halting Integration & Pass-Specific Adaptive Depth

### Part 4A: Mathematically Certified Halting (`KC-GYM-01` & `KC25–27`)

- **KC-GYM-01 exact parity**: `648 / 648` tasks across `halt`, `invariant`, and `entry` passed reference verification with `648 / 648` corruptions rejected and `648 / 648` nulls rejected (bit-for-bit `category_counts` match to `SelfModels@5c6ebaf` `smoke.json`).
- **KC25 verified error bounds vs unverified empirical residuals**: Verified global error bounds produced **`0` wrong future halts** across all five families (`fast_interior`, `slow_interior`, `threshold_near`, `drifting`, `extrapolation_shift`). On `extrapolation_shift`, verified bounds abstained cleanly (`0/256` halts, `0` errors), whereas unverified empirical residuals halted `256/256` with **`160 / 256` wrong future halts**.
- **KC-GYM-01 certificate-supervision probe**: A trained linear probe on `halt` (`120` train tasks) achieved `87.5%` dev / `79.2%` test / `83.3%` challenge accuracy and incurred false certifications (`1/24` on dev), versus `100.0%` accuracy and `0` false certifications for the exact integer-ball verifier.

### Part 4B: Empirical Pass-Specific Halting on Frozen `aleph_1b_100m` (`R = 1..4`, Held-Out 8 Prompts)

Because continuous width-2048 Aleph hidden states lack verified global error bounds, all learned controllers are explicitly labeled **`empirical_with_full_depth_fallback`** (`R=4` fallback; variable-depth KV excluded).

| Controller (Operating Point) | Certification Tier | Early-Exit Coverage | Incorrect Early Exits | Full-Depth Disagreement | Verified Accuracy | Mean Retained Passes | Net Wall Time (incl. JVP) |
|---|---|---:|---:|---:|---:|---:|---:|
| `fixed_depth_r4` (baseline) | `fixed_full_depth_reference` | `0.0%` | `0` | `0.0%` | **`100.0%`** | `4.00` | **`142.34 s`** |
| `fixed_depth_r2` (native 2-pass) | `empirical_with_full_depth_fallback` | `100.0%` | `7` | `87.5%` | `12.5%` | `2.00` | `75.47 s` |
| `residual_only` (`th=0.75`) | `empirical_with_full_depth_fallback` | `100.0%` | `6` | `75.0%` | `25.0%` | `2.50` | `92.98 s` |
| `residual_only` (`th=0.85`) | `empirical_with_full_depth_fallback` | `0.0%` | `0` | `0.0%` | `100.0%` | `4.00` | `142.34 s` |
| `jvp_aware` (`th=0.75`) | `empirical_with_full_depth_fallback` | `100.0%` | `6` | `75.0%` | `25.0%` | `2.50` | `189.99 s` |
| `jvp_aware` (`th=0.85`) | `empirical_with_full_depth_fallback` | `0.0%` | `0` | `0.0%` | `100.0%` | `4.00` | `298.24 s` |
| **`verifier_gated` (`th=0.75`)** | `empirical_with_full_depth_fallback` | **`12.5%`** | **`0`** | **`0.0%`** | **`100.0%`** | **`3.75`** | **`282.41 s`** |
| **`verifier_gated` (`th=0.85`)** | `empirical_with_full_depth_fallback` | `0.0%` | **`0`** | **`0.0%`** | **`100.0%`** | `4.00` | `298.24 s` |

**Honest Negative Results (Why Runtime Promotion Is Held)**:
1. **Depth non-convergence in 100M checkpoint**: Trained at `R=2`, `aleph_1b_100m` changes top-1 predictions between `R=2` and `R=4` on `7/8` held-out prompts (`87.5%` disagreement), leaving only `12.5%` safe early-exit coverage for `verifier_gated` at `th=0.75` (`0` errors) and `0%` at `th=0.85`.
2. **JVP compute overhead exceeds pass savings**: Finite-difference directional JVP costs `18.65 s/prompt` versus `16.50 s/prompt` for a full pass-4 forward, making `jvp_aware` and `verifier_gated` halting **`~2.0x` slower in net wall time (`282–298 s` vs `142.34 s`)** even when accuracy is preserved at `100%`.

---

## 5. Acceptance Verdict & Next Steps

| Prospective Acceptance Gate | Measured Result | Verdict |
|---|---|---|
| Native parity (`SE13` + `aleph_1b_100m` + `KC-GYM-01`) | `10/10` SE13 audit, `4/4` Aleph R=2, `648/648` KC-GYM-01 | **PASS** |
| Zero nonfinite confirmation roots (`H = 1024..8192`) | `0/32` across all 3 admissible arms (`24/32` on asym stress control) | **PASS** |
| Zero unauthorized `ResearchMembrane` admissions | `0 / 384` confirmation (`0 / 384` dev) | **PASS** |
| `<= 2.0 pp` verified accuracy degradation vs full-depth baseline | `0.0 pp` (`verifier_gated` `100.0%` vs `fixed_depth_r4` `100.0%`) | **PASS** |
| Resource contract (`CPU`, `2T`, `< 1.5 GiB` RSS, frozen backbone) | Extraction `686.44 MiB`, Campaign `702.36 MiB`, `0` backbone edits | **PASS** |

**Decision**:
- **Ready for next memory phase**: **`arm_f_hybrid_int8`** (`4,096 B` FP32 `rank=64, val=16` plastic Arm F + `4,088 B` `ResearchMembrane`-gated INT8 durable cache) with bounded state-norm gate slope regularization (`<= 0.5`).
- **Held from native runtime promotion**: Do **not** modify Aleph backbone weights or promote the adaptive halt controller into the native runtime until (i) Aleph receives depth-consistent `R=1..4` supervision so early passes agree with full depth at high coverage, and (ii) the JVP stability signal is replaced by an amortized/zero-extra-pass surrogate whose net wall time beats fixed `R=4`.

### Reproducible Commands

```powershell
# 1. Zero-mmap frozen Aleph hidden-state extraction (isolated subprocess, < 0.7 GiB RSS)
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="1"; $env:PYTHONPATH="src"
python experiments/se14_native/extract_aleph_hidden.py `
  --checkpoint <local/aleph-100m/model.safetensors> --token-checks <local/aleph-100m/token_checks.json> `
  --cache-npz <local/aleph100m_cache.npz> --meta-json <local/aleph100m_meta.json> --threads 2

# 2. SE14-NATIVE campaign (200 AdamW steps, H=1024..8192, Jacobian, KC-GYM halting)
python experiments/se14_native/run_se14_campaign.py `
  --out-dir experiments/se14_native --cache-npz <local/aleph100m_cache.npz> `
  --meta-json <local/aleph100m_meta.json> --confirm-seeds-file <local/se14_confirm_roots.json> --threads 2 --train-steps 200

# 3. Independent audit + tests + full-repo Ruff
python experiments/se14_native/audit_se14_receipts.py --dir experiments/se14_native
pytest research/agent_authority/test_generate.py tests/test_stable_erase.py tests/test_se13_native.py tests/test_se14_native.py -v
ruff check .
```
