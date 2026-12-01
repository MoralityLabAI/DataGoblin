# FG-GPU-04 Research Report: Native BF16 CUDA Floodgates on RTX 5080 (Aleph 400M)

**Date**: 2026-12-01  
**Branch**: `research/fg-gpu-04-rtx5080-20261201`  
**Hardware**: NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB GDDR7, CUDA 12.8, PyTorch `2.11.0+cu128`)  
**Frozen Verifier Checkpoint**: Aleph 400M Gold Research-Taste (step 1,528, 14 physical blocks, 24-visit Direct-A schedule `[0, 1..10, 1..10, 11, 12, 13]`, `999,352,320` parameters, `3,997,421,432` bytes)  
- Checkpoint SHA-256: `921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a`  
- Frozen BF16 weights digest (pre- & post-campaign): `39f4f57d4dc4969007a529e4c40582835da8be3833e8cb1d83324663d7315b86` (`verifier_weights_unchanged: true`)  
- Frozen SmolLM2 tokenizer SHA-256: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`  
- Open panel SHA-256: `f2e86c1d59d6f586ea808aa495a86a26ab3361352de2990ec87dd0d3744d7972`  
- Sealed panel SHA-256 (committed prior to Phase A): `573fc1e43a710725e1a2db522d8931691b775573e5824cc07bdd2bb3b24d6a5d`  
- Hard resource caps: CUDA allocation `<= 10.0 GiB` (peak observed `4.70 GiB` in Phase B `B=4, P=2048, G=128`, `2.25 GiB` in Phase G), adapter updates `<= 256` (`160` executed per arm), session wall cap `<= 2700 s` (`1626.98 s` total).

---

## Executive Summary & Promotion Verdict

| Gate / Endpoint | Target / Criterion | Observed (Phase G Sealed, 20 Roots x 3 Repeats = 420 Trials) | Verdict |
|---|---|---|---|
| **Primary throughput vs existing GPU (`C0` eager)** | `>= 1.10x` | **`18.38x`** `[16.61x, 20.40x]` (`fg_gpu_04_ldt_policy`: `100.54 tok/s` vs `C0`: `5.47 tok/s`) | **PASS** |
| **Throughput vs CUDA-Graph AR (`cuda_ar_baseline`)** | Target `2.00x` | **`1.415x`** `[1.245x, 1.613x]` (`100.54 tok/s` vs `71.07 tok/s`; `fg_gpu_04_x6_online`: `1.368x` `[1.231x, 1.499x]`) | **BELOW 2.0x** |
| **Exact greedy parity (sealed 420 trials)** | `100%` (`0` mismatches) | `396 / 420` (`94.3%`); `fg_gpu_04_ldt_policy`: **`57/60` (`19/20` roots)**; `0` mismatches on Phases A, C, D, E | **FAIL (BF16 tile drift)** |
| **Perfect-draft oracle (`W=16`)** | Upper-bound ceiling | **`153.43 tok/s`** (`2.159x` `[1.846x, 2.432x]` vs CUDA-Graph AR; deployable captures **`65.5%`** of oracle) | Measured |
| **Peak VRAM / NVML Energy** | `<= 10.0 GiB` | `2.21 GiB` (Phase G), `4.70 GiB` (Phase B max); `811.7 mJ/tok` vs `1183.5 mJ/tok` AR (`-31.4%` energy) | **PASS** |
| **Promotion Decision** | `>= 1.10x` over `C0` AND exact parity | **`NO-GO` (`promoted: false`)** strictly blocked by `1/20` sealed root BF16 cuBLAS non-associativity (`procedural_math:sealed:2`) | **BLOCKED ON BF16 PARITY** |

### Key Technical Takeaways
1. **CUDA Graph capture eliminates the dominant GPU bottleneck (`5.80x` in Phase C, `18.38x` in Phase G over `C0`)**: Eager 24-visit recurrent execution launches ~840 kernels/verify call (`~3,042` `aten::mm` + `~5,966` `aten::copy_` calls across a single 32-token rollout), making eager GPU Floodgates Python/WDDM launch-bound (`>80%` host dispatch latency). Capturing `verify_step(B, W)` with static KV capacity and zero-fallback width padding across `1..33` collapses verify latency from `~180-280 ms` (eager) to **`11.25-13.27 ms`**, with `W=32` (`12.04 ms`) costing almost the same as `W=0` (`12.56 ms`).
2. **BF16 `M=1` vs `M>=2` cuBLAS non-associativity is the exact parity blocker**: Controlled micro-benchmarks on RTX 5080 (cuBLAS 12.8) showed that single-layer BF16 `F.linear` is bit-identical (`0.000000` max abs diff) across `M in {2, 3, 4, 5, 8, 9, 16, 17, 32, 33}` while `M=1` dispatches a separate GEMV kernel (`0.0078` single-layer, `0.0625` 24-visit). Routing `M=1` through the same `M>=2` TensorCore GEMM path (`_bf16_tc_linear`) + FP32 attention matmuls + deterministic `logits.argmax` eliminated `100%` of parity failures across all open phases (Phases A, C, D, E: `0` mismatches) and cut sealed failures by `73%` (`90/420 -> 24/420`), leaving `1/20` sealed roots (`procedural_math:sealed:2`) where large-`K` (`8960`) / large-`N` (`49152`) split-K reduction differences still flip a single near-tie token. Achieving `100%` exact BF16 greedy parity across arbitrary horizons requires either FP32 verifier accumulation (`~3.7 GiB` weights) or exact-tie FP32 verification.
3. **Adaptive LDT & FG-X6 controllers cleanly beat fixed-width Floodgates and CUDA-Graph AR**: Because `W=16/32` verification is nearly free on RTX 5080, both `fg_gpu_04_ldt_policy` (`100.54 tok/s`, `3.28 tok/vcall`, `1.415x` vs AR) and `fg_gpu_04_x6_online` (`97.19 tok/s`, `3.13 tok/vcall`, `1.368x` vs AR) strongly outperform fixed-width `C4` (`55.75 tok/s`, `1.21 tok/vcall`, `0.784x` vs AR), reaching `129.99 tok/s` on Lean fragments and `122.59 tok/s` on Storyworld trajectories.
4. **Shallow-loop rank-4 adapters (Phase D) & predictive subspaces (Phase F)**: Causal-aligned rank-4 adapters with mature pass-2 KV access achieve `0.340` H4 / `0.440` H32 dev accepted prefix (`gradient_selection` winning on both CAL and DEV over `ordinary`, `learned_transport`, `bpd_causal`, and `random_norm_matched`), but remain below lossless suffix/context proposal on live GPU wall time because eager 4-visit drafting costs `~15-28 ms`. Phase F ridge probes explain why rank-4 adapters saturate: effective rank compresses smoothly across depth (`138.3` at pass-1 v10 -> `111.6` at pass-2 v20 -> `60.2` at coda v23), and strong multi-token predictability (`86.2%` offset-1, `68.1%` offset-2, `56.0%` offset-8, `expected_prefix = 1.51`) emerges at **rank 64-256**, not rank 4. Pass-indexed BPD ablation drops adapter acceptance from `0.769 -> 0.000` (vs `0.154` for norm-matched random sham), while dark-fiber `ker(readout)` perturbations attenuate by `0.52x` from pass 1 to pass 2 with `0` argmax flips.

---

## 1. History Synthesis & Reused Implementations

Before writing code, all prior GPU and CPU Floodgates branches/PRs were recovered and synthesized:
- **PR #147 (`82b88c85`, BPD-INFER-01)**: Adopted `INFER-PRECAST-BF16` (streaming safetensors to GPU, pre-casting dense matrices to BF16 while retaining FP32 RMSNorm weights), `INFER-SHARED-PREFILL-INCREMENTAL-K` (shared prelude block `0`, incremental core passes `K=1..4` with non-mutating coda readout), and the Phase D delayed-observability dark-fiber (`ker(readout)`) protocol.
- **PR #159 (`86d67f70`, FG-X5.10 / FG-X6) & `535dae9` (400M CPU receipts: `1.472x` @ 32 tok, `1.720x` @ 64 tok)**: Reused the exact incremental `SuffixIndex` (literal + overlapping periodic copy up to 31 guesses), train-only variable-length modal `context_table`, calibrated `LongPolicy`, and within-request `OnlineLongPolicy` (prior weight `8`), ported directly onto the CUDA-Graph verifier (`X6GPUController`).
- **PR #185 (`1ec86003`) & PR #191 (`53e6e9f8`)**: Reused compact argmax/prefix-count return semantics (`C2`), zero-copy cache truncation (`C1`), and self-contained weight-free receipt auditing (`--audit`).
- **AFG-03..08 (`c080f22b`, PR #120)**: Used AFG-03/04 eager dynamic-`cat` baseline (`C0`) and verified exact 14-block / 24-visit native `AlephDirectA` parameter layout (`999,352,320` params).
- **PR #254 (`accd0d69`, FG-LDT-01, supplemental)**: Informed the LDT feature set (`pos_norm`, `suffix_order`, `run_len`, `log1p_run`, `logit_margin`, `logit_entropy`, `has_context_hit`) and counterfactual `tokens / ms` utility distillation from actual measured GPU timing receipts.

---

## 2. Phase A: BF16 CUDA Qualification

All Phase A qualification gates passed (`elapsed: 43.49 s`, `peak_vram: 2.06 GiB`):
- **Incremental `K=1..4` vs cold `K=2` prefill**: `incremental_k2_vs_cold_max_abs = 0.0`, `incremental_k2_argmax_match = true`.
- **Per-depth KV distinctness**: `pass1_vs_pass2_kv_max_abs = 17.0` (strictly distinct per-visit KV caches for visits `1..10` vs `11..20`).
- **Static vs eager native AR (`B=1`, 24 tok)**: `static_vs_eager_ar_exact = true`.
- **Forced-mismatch cache rollback (every reject index `0..min(W, 4)`)**: `forced_rollback_exact = true`.
- **Batched verification exact parity (`B=1` & `B=4`)**: `W=2`, `W=4`, `W=8`, `W=16`, `W=32` all **`true`**.
- **CUDA Graph parity**: `ar_graph_b1_exact = true`, `c4_b1_exact = true`, `c4_b4_exact = true`.
- **Frozen weights digest**: Unchanged (`39f4f57d...`).

---

## 3. Phase B: Existing Adaptive Floodgates (`C0` Eager) Profiling Matrix

Measured across all 18 cells (`B in {1,4} x P in {128,512,2048} x G in {32,64,128}`), `elapsed: 150.93 s`:

| `B` | `P` | `G` | `tok/s` | Wall (ms) | p95 Round (ms) | Verifier Calls | Acc Rate | Peak VRAM | Energy (`mJ/tok`) | Prefill (ms) | Draft (ms) | Verify (ms) | Score/Sync (ms) | Rollback (ms) | Dispatch Gap (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 32 | 13.21 | 2421.7 | 188.0 | 18 | 0.215 | 2.05 GiB | 4677.9 | 173.8 | 9.3 | 2199.1 | 13.1 | 21.0 | 5.4 |
| 1 | 128 | 64 | 15.84 | 4040.5 | 203.1 | 27 | 0.370 | 2.05 GiB | 4025.2 | 163.7 | 16.9 | 3793.8 | 19.0 | 37.5 | 9.7 |
| 1 | 128 | 128 | 16.36 | 7825.5 | 203.7 | 49 | 0.418 | 2.05 GiB | 3851.4 | 167.3 | 33.6 | 7502.8 | 43.2 | 63.0 | 15.7 |
| 1 | 512 | 32 | 8.04 | 3981.4 | 213.9 | 24 | 0.091 | 2.18 GiB | 8040.0 | 186.3 | 49.1 | 3660.3 | 21.2 | 53.6 | 10.8 |
| 1 | 512 | 64 | 7.39 | 8661.5 | 198.0 | 54 | 0.049 | 2.18 GiB | 8705.9 | 148.4 | 115.0 | 8206.1 | 50.0 | 122.8 | 19.1 |
| 1 | 512 | 128 | 12.34 | 10375.8 | 186.5 | 72 | 0.199 | 2.18 GiB | 5284.6 | 156.3 | 145.6 | 9852.7 | 62.4 | 132.4 | 26.5 |
| 1 | 2048 | 32 | 16.61 | 1926.5 | 179.5 | 13 | 0.422 | 2.68 GiB | 5487.1 | 313.6 | 47.9 | 1533.7 | 9.8 | 14.9 | 6.7 |
| 1 | 2048 | 64 | 17.90 | 3575.0 | 178.9 | 24 | 0.440 | 2.68 GiB | 4360.1 | 291.7 | 99.8 | 3128.5 | 17.9 | 28.7 | 8.4 |
| 1 | 2048 | 128 | 21.21 | 6035.8 | 175.5 | 44 | 0.503 | 2.68 GiB | 3322.4 | 290.1 | 161.1 | 5488.0 | 38.6 | 43.5 | 14.4 |
| 4 | 128 | 32 | 32.16 | 3979.7 | 171.5 | 32 | 0.399 | 2.18 GiB | 2182.6 | 140.8 | 42.3 | 3709.1 | 30.4 | 48.4 | 8.7 |
| 4 | 128 | 64 | 30.91 | 8280.9 | 187.4 | 59 | 0.456 | 2.18 GiB | 2199.2 | 124.3 | 84.0 | 7867.9 | 57.9 | 126.4 | 20.4 |
| 4 | 128 | 128 | 33.63 | 15223.5 | 216.5 | 101 | 0.599 | 2.18 GiB | 2022.7 | 155.1 | 136.3 | 14600.2 | 100.3 | 194.9 | 36.8 |
| 4 | 512 | 32 | 31.02 | 4126.0 | 183.1 | 32 | 0.331 | 2.68 GiB | 2303.9 | 178.9 | 140.5 | 3707.1 | 29.7 | 57.1 | 12.6 |
| 4 | 512 | 64 | 26.91 | 9512.1 | 199.5 | 64 | 0.409 | 2.68 GiB | 2582.4 | 174.4 | 297.6 | 8840.3 | 60.5 | 116.0 | 23.2 |
| 4 | 512 | 128 | 37.48 | 13661.6 | 186.0 | 99 | 0.538 | 2.68 GiB | 1918.0 | 176.0 | 405.7 | 12764.4 | 101.9 | 173.7 | 39.9 |
| 4 | 2048 | 32 | 33.07 | 3871.0 | 229.7 | 19 | 0.750 | 4.70 GiB | 3188.9 | 1256.6 | 135.1 | 2405.4 | 19.5 | 40.6 | 13.8 |
| 4 | 2048 | 64 | 42.26 | 6057.1 | 191.9 | 35 | 0.724 | 4.70 GiB | 2322.6 | 1189.5 | 283.6 | 4482.1 | 28.8 | 58.3 | 14.8 |
| 4 | 2048 | 128 | 55.66 | 9197.9 | 182.3 | 57 | 0.782 | 4.70 GiB | 1767.8 | 1187.7 | 386.1 | 7464.7 | 48.5 | 88.2 | 22.7 |

**`torch.profiler` breakdown (`B=1, P=128, G=32`, saved in `phase_b_profiler_summary.json`)**:
- Total CUDA device kernel time: `350.3 ms` (vs `2,421.7 ms` wall time -> **`85.5%` Python/WDDM kernel-launch latency**).
- Memory movement (`copy_`, `cat`): `34.6 ms` device (`5,966` `aten::copy_` calls, `106.1 ms` CPU dispatch).
- Primary compute kernels: `aten::mm` (`3,042` calls, `446.7 ms` CPU / `124.7 ms` device, dominated by `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8` at `105.0 ms` device).

---

## 4. Phase C: Independent GPU Optimization Ablations (`C0 -> C4`)

Measured on 6 open `dev` roots (64 tokens each, fixed `W=4`), **100% exact greedy parity across all 6 arms**:

| Arm | Description | Exact Parity | `tok/s` (95% CI) | Speedup vs `C0` | p95 Round (ms) | Verify Total (ms) | Rollback Total (ms) | Peak VRAM | Energy (`mJ/tok`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` | Eager dynamic `torch.cat` KV + full logits | `true` | `10.97` `[8.22, 16.42]` | `1.00x` | 284.3 | 33,061.8 | 351.5 | 2.11 GiB | 5724.5 |
| `C1` | + Pre-allocated static KV + O(1) rollback | `true` | `14.82` `[10.30, 26.22]` | `1.35x` | 203.1 | 24,533.1 | **5.6** | 2.10 GiB | 4425.8 |
| `C2` | + Compact GPU argmax return | `true` | `13.52` `[10.85, 17.77]` | `1.23x` | 226.1 | 26,968.6 | 7.0 | 2.07 GiB | 4824.1 |
| `C3` | + GPU-resident suffix proposer + fused scoring | `true` | `18.25` `[11.80, 34.31]` | `1.66x` | 205.2 | 19,526.8 | 5.7 | 2.07 GiB | 3809.6 |
| `C4` | + CUDA Graph capture (verify + GPU proposer) | `true` | **`63.63`** `[50.54, 82.51]` | **`5.80x`** | **16.7** | **3,923.9** | 11.6 | 2.09 GiB | **1530.7** |
| `cuda_ar_baseline` | Native CUDA-Graph AR (`W=0`) | `true` | `81.35` `[59.04, 104.85]` | `7.42x` | -- | -- | -- | -- | -- |

**Isolated CUDA-Graph verify latency (`measured_verify_ms`, used to distill Phase E LDT)**:
`W=0`: `12.56 ms` | `W=2`: `12.34 ms` | `W=4`: `11.62 ms` | `W=8`: `11.25 ms` | `W=16`: `13.27 ms` | `W=32`: `12.04 ms`.  
Because the 400M verifier is completely memory-bandwidth bound on RTX 5080 for `M <= 33`, verifying `W=32` draft tokens costs virtually the same as verifying `W=0` (`1` token).

---

## 5. Phase D: Rank-4 Shallow-Loop Adapters with Mature Pass-2 KV Access

All 5 arms trained strictly under equal processed tokens (`2,400`), equal optimizer updates (`160 <= 256`), `lr=3e-4`, causal-aligned `SHALLOW_WORD = (0, 1, 2, 13)` reading mature pass-2 KV (`visits 11..20`), and matched parameter budget (`<= 151,552` params):

| Arm | Trainable Params | Updates / Tokens | Train Time (s) | Adapter SHA-256 (prefix) | Loss (`start -> last16`) | CAL H4 Acc | DEV H2 / H4 / H8 / H16 / H32 Acc | DEV `pos1` (H4) | Live W4 Parity / `tok/s` |
|---|---:|---:|---:|---|---|---:|---|---:|---|
| `gradient_selection` *(CAL winner)* | 151,552 | 160 / 2,400 | 16.68 | `36538780e4b89be5` | `6.843 -> 6.373` | **0.340** | **0.34 / 0.34** / 0.20 / 0.34 / 0.44 | 0.26 | `true` / 26.72 |
| `random_norm_matched` | 151,552 | 160 / 2,400 | 16.33 | `b756ae3dc3d0ce02` | `6.762 -> 5.696` | 0.300 | 0.30 / 0.30 / 0.16 / 0.26 / 0.38 | 0.24 | `true` / 32.95 |
| `learned_transport` | 146,432 | 160 / 2,400 | 18.83 | `08c35f7c801aed54` | `6.761 -> 6.301` | 0.280 | 0.28 / 0.28 / 0.20 / 0.34 / 0.40 | 0.24 | `true` / 37.26 |
| `ordinary` | 151,552 | 160 / 2,400 | 14.46 | `82bdf2561435ecee` | `6.761 -> 6.317` | 0.260 | 0.28 / 0.28 / 0.20 / 0.34 / 0.44 | 0.24 | `true` / 32.60 |
| `bpd_causal` | 151,552 | 160 / 2,400 | 13.20 | `82e34049c52480a4` | `6.767 -> 6.369` | 0.260 | 0.30 / 0.30 / 0.20 / 0.34 / 0.44 | 0.26 | `true` / 37.01 |

**Finding**: `gradient_selection` achieved the highest short-horizon acceptance on both CAL (`0.340`) and DEV (`0.340`), outperforming `random_norm_matched` (`0.300`), `bpd_causal` (`0.300`), `learned_transport` (`0.280`), and `ordinary` (`0.280`). However, eager 4-visit drafting (`~15-28 ms/call`) exceeds the cost of a full 24-visit CUDA-Graph verify call (`~12 ms`), so Phase E LDT correctly assigns `0` calls to shallow-adapter drafting and routes exclusively to near-zero-cost suffix/context proposals.

---

## 6. Phase E: LDT Policy Distillation vs Fixed Best & FG-X6 (Open Dev)

Distilled from `fit` + `cal` trajectories (`600` fit rows, `400` cal rows) using actual measured RTX 5080 `verify_ms` and `draft_ms`. **100% exact greedy parity across all 10 open `dev` roots for all 5 arms**:

| Open Dev Arm | Exact Parity | `tok/s` | Speedup vs CUDA-Graph AR | Controller Behavior |
|---|---|---:|---:|---|
| `cuda_ar` | `true` | `93.90` | `1.00x` | Native CUDA-Graph `W=0` |
| `fixed_best_w4` *(selected on CAL)* | `true` | `73.42` | `0.78x` | Fixed `C4 W=4` GPU suffix |
| `ldt_distilled_policy` | `true` | **`141.94`** | **`1.51x`** | Selected `suffix_w32` (`123/123` rounds; exploits flat `W=32` verify cost) |
| `x6_online_controller` | `true` | **`151.09`** | **`1.61x`** | `context: 69`, `serial: 27`, `copy: 15`, `periodic: 4` |
| `perfect_draft_oracle_w16` | `true` | **`313.91`** | **`3.34x`** | Upper bound (`W=16` exact drafts) |

---

## 7. Phase F: Predictive Subspaces, Pass-Indexed BPD & Delayed Observability

1. **Spectral Rank Compression Across Recurrent Depth (`600` fit samples, `520` eval cuts)**:
   | Representation | Effective Rank | Var Top-16 | Var Top-64 | Var Top-256 | Ridge `r=16` (`o1/o2/o4/o8`) | Ridge `r=64` (`o1/o2/o4/o8`) | Ridge `r=256` (`o1/o2/o4/o8`) | `E[prefix]` (`r=256`) |
   |---|---:|---:|---:|---:|---|---|---|---:|
   | `pass1_v10` | `138.27` | 36.6% | 70.5% | 97.8% | `0.39 / 0.27 / 0.24 / 0.19` | `0.69 / 0.56 / 0.48 / 0.41` | `0.86 / 0.69 / 0.63 / 0.55` | **`1.514`** |
   | `pass2_v20` | `111.64` | 44.0% | 76.4% | 98.2% | `0.42 / 0.26 / 0.24 / 0.19` | `0.74 / 0.51 / 0.48 / 0.41` | `0.86 / 0.68 / 0.62 / 0.56` | **`1.514`** |
   | `loop_residual (v20-v10)` | `84.65` | 53.0% | 82.6% | 98.5% | `0.44 / 0.26 / 0.20 / 0.22` | `0.75 / 0.52 / 0.47 / 0.41` | `0.85 / 0.68 / 0.63 / 0.56` | `1.498` |
   | `coda_v23` | `60.22` | 60.1% | 84.2% | 98.8% | `0.43 / 0.26 / 0.21 / 0.19` | `0.75 / 0.53 / 0.47 / 0.41` | `0.86 / 0.68 / 0.62 / 0.56` | `1.506` |

   Loop residuals (`mean_pass1_pass2_cosine = 0.8854`, `mean_rel_residual_norm = 1.0875`) show near-zero linear correlation with single-step acceptance (`corr_cosine = +0.021`, `corr_residual = -0.030`), indicating predictability is carried in a **rank `64-256` multi-horizon subspace** rather than scalar loop convergence.
2. **Pass-Indexed BPD Interventions & Matched Donor Swaps (`13` cuts)**:
   | Condition | Mean Accepted Prefix | Live Decode `tok/s` | Interpretation |
   |---|---:|---:|---|
   | `baseline` | **0.7692** | 24.44 | Unperturbed causal adapter baseline |
   | `pass1_bpd_ablate` | **0.0000** | 28.97 | Complete collapse of adapter prediction |
   | `pass2_bpd_ablate` | **0.0000** | 32.16 | Complete collapse of adapter prediction |
   | `random_subspace_sham` | 0.1538 | 26.99 | Norm-matched sham is substantially less damaging than BPD ablation |
   | `donor_swap_pass1_top_r` | 0.2308 | 24.03 | Pass-1 top-r donor swap degrades acceptance by `70%` |
   | `donor_swap_pass2_top_r` | 0.1538 | 22.86 | Pass-2 top-r donor swap degrades acceptance by `80%` |
   | `donor_swap_pass2_orth_norm_matched` | 0.0769 | 31.29 | Orthogonal donor swap degrades acceptance by `90%` |
3. **Delayed Observability (`ker(readout)` dark-fiber probe, `epsilon_rel_norm = 0.25`, `6` prompts)**:
   - `mean_pass1_top32_logit_delta = 0.14697` -> `mean_pass2_top32_logit_delta = 0.07274` (`amplification_pass2_over_pass1 = 0.52`, `0` argmax flips in both passes). The second recurrent pass acts as a **contractive stabilizer** on readout-null perturbations.

---

## 8. Phase G: Sealed Confirmation (20 Fresh Independent Roots x 5 Domains x 3 Repeats)

420 randomized trials across 5 fresh domains (`procedural_math`, `lean_fragments`, `code`, `research_prose`, `storyworld_trajectories`), `64` generated tokens/root, paired root bootstrap (`10,000` resamples), frozen verifier hash verified before & after:

| Arm | Exact Parity (Trials) | `tok/s` (95% CI) | vs CUDA-Graph AR (95% CI) | vs Existing `C0` (95% CI) | `tok/vcall` | Acc Rate | p95 Step (ms) | Peak VRAM | Energy (`mJ/tok`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_ar_baseline` | `true` (60/60) | `71.07` `[68.47, 73.44]` | `1.000x` | `12.99x` `[11.42, 14.61]` | 1.00 | -- | 11.70 | 2.21 GiB | 1183.5 |
| `existing_gpu_c0_eager` | `false` (57/60) | `5.47` `[4.84, 6.24]` | `0.077x` `[0.068, 0.088]` | `1.00x` | 1.85 | 0.2237 | 487.39 | 2.25 GiB | 9396.6 |
| `fg_gpu_04_fixed_w4` | `false` (57/60) | `55.75` `[53.41, 58.03]` | `0.784x` `[0.752, 0.815]` | `10.19x` `[9.09, 11.35]` | 1.21 | 0.0540 | 23.75 | 2.21 GiB | 1457.2 |
| **`fg_gpu_04_ldt_policy`** | `false` (57/60) | **`100.54`** `[87.55, 115.56]` | **`1.415x`** `[1.245, 1.613]` | **`18.38x`** `[16.61, 20.40]` | **3.28** | 0.0960 | 27.54 | 2.21 GiB | **811.7** |
| **`fg_gpu_04_x6_online`** | `false` (54/60) | **`97.19`** `[87.58, 106.94]` | **`1.368x`** `[1.231, 1.499]` | **`17.76x`** `[16.25, 19.37]` | 3.13 | 0.1564 | 25.64 | 2.21 GiB | **803.9** |
| `perfect_draft_oracle_w8` | `false` (54/60) | `138.58` `[121.47, 153.99]` | `1.950x` `[1.716, 2.167]` | `25.33x` `[21.81, 29.59]` | 6.46 | 0.7841 | 21.60 | 2.21 GiB | 556.7 |
| `perfect_draft_oracle_w16` | `false` (57/60) | **`153.43`** `[131.01, 172.87]` | **`2.159x`** `[1.846, 2.432]` | `28.04x` `[23.68, 33.04]` | **9.48** | 0.7116 | 22.45 | 2.21 GiB | **481.8** |

**Per-Domain Sealed Throughput (`tok/s`)**:

| Arm | `code` | `lean_fragments` | `procedural_math` | `research_prose` | `storyworld_trajectories` |
|---|---:|---:|---:|---:|---:|
| `cuda_ar_baseline` | 74.62 | 70.15 | 70.05 | 66.83 | 74.27 |
| `fg_gpu_04_ldt_policy` | **95.54** (`1.28x`) | **129.99** (`1.85x`) | **86.25** (`1.23x`) | 84.61 (`1.27x`) | **122.59** (`1.65x`) |
| `fg_gpu_04_x6_online` | 82.31 (`1.10x`) | 109.59 (`1.56x`) | **89.74** (`1.28x`) | **96.22** (`1.44x`) | 115.81 (`1.56x`) |
| `perfect_draft_oracle_w16` | 167.15 | 165.70 | 114.74 | 171.68 | 165.82 |

---

## 9. Gap to `2.0x` Over CUDA AR & Gap to Perfect-Draft Oracle

1. **Deployable (`1.415x` AR, `100.5 tok/s`) vs Perfect-Draft Oracle `W=16` (`2.159x` AR, `153.4 tok/s`)**:
   - `fg_gpu_04_ldt_policy` already captures **`65.5%`** of the `W=16` oracle ceiling, and hits `1.85x` over CUDA AR on Lean fragments and `1.65x` on Storyworld trajectories.
   - The remaining `1.53x` gap to the `W=16` oracle (`3.28 tok/vcall` vs `9.48 tok/vcall`) is **draft proposal quality on open prose/code** (`research_prose` and `procedural_math`), where suffix/context matching averages `~2.1-2.5` accepted tokens/call while the verifier could accept `16+` at zero extra verification time.
   - Phase F demonstrates that a **rank `64-256` multi-token head** (captured inside the CUDA Graph, unlike an eager 4-visit rank-4 adapter) is the concrete path to closing this gap without paying eager kernel-launch overhead.
2. **Closing the Final `1/20` BF16 Parity Gap (`NO-GO -> GO` path)**:
   - On `procedural_math:sealed:2`, `M=17`/`M=33` vs `M=2` split-K reduction inside BF16 `down`/`embed` GEMMs produces `0.0625` max logit drift over 24 recurrent visits, flipping a single near-tie token (`3/60` trials for LDT, `24/420` across all arms).
   - Two clean follow-ups for FG-GPU-05: (a) FP32-accumulated verifier weights (`3.72 GiB`, still `<< 10 GiB`) or FP32 `lm_head` + deterministic `CUBLAS_WORKSPACE_CONFIG` tile locking, and (b) CUDA-Graph-captured rank-128 multi-token draft heads trained on mature pass-2 hidden states (`pass2_v20`).

---

## 10. Artifact Index

- Raw receipt bundle: `fg_gpu_04_receipt.json` (`64.2 KB`)
- Phase B profiler summary: `phase_b_profiler_summary.json` (`4.0 KB`)
- Phase G raw trials (`420` rows, SHA-256 verified by `--audit`): `phase_g_raw_trials.jsonl` (`107.2 KB`)
- Redacted panels (hashes & domain/split metadata, zero local paths): `open_panel.redacted.json`, `sealed_panel.redacted.json`
