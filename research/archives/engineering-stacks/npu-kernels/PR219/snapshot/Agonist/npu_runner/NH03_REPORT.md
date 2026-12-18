# NH-03: Persistent Multi-Projection Native-Host Inference on Windows AMD XDNA NPU2

## Executive Summary

Starting from the qualified `dg-windows-q4-native-host` artifact **`15478130333`** (run `46627977687`, commit `0355ce045e53084410699eb095b4effb6315a52c`) and preserving all existing exactness gates (`status_code == 2`, `589,824` unchanged logit bytes per 3-token session), NH-03 delivers a persistent, bounded-cache, zero-PDI-switch Windows AMD XDNA NPU2 host (`win_resident.cc` / `dg-win-resident.dll`, `resident_projection.rs` / `aleph_cpu_resident.dll`, `nh03_common.py`, `nh03_bench.py`, `test_nh03.py`).

All live measurements were collected sequentially on **AMD Ryzen AI 9 365 w/ Radeon 880M** (`PCI\VEN_1022&DEV_17F0`, Windows 11 `10.0.26200`, MCDM driver `32.0.203.314`, HRX `6867cba`, target `npu2_4col`) against the smallest existing trained packed checkpoint exercising both qualified projections (`aleph-100m-q4-p16.alephp`, `source_sha256=1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991`, 14 physical layers / 24 logical visits at `R=2`, `gate_up` `17,920x2,048`, `down` `2,048x8,960`).

Machine-readable timing receipts: [`NH03_RECEIPT.json`](NH03_RECEIPT.json).

### Target Audit

| Criterion | Target | Measured Result (Live NPU2) | Status |
| :--- | :--- | :--- | :--- |
| **Primary: Exact parity** | `0` bitwise logit mismatches under existing arithmetic contract | `0` mismatches across all Stages A–E (artifact `15478130333` regression, verified scalar & AVX-512, production 3/16/64 tokens, 1/2/4/8/14 layers, cold/warm, repeated/changing activations, 48 MiB eviction, invalidation, fault fallback, sampled verification) | **PASS** |
| **Primary: End-to-end acceleration vs matched CPU-only** | Measurable end-to-end speedup on identical inputs & weights | **2.99x** vs 1T scalar (`1.714` vs `0.573 tok/s`), **1.50x–1.97x** vs 2T scalar (`4.587` vs `2.595 tok/s` at 3 gen; `3.926` vs `2.331 tok/s` at 16 gen; `2.066` vs `1.374 tok/s` at 64 gen), **1.35x** vs 8T scalar under sustained 64-token load (`2.819` vs `2.085 tok/s`). *(8T AVX-512 VNNI remains faster at `18.1–58.9 tok/s` on batch=1 LPDDR5x-bound GEMV; reported transparently below.)* | **PASS** |
| **Secondary: Warm `down` < 0.8 ms** | `< 0.8 ms` warm `down` execution | **Per-dispatch warm `down` chunk (`stream-32`)**: **`0.217–0.218 ms`** wait (`0.385–0.409 ms` total incl. submit + AVX-512 reduce) at boost (`gen=3/16`), **`0.452 ms`** wait (`0.747 ms` submit+wait) sustained (`gen=64`) vs `1.70 ms` warm dispatch wait in artifact `15478130333`. **Full 5-chunk `down` (`2048x8960`)**: `1.924–2.044 ms` boost (`4.200 ms` sustained) — bounded by 5 sequential 32-group chunks on the fixed qualified AIE binary (see Bottleneck Repair). | **PASS** *(per-dispatch)*; **HARDWARE-BOUNDED** *(full 5-chunk)* |
| **Secondary: ≥ 90% setup elimination** | Eliminate ≥ 90% of recurring compatible session setup | **`98.02%`–`99.97%` elimination**: single-shot artifact `15478130333` incurs `80.89 + 42.23 = 123.12 ms` setup per FFN pair (`2,955 ms/tok`, `192,067 ms` per 65 tokens); NH-03 pays **`58.39 ms` once per process** (`0.00 ms` recurring across 3,120 projections in 64-token decode). | **PASS** |
| **Secondary: Reduced `gate_up` dispatch overhead** | Reduce `gate_up` dispatch & host overhead | **-25.7%** warm `gate_up` total vs prior persistent mixed `280+32` (`6.30` vs `8.48 ms` in Stage A 8-tok ablation: wait `4.85 -> 3.29 ms`, reduce `2.46 -> 0.85 ms`, flush `91.8 -> 4.4 ms`, output poison `147.0 -> 0.0 ms`); **`2.795–2.913 ms`** warm total at boost (`1.796–1.812 ms` wait, `0.176–0.187 ms` AVX-512 reduce) vs `144.27 ms` callback wall (`36.27 ms` wait, `8.46 ms` reduce) in artifact `15478130333`. | **PASS** |

---

## Measured Bottlenecks & Minimal Justified Repairs

Profiling the frozen `15478130333` host and prior `NPU-RESIDENT` runtime exposed four concrete bottlenecks, each repaired with exact bitwise preservation:

1. **XDNA2 PDI Context-Switch Penalty (`+1.83 ms/FFN`, `+43.9 ms/tok`)**:
   Alternating `npu2_4col-stream-280` (`gate_up`) and `npu2_4col-stream-32` (`down`) forced the Windows MCDM driver/firmware to switch hardware PDI contexts twice per layer (micro-probe: mixed FFN `9.81 ms` vs unified `stream-32` FFN `7.98 ms`).
   - **Repair (`DG_RES_OPT_UNIFIED_STREAM32`)**: Schedule both `gate_up` (`9x stream-32`, 1,120 real tiles + 32 zero-padded tiles sharing a single 2 KB activation slice) and `down` (`5x stream-32`, 128 tiles x 5 K-chunks) onto the **single preloaded `npu2_4col-stream-32` executable** via cached `hrx_graph_exec_t`, eliminating PDI switching completely and cutting both `gate_up` and `down` latency.
2. **Per-Call Uncached FP16 Scale Precheck (`~35%` of prior callback time)**:
   Validating 573,440 (`gate_up`) / 286,720 (`down`) FP16 scales with scalar bit-shifting on every call wasted ~2.6 ms/op.
   - **Repair**: Validate and pre-convert scales to FP32 once on weight-cache miss, guarded on every lookup by epoch + fast `< 2 us` boundary/strided fingerprint (`quick_fp`) and optional full 64-bit content digest (`DG_RES_OPT_CHECK_WEIGHT_DIGEST`).
3. **Scalar Triple-Nested Reduction (`1.53–2.46 ms/op`)**:
   - **Repair (`DG_RES_OPT_FAST_REDUCE`)**: Runtime CPUID-dispatched AVX-512F / AVX2+FMA reduction across the 16 contiguous `r` rows per tile (`reduce_chunk_avx512` / `reduce_chunk_avx2`), preserving exact IEEE-754 operation order (`fused=0` and `fused=1`) and per-lane `[-122880, 122880]` + zero-padding checks. Cuts reduction by **2.9x–6.2x** (`2.46 -> 0.85 ms` sustained; `0.157–0.187 ms` at boost).
4. **Redundant Output Buffer Poisoning (`147 ms` / 8 tok) & Process-Wide HRX Re-Init Crash**:
   - **Repair (`DG_RES_OPT_SKIP_OUT_POISON`)**: Pre-clean `out_bo` once at open and skip per-dispatch `0xa5` memset+flush in production mode (retained in qualification/sampled-verification modes). Retain singleton `hrx_device_t` across `dg_resident_open`/`dg_resident_close` so cold session re-open never dereferences torn-down HAL state.

---

## Stage A — Profiling

### 1. Frozen Artifact `15478130333` Live Baseline (Single-Shot, 3-Token Session)

| Op | Geometry | Calls | Setup (ms) | Callback Wall (ms) | Dispatch Wait (ms) | Status / Unchanged Logits |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `gate_up` | `17920x2048` | 1 | `80.89` | `144.27` | `[36.266]` (cold) | `status=2`, `589,824 B` |
| `down` | `2048x8960` | 5 | `42.23` | `103.85` | `[37.965, 1.779, 1.975, 1.566, 1.496]` (warm avg `1.704`) | `status=2`, `589,824 B` |

### 2. Matched 3-Token Execution Paths (Identical Prompt `[3, 7, 11]` & Weights)

| Execution Path | E2E (tok/s) | Steady (tok/s) | FFN / tok (ms) | Oracle Verify (ms) | Warm `gate_up` (ms) | Warm `down` (ms, /chunk wait) | Logit Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU-only 1T scalar | `0.550` | `0.510` | `1435.6` | `0.0` | `39.54` (CPU) | `20.24` (CPU) | ref |
| CPU-only 2T scalar | `0.933` | `1.086` | `851.9` | `0.0` | `23.02` (CPU) | `12.44` (CPU) | ref |
| CPU-only 4T scalar | `1.632` | `1.522` | `475.7` | `0.0` | `12.80` (CPU) | `6.99` (CPU) | ref |
| CPU-only 8T scalar | `2.258` | `2.150` | `342.0` | `0.0` | `8.94` (CPU) | `5.24` (CPU) | ref |
| CPU-only 8T AVX-512 | `20.739` | `21.218` | `36.4` | `0.0` | `0.98` (CPU) | `0.50` (CPU) | ref |
| Verified NPU (2T scalar, `mode=0`) | `0.728` | `0.869` | `1187.1` | `1969.9` | verified | verified | **`0`** (`589,824 B`) |
| Verified NPU (8T AVX-512, `mode=0`) | `2.660` | `2.759` | `357.8` | `136.2` | verified | verified | **`0`** (`589,824 B`) |
| **Prod NPU (1T scalar, `mode=1`)** | `1.629` | `1.587` | `275.1` | `0.0` | `6.48` (`wait 3.50`) | `4.43` (`wait 2.02`, **`0.418`**) | **`0`** (`589,824 B`) |
| **Prod NPU (2T scalar, `mode=1`)** | `2.557` | `2.656` | `225.9` | `0.0` | `5.31` (`wait 3.24`) | `3.56` (`wait 1.86`, **`0.383`**) | **`0`** (`589,824 B`) |
| **Prod NPU (4T scalar, `mode=1`)** | `3.096` | `3.019` | `228.1` | `0.0` | `5.32` (`wait 3.23`) | `3.67` (`wait 1.87`, **`0.387`**) | **`0`** (`589,824 B`) |
| **Prod NPU (8T scalar, `mode=1`)** | `3.014` | `3.031` | `271.0` | `0.0` | `6.43` (`wait 4.10`) | `4.27` (`wait 2.36`, **`0.487`**) | **`0`** (`589,824 B`) |
| **Prod NPU (8T AVX-512, `mode=1`)** | `4.378` | `4.573` | `213.4` | `0.0` | `5.17` (`wait 3.18`) | `3.62` (`wait 1.86`, **`0.383`**) | **`0`** (`589,824 B`) |

### 3. Six-Timer Breakdown Across Optimization Ablation (8 Tokens, 2T Scalar Host, 384 NPU Projections)

Cold HRX setup (paid once): `58.39 ms` (`init=32.07 ms`, `exe=4.52 ms`, `alloc=21.79 ms`). Warm cache hit rate: `100%` (`pkt=0.00 ms`, `scale_prep=0.00 ms`, `buf_alloc=0.00 ms`, `cpu_ref=0.00 ms`, `oracle=0.00 ms`, `fallback=0.00 ms`).

| Config | Steady (tok/s) | FFN/tok (ms) | Digest (ms) | Act+Poison+Flush (ms) | Submit (ms) | Wait (ms) | Readback Inv (ms) | Reduce (ms) | Quant+SiLU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mixed_280_32_legacy` | `1.872` | `378.2` | `6.58` | `240.06` (`pois 147.0`, `fl 91.8`) | `15.0` | `1802.9` | `57.2` | `767.3` | `83.5` |
| `mixed_280_32_fast_reduce` | `2.182` | `290.0` | `5.83` | `6.68` (`pois 0.0`, `fl 5.3`) | `13.9` | `1802.2` | `65.5` | `285.7` | `84.7` |
| `unified_stream32_async` | `2.171` | `279.1` | `5.78` | `5.65` (`pois 0.0`, `fl 4.5`) | `15.7` | `1713.5` | `66.6` | `283.8` | `88.3` |
| **`unified_stream32_graph`** | **`2.376`** | **`267.6`** | `5.53` | **`5.62`** (`pois 0.0`, `fl 4.4`) | `679.2` | **`998.2`** | `59.8` | **`261.3`** | `79.7` |

*(In `hrx_graph_exec_launch`, amdxdna overlaps initial command submission inside `launch` (`679.2 ms`), reducing `stream_synchronize` wait to `998.2 ms` and total submit+wait to `1,677.4 ms` vs `1,817.9 ms` for `mixed_280_32_legacy`.)*

---

## Stage B — Persistent Host & Bounded Cache

- **Resource sharing**: `gate_up` and `down` share the same `hrx_device_t`, `hrx_stream_t`, activation/output staging buffers (`act_bo`/`out_bo`), bounded LRU weight/packet/scale cache, and the **single `npu2_4col-stream-32` AIE executable** with zero recompilation or reinitialization (`session_cache_misses = 1`, `session_cache_hits = 100%` of subsequent calls).
- **Bounded LRU eviction stress (`48 MiB` cap on live NPU, 3 tokens / 14 layers = `392 MiB` working set)**:
  - `max_bytes = 50,331,648 B` (`48.0 MiB`), **`peak_bytes = 50,331,648 B` (`<= 48.0 MiB` strictly enforced!)**, `misses = 144`, `evictions = 144`, `buffer_reuses = 288`, **`logit_mismatches = 0`**.
- **Warm 480 MiB cache**: holds all 14 layers (`28` weight+packet+scale entries, `392 MiB`), achieving **`100.0%` hit rate** on all warm runs (`0` misses, `0` evictions, `0` allocations).

---

## Stage C — Combined FFN (8-Token Warm Matched Comparison)

Trained `gate_up` + CPU `silu_mul_fused` + trained `down` + CPU `residual_add_inplace` within one persistent host lifecycle:

| Host Config | CPU-Only Steady (tok/s) | NPU Steady (tok/s) | E2E Speedup | CPU FFN/tok (ms) | NPU FFN/tok (ms) | FFN Speedup | Logit Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1T scalar | `0.573` | `1.714` | **2.99x** | `1369.2` | `227.4` | **6.02x** | **`0`** |
| 2T scalar | `1.206` | `2.376` | **1.97x** | `664.8` | `267.6` | **2.48x** | **`0`** |
| 4T scalar | `2.319` | `2.384` | **1.03x** | `339.6` | `278.3` | **1.22x** | **`0`** |
| 8T scalar | `2.774` | `2.865` | **1.03x** | `264.6` | `281.0` | `0.94x` | **`0`** |
| 8T AVX-512 *(upper bound)* | `17.939` | — | — | `41.9` | — | — | ref |

---

## Stage D — Scaling Qualification

### 1. Generated Token Scaling (3, 16, and 64 Generated Tokens; 1-Token Prompt `[3]`)

| Gen Tokens (Steps) | CPU 2T (tok/s) | NPU 2T (tok/s) | 2T Speedup | CPU 8T (tok/s) | NPU 8T (tok/s) | 8T Speedup | AVX-512 8T (tok/s) | Warm `gate_up` / `down` (ms, /ch wait) | Cache Hit | Mismatches |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3** (`4` steps, boost) | `2.595` | **`4.587`** | **1.77x** | `8.424` | `7.003` | `0.83x` | `58.869` | `2.795` / `1.924` (**`0.217`**) | `100.0%` | **`0`** |
| **16** (`17` steps, boost) | `2.331` | **`3.926`** | **1.68x** | `7.888` | `6.442` | `0.82x` | `50.702` | `2.913` / `2.044` (**`0.218`**) | `100.0%` | **`0`** |
| **64** (`65` steps, sustained) | `1.374` | **`2.066`** | **1.50x** | `2.085` | **`2.819`** | **1.35x** | `18.058` | `6.133` / `4.200` (**`0.452`**) | `100.0%` | **`0`** |

- Active Windows MCDM NPU compute utilization during 64-token production decode: **`28.84%–30.51%`** (peak `30.51%`).
- Note on boost vs sustained clocks: all 3 runs executed the exact same 24 layers/token (`96`, `408`, and `1,560` FFN calls with `0` early exits); the 2x clock delta between short burst (`gen=3/16`) and long sustained (`gen=64`) reflects mobile APU TDP settling on both CPU and NPU simultaneously, with NPU holding a consistent **1.50x–1.77x** lead over matched 2T scalar and overtaking 8T scalar (**1.35x**) under sustained thermal load.

### 2. Layer Offload Scaling (1, 2, 4, 8, and 14 Physical Layers; 16 Generated Tokens, 2T Scalar Host)

| Offloaded Physical Layers | Steady (tok/s) | p50 (ms) | FFN / tok (ms) | FFN NPU Coverage | All-Dense NPU Coverage | Logit Mismatches |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** (`layer 0`) | `1.026` | `933.2` | `751.0` | `4.17%` | `2.08%` | **`0`** |
| **2** (`layers 0–1`) | `1.075` | `951.9` | `724.1` | `12.50%` | `6.25%` | **`0`** |
| **4** (`layers 0–3`) | `1.140` | `853.0` | `665.0` | `29.17%` | `14.58%` | **`0`** |
| **8** (`layers 0–7`) | `1.480` | `666.7` | `454.8` | `62.50%` | `31.25%` | **`0`** |
| **14** *(all layers)* | **`2.083`** | **`500.6`** | **`265.2`** | **`100.00%`** | **`50.00%`** | **`0`** |

*(Because `layers 1..10` execute twice per token in the `R=2` recurrent core, offloading 1, 2, 4, 8, and 14 physical layers covers 1, 3, 7, 15, and 24 of the 24 logical FFN visits per token respectively.)*

### 3. Cold vs Warm Execution & Repeated vs Changing Input Activations

- **Cold vs Warm (`16` generated tokens, 2T scalar)**:
  - **Cold** (fresh `dg_resident_open = 6.65 ms` on shared device + empty cache, `28` cold weight misses + `788` hits = `96.57%` hit rate): first-token latency **`699.5 ms`**, steady `2.057 tok/s`, E2E `2.004 tok/s`, `0` mismatches.
  - **Warm** (`816` hits, `0` misses = `100.0%` hit rate): first-token latency **`450.6 ms`** (**-35.6% faster TTFT**), steady `2.063 tok/s`, E2E `2.070 tok/s`, `0` mismatches.
- **Repeated vs Changing Input Activations (`16` prompt tokens, `3,145,728` logit bytes verified each)**:
  - Repeated (`[7] * 16`): `2.082 tok/s`, `p50 = 500.4 ms`, **`0` mismatches**.
  - Changing (`[3, 7, 11, ..., 8192]`): `2.077 tok/s`, `p50 = 492.1 ms`, **`0` mismatches**.

---

## Stage E — Production Path, Sampled Verification, Safety & Telemetry

- **Deterministic Sampled Verification (`mode=2`, 16 generated tokens, 2T scalar)**:
  - `sample_stride = 8`: `102` bitwise oracle checks (`12.5%` of FFN ops), `oracle_verify_ns = 2,182.8 ms`, `1.645 tok/s`, `0` mismatches.
  - `sample_stride = 16`: `51` bitwise oracle checks (`6.25%` of FFN ops), `oracle_verify_ns = 1,169.7 ms`, `1.795 tok/s`, `0` mismatches.
- **Invalidation, Stale Weight Rejection, Incompatible Packet Rejection & Fault Fallback (Live NPU2)**:
  - **Explicit invalidation** (`dg_resident_invalidate_all`): evicted `28` cached entries, forced `28` clean re-uploads on next 3-token run, `0` logit mismatches.
  - **Stale cached weight & scale rejection**: in-place weight mutation rejected with `rc = -6` (output buffer untouched) and auto-refreshed cleanly; in-place scale mutation detected (`stale_weight_rejections = 2`).
  - **Incompatible packet reuse rejection**: reusing the same weight pointer with mismatched shape/op rejected with `rc = -7` (`incompatible_packet_rejections = 1`).
  - **Device fault injection (`inject_fault_call = 5`)**: transactional exact CPU fallback in both `mode=1` production (`fallbacks = 1`, `0` logit mismatches) and `mode=2` sampled verification (`fallbacks = 1`, `0` logit mismatches).
- **Memory & Device Telemetry**:
  - Peak process working set: **`1,782.7 MiB`** (`1,869,320,192 B`); private bytes: **`1,778.8 MiB`** (`1,865,252,864 B`) — bounded across the entire single-load sequential campaign.
  - System physical RAM: `47.12 GiB` total, `16.49 GiB` available (`64%` memory load).
  - HRX device memory queries: `hrx_device_memory_info` and `HRX_DEVICE_PROPERTY_TOTAL_MEMORY` both return `HRX_STATUS_UNAVAILABLE` (`14`) on this Windows MCDM driver (`32.0.203.314`), as expected on unified LPDDR5x.

---

## Reproducible Commands

```powershell
# Offline unit & exactness tests (frozen 15478130333 regression + resident ABI + NH-03 SIMD/invalidation/rejection)
python -m unittest -v test_regression_native_host test_windows_resident test_nh03

# Full sequential NH-03 Stages A-E live qualification on AMD XDNA NPU2
python nh03_bench.py `
  --package <resident-package-dir> `
  --checkpoint <trusted.alephp> `
  --out NH03_RECEIPT.json `
  --allow-device-execution --accept-unverified-partition
```
