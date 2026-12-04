# CPU-LOOP-01: Baby Goblin 3-Layer Looped CPU Inference Engine & Architecture Performance Map

**Target Architecture:** 3-physical-layer deeply-looped Baby Goblin (`P = 3` weight-tied GQA + SwiGLU + interleaved-RoPE + pre-RMSNorm blocks looped `R = 4..24` times) and native 14-block Baby Goblin / Aleph direct-A (`999,352,320` unique parameters, 24 logical visits).  
**Test Host:** AMD Ryzen AI 9 365 (Strix Point — hybrid **4 Zen 5 P-cores** sharing **16 MB L3 CCX0** + **6 Zen 5c E-cores** sharing **8 MB L3 CCX1**, 10 physical cores / 20 logical threads, 1 MB private L2/core, 48 GB DDR5-5600). Full AVX-512 support verified via CPUID: `AVX-512F/BW/DQ/VL`, **`AVX-512 VNNI`** (`vpdpbusd`), **`AVX-512 BF16`** (`vdpbf16ps`), `AVX2+FMA`.  
**Deliverable:** Zero-dependency native Rust SIMD inference library (`Agonist/cpu_runner/native_kernels/`) integrated into `Agonist/cpu_runner/engine.py` with full PR #129 backwards compatibility.

![CPU-LOOP-01 Architecture Performance Map](figures/cpu_loop_01_architecture_map.png)

---

## 1. Executive Summary & Optimal Configurations

| Workload Target | Winning Configuration | Measured Throughput | Speedup vs Baseline |
|---|---|---:|---|
| **Max Single-Stream TPS** (BabyGoblin-3L-512, 24 logical layers) | Native `Q4_0` (`5.1 MB` blocks, L3-resident), `4T` CCX0-local (`4T_2P_SMT` / `10T_Phys`) | **357.2 tok/s** (`1,221 tok/s` at `R=1`, `279–357 tok/s` at `R=8`, `165 tok/s` at `R=16` block-major) | **9.7×–11.1×** over PyTorch `bf16`/`fp32` (`36.8`/`32.1 tok/s`) |
| **Max Aggregate TPS** (BabyGoblin-3L-512, 24 logical layers) | Native **`BF16` (`vdpbf16ps`)**, `4T_P` CCX0-local, `B = 64` | **903.8 agg tok/s** (`14.1 tok/s/row`) | **4.4×** over PyTorch `bf16` `B=8` (`205.6 tok/s`) |
| **Max Q4 Aggregate TPS** (BabyGoblin-3L-512, 24 logical layers) | Native `Q4_0`, **`10T_CCX_Split`** (4P CCX0 + 6E CCX1 lock-free dual-pool), `B = 32` | **437.7 agg tok/s** (`365.6` at `B=8` vs `205.5` unified `10T`) | **1.78×** over unified `10T` barrier pool |
| **Matched Executed FLOPs** (`3L × 8` vs `24L × 1` unrolled, `Q4`) | 3-layer looped (`5.1 MB`, L3-resident) vs 24-layer conventional (`40.8 MB`, DRAM spill) | **142.8 vs 73.0 tok/s** (`B=1`) | **1.96× faster** at identical FLOPs + **8× less block RAM** |
| **Parallel Heterogeneous Modules** (wide + narrow recurrent blocks) | Dual-CCX concurrent execution (`CCX0 Zen 5` + `CCX1 Zen 5c`) vs unified `10T` sequential | `1,516 µs` vs `5,729 µs` (`Q4 B=1`); `3,075 µs` vs `8,963 µs` (`B=4`) | **3.78×** (`B=1`), **2.92×** (`B=4`), **2.59×** (`B=8`) |
| **Adaptive Recurrence Depth** (`R_max=16` → 48 max visits, `Q4 B=1`) | Residual-delta early halting (`tau=0.15` → `12.6` visits; `tau=0.30` → `7.0` visits) | **249.2 → 635.0 tok/s** (vs `105.8` fixed 48-visit) | **2.36×–6.00×** dynamic speedup |
| **Real Trained 1B Checkpoint** (`2e40e32d...`, 14 blocks, 24 visits) | Zero-mmap streaming native `Q4_0` (`505.7 MB` blocks) & `Q8_0` (`1,011 MB` blocks) | **4/4 exact top-1 agreement** (`[28, 30, 28, 33]`), `28.3 agg tok/s` (`B=4`) under 99% host load | Peak load RAM **<1.0 GB** (vs 8 GB naive FP32 load) |

---

## 2. Empirical Hardware Substrate & Cache-Residency Boundary

Measured with native AVX-512 streaming loads (`aleph_bench_mem_bw`):

| Working Set | `4T_P` (CCX0 16 MB L3, idle) | `4T_P` (contended run) | `10T_Phys` (idle) | `10T_Phys` (contended) | Hardware Regime |
|---:|---:|---:|---:|---:|---|
| 0.5 MB | **592.4 GB/s** | 323.1 GB/s | 97.4 GB/s | 151.6 GB/s | Private L2 (1 MB/core) |
| 2.0 MB | **929.4 GB/s** | 294.4 GB/s | 297.1 GB/s | 307.7 GB/s | Aggregate L2 |
| 4.0 MB | **554.6 GB/s** | 364.4 GB/s | 215.1 GB/s | **502.8 GB/s** | L2 + L3 transition |
| 8.0 MB | **452.4 GB/s** | 183.7 GB/s | 224.4 GB/s | 428.1 GB/s | **CCX0 16 MB L3 hot zone** |
| 12.0 MB | **422.1 GB/s** | 88.4 GB/s | **383.3 GB/s** | 103.5 GB/s | **CCX0 L3 resident** |
| 16.0 MB | **335.4 GB/s** | 43.5 GB/s | 264.0 GB/s | 114.5 GB/s | CCX0 L3 ceiling |
| 24.0 MB | 138.9 GB/s | 34.9 GB/s | 110.3 GB/s | 44.6 GB/s | Total L3 ceiling (16+8 MB) |
| 128.0 MB | **38.2 GB/s** | 66.9 GB/s | **38.7 GB/s** | 42.0 GB/s | **DDR5-5600 DRAM wall** |

**Key Finding — The 10× Cache-Residency Cliff:** Sustained read bandwidth drops **10×** between **12–16 MB (335–422 GB/s in L3)** and **>32 MB (~38–42 GB/s in DRAM)**. On pure GEMM microbenchmarks (`1B_FFN 8960×2048` on `4T_P`), quantizing a single layer from FP32 (`73.4 MB`, `36.1 GB/s`, `18.0 GF/s`) to Q4 (`10.3 MB`, **100% CCX0 L3-resident**) raises effective weight bandwidth to **107.5 GB/s (2.8× DRAM wall)** and compute to **382.4 GF/s (`21.2×` speedup, `96.0 µs` vs `2,035 µs`)**, hitting **560.2 GF/s** at `B=16` on just 4 Zen 5 P-cores.

---

## 3. All 12 Investigation Axes (Baby Goblin 3-Layer Architecture)

![CPU-LOOP-01 Kernel, Heterogeneity, KV-Cache & Adaptive Depth Deep Dive](figures/cpu_loop_01_deep_dive.png)

### 3.1 Physical Cores vs SMT, Affinity & Persistent Worker Pools
- **Single-stream (`B=1`) BabyGoblin-3L-512 Q4 (`R=8`, 24 visits):** peaks at **2–4 threads within CCX0** (`2T_P = 243.3 tok/s`, `4T_2P_SMT = 357.2 tok/s`, `4T_OS = 219.3 tok/s`). Crossing into CCX1 in a single unified barrier pool degrades `B=1` latency (`8T_Phys = 93.5`, `10T_AllPhys = 123.6`), and oversubscribing SMT collapses throughput (`16T = 45.0`, `20T_AllSMT = 36.4 tok/s` — **9.8× slower than peak!**).
- **Root Cause on Hybrid Zen 5 + Zen 5c:** Single-core AVX-512 GEMM throughput is **3.5× higher** on CCX0 Zen 5 P-cores (`95.6 GF/s/core`) than on CCX1 Zen 5c E-cores (`26.7 GF/s/core`), and CCX1's L3 is half as large (`8 MB` vs `16 MB`). Lock-free dynamic work-stealing (`AtomicUsize::fetch_add`) + yield-aware barrier waits (`SwitchToThread` after 1,024 spins) prevented 20× preemption convoys under multi-tenant host load.
- **Batched `B=8..32` Winner — `10T_CCX_Split`:** Partitioning the batch asymmetrically (~65% rows to CCX0 4P, ~35% rows to CCX1 6E) with two completely independent worker pools eliminates every cross-CCX barrier, lifting Q4 `B=8` from `205.5 → 365.6 agg tok/s` (**1.78×**) and peaking at **437.7 agg tok/s** at `B=32`.

### 3.2 ISA Acceleration (`Scalar` vs `AVX2` vs `AVX-512`) & Kernels (`FP32`, `BF16`, `Q8_0`, `Q4_0`)
- All four native precision formats (`fp32`, `bf16`, `q8_0`, `q4_0`) pass **1-block bit-level ISA verification** across `Scalar`, `AVX2`, and `AVX-512` (`max_abs_diff <= 1.53e-5`).
- **Native AVX-512 BF16 (`vdpbf16ps`) dominates batched throughput:** At `B=8` (`396.5 tok/s`) through `B=64` (**`903.8 agg tok/s`**), `vdpbf16ps` executes 32 BF16 FMAs per instruction directly into FP32 accumulators with zero per-group dequantization scales — **2.3× faster than `FP32`** and **2.1× faster than `Q4_0`** once arithmetic intensity exceeds the memory wall (`B >= 4`).
- **Native `Q4_0` (`0.5625 B/wt`, 7.11× compression) dominates single-stream (`B=1`) & cache-limited regimes:** Keeps BabyGoblin-3L-512 blocks at **`5.10 MB`** (100% CCX0 L3-resident) and BabyGoblin-3L-1024 blocks at **`20.37 MB`** (total L3-resident), beating PyTorch FP32/BF16 by **4×–11×** at `B=1`.
- **Prepacked `NR=4` Tiles vs Row-Major:** Eliminates strided multi-row loads on large K; improves `B=1` BF16 by `+18%` (`138.1` vs `117.0`), FP32 by `+51%` (`50.6` vs `33.6`), and Q4 by `+86%` (`128.3` vs `69.1`).

### 3.3 Cache-Aware Recurrent Scheduling, Cache Residency & DRAM Traffic Reduction
- **Vocabulary / LM-Head Eviction Insight:** With SmolLM2's `49,152` vocab, the tied LM head (`49152 × 512`) occupies `14.2 MB` in Q4 (`100.7 MB` in FP32) — **2.8× larger than all 3 physical layers (`5.1 MB` Q4)**. At `R=1`, the LM head dominates and evicts blocks from CCX0's 16 MB L3 after every token. At **`R=8..24` (24–72 visits)**, the 3 physical layers remain L3-resident across all `R` loops before touching the LM head once:
  - **Analytical DRAM traffic reduction:** Unrolled 24-layer Q4 (`40.8 MB` blocks + `14.2 MB` LM head = `55.0 MB/tok`) streams **55.0 MB/tok** from DRAM. Looped `3L × 8` Q4 loads the `5.1 MB` physical blocks **once** into L3 (reused 8× from L3 at `>300 GB/s`) + `14.2 MB` LM head = **`19.3 MB/tok` DRAM traffic (65% total DRAM reduction; 87.5% block DRAM reduction!)**, and at `R=16` (48 layers) cuts block DRAM traffic by **93.8% (16×)** (`5.1 MB` vs `81.6 MB`).
- **Cyclic `[0,1,2]^R` vs Block-Major `[0^R, 1^R, 2^R]` Scheduling:** At deep recurrence (`R=16`, 48 visits), keeping one physical block (`1.7 MB` Q4 / `6.0 MB` BF16) pinned in L2/L3 across `R` consecutive iterations boosts throughput by **`+18.2%` in Q4 (`139.9 → 165.4 tok/s`)** and **`+14.0%` in BF16 (`116.9 → 133.3 tok/s`, hitting `45.3 GB/s` = `1.08×` DRAM wall)**.

### 3.4 Conventional Non-Looped Comparison (Matched Executed FLOPs & Matched Unique Params)
| Scenario (Matched Executed FLOPs) | Precision | Looped Blk | Unrolled Blk | Looped `B=1` | Unrolled `B=1` | `B=1` Speedup | `B=8` Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| `512w` `3L×8` vs `24L×1` (24L) | `Q4` | **5.1 MB** (L3) | 40.8 MB (DRAM) | **142.8** | 73.0 | **1.96×** | **1.07×** |
| `512w` `3L×8` vs `24L×1` (24L) | `BF16` | **18.1 MB** (L3) | 144.8 MB (DRAM) | **67.3** | 42.0 | **1.60×** | 0.76× |
| `512w` `3L×16` vs `48L×1` (48L) | `Q4` | **5.1 MB** (L3) | 81.6 MB (DRAM) | **90.3** | 57.7 | **1.56×** | **1.06×** |
| `512w` `3L×16` vs `48L×1` (48L) | `Q8` | **10.2 MB** (L3) | 163.0 MB (DRAM) | **75.6** | 58.8 | **1.29×** | 0.75× |
| `1024w` `3L×8` vs `24L×1` (24L) | `Q4` | **20.4 MB** (L3) | 163.0 MB (DRAM) | **58.3** | 50.9 | **1.15×** | 0.97× |
| `1024w` `3L×8` vs `24L×1` (24L) | `Q8` | 40.7 MB (DRAM) | 325.8 MB (DRAM) | 34.7 | 36.8 | 0.94× | 0.87× |
| `1024w` `3L×8` vs `24L×1` (24L) | `BF16` | 72.4 MB (DRAM) | 579.0 MB (DRAM) | 27.2 | 28.4 | 0.96× | 0.96× |

**Exact Crossover Law:** Looped weight-tying delivers up to **1.96× higher CPU single-stream TPS at identical FLOPs** whenever the physical weight arena stays below the **24 MB L3 boundary** (`<= 20.4 MB`). Once physical blocks exceed L3 (`40.7 MB+`), looped and conventional converge to DRAM-bandwidth parity (`~0.95×–1.0×`), while the looped model still saves **8×–16× system RAM**.

### 3.5 Parallel Heterogeneous Modules, KV-Cache Locality, BPD/SVD & Adaptive Depth
- **Parallel Heterogeneous Recurrent Modules:** Pinning a wide recurrent module (`width=1024`) to CCX0 Zen 5 (`4T`) and a narrow companion module (`width=512`) to CCX1 Zen 5c (`6T`) concurrently achieves **`3.78×` (`B=1`), `2.92×` (`B=4`), `2.59×` (`B=8`), and `1.54×` (`B=16`)** speedup in Q4 over running both sequentially on a unified 10-core pool.
- **KV-Cache Bandwidth & Locality (`B=4`, 24 logical visits, `ctx=128..1984`):** At `ctx=1984`, per-visit FP32 KV balloons to **`196.6 MB`** (`39×` larger than the `5.1 MB` Q4 weights!), slashing decode TPS from `272.7 → 66.6 tok/s` (`4.1×` drop). Switching KV to **BF16 (`98.3 MB`)** recovers **+45% (`96.5 tok/s`)**; **Q8 KV (`52.2 MB`)** cuts KV RAM by **3.8×** (`73.8 tok/s`); **Shared-Block KV (`24.6 MB`, 8× smaller)** delivers **`75.6–186.5 tok/s`** where architecturally permitted.
- **BPD/SVD Low-Rank Recurrent Compression:** Compressing `3L-1024` Q4 from `20.4 MB → 13.7 MB (rank 0.5) → 6.9 MB (rank 0.25) → 3.5 MB (rank 0.125)` pushes the entire 3-layer core inside CCX0's 16 MB L3 (`+18%` at `B=1`, `+20%` at `B=8`, and **`5.8×` on `3L-2048` `B=4`** from `4.9 → 28.3 tok/s`). However, real-checkpoint testing proves post-hoc SVD without retraining collapses logit cosine across 8 loops (`0.437` at `0.50`, `0.108` at `0.25`) — **low-rank/BPD factorization must be trained natively, not applied post-hoc**.
- **Adaptive Recurrence Depth:** Residual-delta early halting (`||Δh|| / ||h|| < tau`) on `R_max=16` (48 max visits) scales single-stream TPS smoothly from `105.8 tok/s` (`48.0` visits) → `152.1` (`43.0` visits) → `249.2` (`12.6` visits) → **`635.0 tok/s`** (`7.0` visits, **6.0× speedup**).

---

## 4. Real Trained Checkpoint Qualification (`AlephFunk/aleph-direct-a-10m-v2`)

Verified against the pinned FP32 native checkpoint (`3,997,421,432` bytes, SHA-256 `2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8`) and all 4 prompts in `token_checks.json` using our zero-mmap block-streaming loader (`< 1.0 GB` peak RAM for 1B Q4; zero Windows `os error 1455` even with `1.89 GB` free RAM):

| Model / Precision | Block Bytes | Total Bytes | Top-1 vs FP32 | Mean Cosine | Mean MAE | `B=1` Decode | `B=4` Agg Decode |
|---|---:|---:|---|---:|---:|---:|---:|
| **Real 14-block Baby Goblin (24 visits) — `Q4_0`** | 505.7 MB | 965.0 MB | **4/4 exact** | — | — | 11.1 tok/s* | **28.3 tok/s*** |
| **Real 14-block Baby Goblin (24 visits) — `Q8_0`** | 1,011.2 MB | 1,527.1 MB | **4/4 exact** | — | — | 6.5 tok/s* | 10.6 tok/s* |
| *External `llama.cpp` unrolled-24L `Q4_K_M` (`4T`, idle)* | *—* | *1,027.7 MB* | *4/4 exact* | *—* | *—* | *36.4 tok/s* | *—* |
| Real 3-layer core slice (`blocks 1..3 × 8`) — `BF16` | 393.3 MB | — | **4/4 exact** | **0.999975** | 0.00564 | 0.8 tok/s* | 2.6 tok/s* |
| Real 3-layer core slice (`blocks 1..3 × 8`) — `Q8_0` | 221.2 MB | — | **3/4** | **0.999802** | 0.01579 | 0.9 tok/s* | 3.0 tok/s* |
| Real 3-layer core slice (`blocks 1..3 × 8`) — `Q4_0` | 110.6 MB | — | 1/4 | 0.967767 | 0.20210 | 2.0 tok/s* | 4.9 tok/s* |
| Real 3-layer core slice — `Q4_0 + SVD 0.50` (post-hoc) | 69.5 MB | — | 0/4 | 0.437128 | 0.84301 | 0.8 tok/s* | 2.8 tok/s* |
| Real 3-layer core slice — `Q4_0 + SVD 0.25` (post-hoc) | 34.8 MB | — | 0/4 | 0.107776 | 1.06471 | 3.2 tok/s* | **28.3 tok/s*** |

*\*Real-checkpoint runs executed under ~99% concurrent host CPU utilization and <1.9 GB available RAM (receipted transparently in `real_checkpoint_receipt.json`).*

---

## 5. Architectural Recommendations for CPU-Native Baby Goblin Deployment

1. **Size the 3 physical layers to stay under `16 MB` in `Q4_0` (`<= 28M` block parameters, e.g. `width=512–896, ff=1536–2560`):** This guarantees **100% CCX0 L3 residency across all `R` loops**, unlocking **1.5×–2.0× faster single-stream decode than matched-FLOPs unrolled models** and **87–94% lower block DRAM traffic**.
2. **Use `Q4_0` (`4T` CCX0-local) for single-stream latency, and `BF16` (`vdpbf16ps`, `4T_P` or `10T_CCX_Split`) for batched throughput (`B >= 8`):** On Zen 5, native `vdpbf16ps` hits **903.8 agg tok/s** at `B=64` with `0.999975` cosine fidelity.
3. **Never span a single barrier pool across Zen 5 + Zen 5c CCXs or SMT siblings on small looped layers:** Pin single-stream work to CCX0 P-cores (`2–4T`); use **lock-free asymmetric `ccx_split`** (`~65%` CCX0 / `~35%` CCX1) for multi-stream batches and dual-module heterogeneous recurrence (**up to 3.78× speedup**).
4. **Quantize KV-cache to `BF16` or `Q8` for contexts `>= 512` at deep recurrence (`R >= 8`):** Per-visit FP32 KV otherwise exceeds 3-layer Q4 weights by `39×` at 2K context.
5. **Use zero-mmap streaming checkpoint loading (`from_safetensors_streaming`)** to pack weights directly from disk into `Q4`/`Q8`/`BF16` without allocating duplicate FP32 copies.

## Reproducibility Receipts
- 11-axis Baby Goblin 3-layer benchmark receipt: [`baby_goblin_3l_receipt.json`](baby_goblin_3l_receipt.json)
- Real 999.35M Baby Goblin/Aleph checkpoint receipt: [`real_checkpoint_receipt.json`](real_checkpoint_receipt.json)
- Benchmark & qualification runners: [`bench_baby_goblin.py`](bench_baby_goblin.py), [`qualify_real_checkpoint.py`](qualify_real_checkpoint.py), [`generate_charts.py`](generate_charts.py), [`test_cpu_runner.py`](test_cpu_runner.py)
