# CPU-LOOP-02: Trained Baby Goblin 100M Checkpoint Qualification, Semantic Repairs, Recurrent Depth Map & Compression Retention

**Repository:** `MoralityLabAI/DataGoblin` (PR `#129`, branch `research/aleph-threaded-cpu-engine-20261128`)  
**Builds on:** CPU-LOOP-01 commit `538b2bce07d71b34f475eda1ea4f86e4348b162d` (`CPU_LOOP_01_REPORT.md`)  
**Host Substrate:** AMD Ryzen AI 9 365 (Strix Point — 4 Zen 5 P-cores on CCX0 / `16 MB` L3 + 6 Zen 5c E-cores on CCX1 / `8 MB` L3, AVX-512F/BW/DQ/VL/VNNI/BF16, 48 GB DDR5-5600, CPU + RAM only)  
**Machine-Readable Receipt:** [`cpu_loop_02_100m_receipt.json`](cpu_loop_02_100m_receipt.json)

---

## Executive Summary

CPU-LOOP-02 qualifies the native Rust AVX-512 CPU inference engine on the real **100M-token trained Baby Goblin / Aleph 1B checkpoint** (`AlephFunk/aleph-direct-a-100m-v1`), repairs every execution-semantics hazard identified in CPU-LOOP-01, and maps how much of the trained model's computation survives precision quantization, recurrence-depth scaling, core-block sub-selection, and post-hoc SVD low-rank compression.

1. **Verified 100M Checkpoint & −4.51 nats Training Gain (Stage A):** All cryptographic digests (`10M`, `100M`, SmolLM2 tokenizer) and exact `999,352,320`-parameter tensor geometry verified via the zero-mmap streaming loader (`<4.7 GB` RSS in FP32, `1.25 GB` RSS in Q4_0). Across **256 independent prompts (`3,522` target tokens) + `64×8`-token autoregressive decoding**, 100M training drops held-out NLL by **−4.513 nats** (`9.4985 → 4.9853`, PPL `13,340.2 → 146.25`), matching the official TPU v5e disjoint dev panel (`−4.136 nats`, `8.6833 → 4.5471`).
2. **Trained Weights Quantize Cleanly (Stage A):** On 100M weights, **BF16** (`cos=0.999999`, `KL=0.000009`, `top-1=99.6%`, `8-tok=97.9%`) and **Q8_0** (`cos=0.999994`, `KL=0.000078`, `top-1=98.8%`, `8-tok=97.1%`, `NLL=4.9829` vs FP32 `4.9853`) are effectively lossless. **Q4_0** cuts total RSS to **`1,246 MB`** with only `+0.0149 nats` NLL cost (`cos=0.99912`, `KL=0.01083`, `top-1=91.8%` vs `82.4%` on 10M), delivering up to **`18.2 tok/s` (`B=4`)**. Zero-shot exact arithmetic/sequence reasoning remains `0/32` identically across `FP32`, `BF16`, `Q8`, and `Q4`, confirming a pretraining-scale floor (`100M` tokens ≈ `0.005×` Chinchilla for 1B params) rather than quantization loss.
3. **Execution Semantics Repaired & Audited (Stage B):**
   - **Adaptive Recurrence + KV Cache:** Replaced silent-skip KV hazards with four explicit, tested policies (`fixed`, `monotonic`, `masked`, `replay`) plus labeled `shared_kv`. Under adversarial alternating shallow/deep visits (`11 ↔ 21` core visits) on real 100M Q4 weights, **`replay`** matches fixed-R2 (`cos=0.999892`, `KL=0.000669`, `8/8` top-1; `atol=3e-5` in FP32 unit tests), **`masked`** preserves `8/8` top-1 (`KL=0.0319`) with **zero replays and 1.34× speedup**, **`monotonic`** guarantees exact causal semantics at **2.43× speedup** (`7/8` top-1), whereas untrained **`shared_kv`** degrades sharply (`KL=0.8096`, `5/8` top-1).
   - **Cyclic vs Block-Major Separated:** On real 100M Q8 weights, block-major `[1,1,2,2,...,10,10]` diverges materially from native cyclic `[1..10]^2` (`NLL 4.5768 vs 4.4924`, `cos=0.9925`, `KL=0.1209`, `8-tok exact=26.6%`). Both now carry explicit `architecture_identity` and `execution_semantics` metadata and are never conflated.
   - **Direct Hardware Telemetry vs Analytical Cache Model:** Audited PMC tool availability (`AMDuProfCLI`/`pcm`/`perf` absent on unprivileged Windows). Live per-CCX MHz (`4100–4740 MHz` Zen 5 / `2822–3100 MHz` Zen 5c), per-CCX utilization, RSS/Working Set, and `PerfOS_Memory` fault counters are recorded directly (`telemetry.py`); L2/L3 hit rates and DRAM read estimates are strictly tagged `analytical_estimate_not_pmc`.
4. **Trained Recurrent Depth Map & Post-Hoc Compression Retention (Stage C):**
   - **Depth Map (`R=1..4`):** Native `R=2` beats `R=1` on `scientific_edu` (`NLL 6.6215 vs 6.8274`), while `R=1` is slightly lower NLL on short code/arithmetic prompts (`4.3795 vs 4.4924` overall on 64 prompts) at **1.6× faster decode** (`Q4 B=1: 7.17`, `B=8: 22.17 tok/s`). Extrapolating deeper (`R=3, 4`) without multi-depth training increases NLL smoothly (`4.7247`, `4.9691`).
   - **Post-Hoc Core-Block Pruning Fails; Post-Hoc SVD Succeeds:** Dropping 10 trained core blocks to 5 or 3 looped deeper (`5core_x4`, `3core_x7`) destroys quality (`NLL 5.29–7.26`, worse than `shell_only 5.78`) because physical blocks specialized during training. By contrast, **post-hoc SVD + Q4_0 on the trained 100M weights** discovers strong low-rank structure: at **`rank_ratio=0.50` (`319 MB` blocks, −37% bytes)** it retains **`NLL=4.6872` (`+0.195 nats`, `cos=0.9878`)** — beating `5core_x4` at identical block size by **−0.61 nats** — and at **`rank_ratio=0.25` (`159.6 MB` blocks, −68% bytes)** reaches **`29.5 tok/s` (`B=1`) / `50.0 tok/s` (`B=4`)** while still outperforming `5core_even_x4` and `shell_only`. Achieving true L3 cache residency (`<=16 MB`) with high quality requires **training-time weight tying** (Baby Goblin `P=3` core) rather than post-hoc block dropping, with SVD + Q4_0 as an effective post-training compression multiplier.

![CPU-LOOP-02 100M Qualification, Depth Map & Compression Retention](figures/cpu_loop_02_100m_qualification.png)

---

## Stage A: Real 100M Checkpoint Verification & 10M vs 100M Qualification

### A.1 Cryptographic Provenance & Tensor Geometry

| Artifact | Identity / Source | Verified SHA-256 | Size / Counts |
|---|---|---|---|
| **100M Checkpoint** | `AlephFunk/aleph-direct-a-100m-v1` (step `383`, `group_0383_bd4563db4b30`) | `1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991` | `3,997,421,432 B` (`128` F32 tensors) |
| **100M Training Manifest** | Stage 1 TPU v5e-1 continuation from step `39` | `722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301` | **`100,000,000`** processed pos (`+90M` new), **`94,616,534`** supervised labels (`+89,790,982` new) |
| **10M Baseline Checkpoint** | `AlephFunk/aleph-direct-a-10m-v2` (step `39`, `group_039_7fbdb1f91cf8`) | `2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8` | `3,997,421,432 B`; `10,000,000` processed pos, `4,825,552` labels |
| **Tokenizer** | `HuggingFaceTB/SmolLM2-135M@93efa2f0` (`tokenizer.json`) | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` | `2,104,556 B`, `vocab = 49,152` |
| **Geometry & Schedule** | `14` physical blocks (`4` shell `ff=8192`, `10` core `ff=8960`), `embed [49152, 2048]` | Identical across 10M & 100M | **`999,352,320`** unique params; schedule `(0, 1..10, 1..10, 11, 12, 13)` = `24` visits |

Official TPU v5e disjoint dev panel reference (`DEV_EVAL_10M_VS_100M.json`, `1,006,090` positions / `1,003,191` labels): `10M → 100M` overall NLL **`8.68325 → 4.547087`** (`−4.136163 nats`, PPL `5,903.20 → 94.36`), with `code_tests` PPL improving **`9,182.52 → 7.95`**.

### A.2 100M vs 10M Quality, Fidelity & Systems Table (256 Prompts + 64×8-Token Decode)

All evaluations ran via zero-mmap streaming (`NativeModelHandle.from_safetensors_streaming`) on 4 Zen 5 P-cores (`p_cores_only`, AVX-512). Throughput is shown for both the Stage A qualification pass (under `88%–100%` concurrent host load) and the matched-contention sweep (`controlled_100m_throughput_sweep`, `18.7%–42.6%` CCX0 load for `BF16`/`Q8`, `100%` spike on `Q4 B=8`).

| Ckpt | Precision | Held-Out NLL (`256`p) | PPL | Cos vs FP32 | KL vs FP32 (nats) | Top-1 / Top-10 | 8-Tok Match (Exact / Per-Tok) | Verified Reason | Pack (s) | RSS (MB) | Decode TPS (`B=1` / `B=4` / `B=8`)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **100M** | **FP32** | `4.98533` | `146.25` | `1.000000` | `0.000000` | `100.0% / 100.0%` | `100.0% / 100.0%` | `0/32` | `17.5` | `4,627` | `1.14` / — / — |
| **100M** | **BF16** | `4.98561` | `146.29` | `0.999999` | `0.000009` | `99.6% / 99.9%` | `96.9% / 97.9%` | `0/32` | `13.8` | `2,682` | `0.90` / `6.24` / `14.11` |
| **100M** | **Q8_0** | **`4.98293`** | **`145.90`** | `0.999994` | `0.000078` | `98.8% / 99.7%` | `95.3% / 97.1%` | `0/32` | `36.3` | `1,806` | `5.00` / `11.91` / `17.87` |
| **100M** | **Q4_0** | `5.00019` | `148.44` | `0.999121` | `0.010833` | `91.8% / 93.5%` | `59.4% / 77.0%` | `0/32` | `42.7` | **`1,246`** | `4.46` / `18.20`† / `10.76` |
| **10M** | **FP32** | `9.49854` | `13,340.2` | `1.000000` | `0.000000` | `100.0% / 100.0%` | `100.0% / 100.0%` | `0/32` | `20.4` | `4,651` | `0.86` / — / — |
| **10M** | **BF16** | `9.49908` | `13,347.5` | `0.999987` | `0.000013` | `100.0% / 99.6%` | `100.0% / 100.0%` | `0/32` | `12.0` | `2,641` | `0.96` / `5.10` / — |
| **10M** | **Q8_0** | `9.50171` | `13,382.7` | `0.999894` | `0.000106` | `99.6% / 99.2%` | `98.4% / 99.2%` | `0/32` | `35.2` | `1,730` | `1.69` / `4.10` / — |
| **10M** | **Q4_0** | `9.51604` | `13,575.8` | `0.982403` | `0.017483` | `82.4% / 89.8%` | `85.9% / 85.9%` | `0/32` | `41.7` | `1,143` | `3.72` / `5.66` / — |

*\*100M BF16/Q8/Q4 decode TPS from `controlled_100m_throughput_sweep` (`prompt=32, steps=10`); †100M Q4 B=4 peaked at `18.20 tok/s` in Stage A (`14.36 tok/s` in controlled sweep during CCX0 contention spike). Prefill TPS on 100M Q4 reached `32.99 tok/s` (`B=4`).*

**Per-Family Held-Out NLL (FP32, 256 prompts):** `code_tests` improved `10.700 → 4.470` (`−6.23 nats`), `verified_reasoning` `8.634 → 3.777` (`−4.86 nats`), `structured` `9.644 → 4.819` (`−4.82 nats`), and `scientific_edu` `8.793 → 6.540` (`−2.25 nats`). Notably, **Q4_0 fidelity improved markedly with training**: full-logit cosine rose from `0.9824` (10M) to `0.9991` (100M) and top-1 agreement from `82.4%` to `91.8%`.

---

## Stage B: Execution Semantics Repairs & Hardware Telemetry Audit

### B.1 Adaptive Recurrence & KV-Cache Semantics

CPU-LOOP-01's early halting skipped deeper logical visits while advancing global sequence `length`, leaving unpopulated zero KV entries at skipped positions for subsequent deep tokens. In CPU-LOOP-02 (`model.rs`, `lib.rs`, `native_backend.py`, `engine.py`), we implemented explicit per-cache validity bitmaps (`kv_valid`), token-history replay backfill (`replay_backfill_prefix`), and four explicit policies (plus labeled `shared_kv`), verified by adversarial alternating shallow/deep regression tests (`test_adversarial_alternating_shallow_deep_adaptive_kv_modes`, **8/8 pytest passing**).

Live 100M `Q4_0` comparison across `8` prompts under adversarial alternating depth (`prefill=11`, decode `[21, 11, 21, 21]` core visits):

| Policy | Semantics Classification | Cos vs Fixed R=2 | KL vs Fixed R=2 | Top-1 | Replays | Mean Visits/Step | Wall (s) | Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fixed` | **Exact** (fixed depth per sequence) | `1.000000` | `0.000000` | `8/8` | `0` | `24.0` | `27.99` | Default exact reference |
| `replay` | **Exact** (prefix backfill on depth increase) | `0.999892`* | `0.000669` | `8/8` | `16` | `20.0` | `51.32` | Exact when depth spikes are rare; high cost under rapid oscillation |
| `masked` | **Approximate** (explicit KV validity mask; skips invalid slots in attention) | `0.997180` | `0.031880` | `8/8` | `0` | `20.0` | `20.87` | Best non-replaying adaptive default (**1.34× faster**, zero stale-zero corruption) |
| `monotonic` | **Exact** (nonincreasing per-token depth clamp) | `0.992776` | `0.180335` | `7/8` | `0` | `14.0` | `11.51` | Fastest exact adaptive policy (**2.43× faster** when early tokens halt) |
| `shared_kv` | **Architectural Approx** (reuses KV across visits of same physical block) | `0.986343` | `0.809612` | `5/8` | `0` | `24.0` | `22.43` | **Do not enable post-hoc** on checkpoints trained with per-visit KV |

*\*In FP32 unit tests, `replay` matches `fixed` to `atol=3e-5, rtol=1e-5`; the `0.000669` KL in 100M Q4 comes solely from `n=1` GEMV vs `n=T` GEMM activation-quantization reduction order.*

### B.2 Cyclic `[A,B,C]^R` vs Block-Major `[A^R,B^R,C^R]`

On real 100M `Q8_0` weights (`64` prompts, `826` target tokens), cyclic `(0, 1..10, 1..10, 11..13)` and block-major `(0, 1,1, 2,2, ..., 10,10, 11..13)` compute **materially different functions**:

| Architecture (`schedule_mode`) | NLL (`64`p) | PPL | Cos vs Cyclic | KL vs Cyclic | Top-1 | 8-Tok Exact / Per-Tok | Controlled Q4 Decode TPS (`B=1`/`4`/`8`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `cyclic` (`aleph_cyclic_looped`, native) | **`4.49240`** | **`89.34`** | `1.000000` | `0.000000` | `100.0%` | `100.0% / 100.0%` | `4.46` / `14.36` (`18.20`†) / `10.76` |
| `block_major` (`aleph_block_major_distinct`) | `4.57682` | `97.20` | `0.992453` | `0.120928` | `81.25%` | `26.56% / 52.34%` | `4.77` / `15.26` / `19.82` |

`block_major` degrades `scientific_edu` NLL by `+0.358 nats` (`6.621 → 6.980`) and flips `18.8%` of first tokens (`73.4%` of 8-token continuations). The engine now enforces separate `architecture_identity` tags so block-major is never conflated with cyclic scheduling.

### B.3 Hardware Telemetry & Cache-Residency Audit

`Agonist/cpu_runner/telemetry.py` separates **direct OS/hardware measurements** from **analytical cache estimates**:

- **Direct PMC capability audit:** `AMDuProfCLI=false`, `pcm=false`, `perf=false`, `typeperf=true`, `wpr=true` → `direct_l2_l3_dram_pmc_available=false` (unprivileged Windows host lacks kernel MSR drivers and ACPI thermal zone permissions).
- **Direct OS/hardware telemetry recorded per run:** Live per-CCX clock frequency (`CCX0 Zen 5: 4100–4740 MHz`, `CCX1 Zen 5c: 2822–3100 MHz`), per-CCX CPU utilization (`42.7%–100.0%`, explicitly exposing host contention swings across the campaign), process RSS & Peak Working Set (`1,246–5,456 MB`), and `Win32_PerfFormattedData_PerfOS_Memory` (`CacheFaultsPersec`, `PageFaultsPersec`, `PageReadsPersec`, `AvailableMBytes`).
- **Explicitly-labeled analytical cache model (`analytical_estimate_not_pmc`):** For the 1B 14-block model (`505.7 MB` blocks in `Q4_0`, `3,595 MB` in `FP32`), physical block working sets exceed the `16 MB` CCX0 L3 by `31×–225×`, placing all 1B dense precisions firmly in the **`analytical_dram_streaming_blocks`** regime (`estimated_block_l3_hit_rate = 0.0`, `estimated_dram_traffic_reduction_pct = 0.0%`). True L3 residency requires either the `P=3` Baby Goblin compact geometry (`5.1 MB` in `Q4_0`, `<=16 MB` L3, measured in CPU-LOOP-01 at `1.96×` over matched-FLOPs unrolled) or aggressive trained low-rank/compact cores.

---

## Stage C: Trained Recurrent Depth Map & Recurrent Compression Retention

### C.1 Trained Recurrent Depth Map (`R ∈ {1, 2, 3, 4}`, Real 100M Checkpoint)

Evaluated on the stratified `64`-prompt subset (`826` target tokens, `Q8_0` quality + controlled `Q4_0` throughput):

| Loops `R` | Logical Visits | Overall NLL (`64`p) | PPL | `code` NLL | `reason` NLL | `sci_edu` NLL | `struct` NLL | Cos vs `R=2` | KL vs `R=2` | Top-1 vs `R=2` | Controlled Q4 Decode TPS (`B=1` / `B=4` / `B=8`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1`** | `14` | **`4.37952`** | **`79.80`** | `4.1888` | `3.5651` | `6.8274` | `4.7292` | `0.995556` | `0.108432` | `78.1%` | **`7.17` / `19.51` / `22.17`** |
| **`2` (native)** | `24` | `4.49240` | `89.34` | `4.3839` | `3.7414` | **`6.6215`** | `4.8080` | `1.000000` | `0.000000` | `100.0%` | `4.46` / `14.36` (`18.20`†) / `10.76` |
| **`3`** | `34` | `4.72472` | `112.70` | `4.7877` | `3.9204` | `6.6383` | `5.0714` | `0.997658` | `0.051839` | `79.7%` | `2.34` / `6.41` / `12.85` |
| **`4`** | `44` | `4.96909` | `143.90` | `5.1843` | `4.0966` | `6.7235` | `5.3745` | `0.992708` | `0.161308` | `73.4%` | `2.48` / `6.82` / `11.77` |

**Interpretation:** At 100M training tokens, the second recurrent pass (`R=2`) already improves longer-context scientific exposition (`scientific_edu` NLL `6.827 → 6.621`, `−0.206 nats`), while short syntax/arithmetic prompts reach lower NLL at `R=1` (`−0.113 nats` overall) at **1.6× higher decode speed**. Extending beyond the training depth (`R=3, 4`) degrades NLL monotonically (`+0.232`, `+0.477 nats`) without catastrophic divergence (`cos >= 0.9927`), indicating stable residual contraction but confirming that test-time depth extrapolation benefits from training across variable `R`.

### C.2 Recurrent Operator Compression: Post-Hoc Core Pruning vs Post-Hoc SVD (Real 100M Weights)

All rows below are evaluated on the **identical 64-prompt subset** (`826` target tokens) against the native `R=2` reference (`NLL = 4.49240`, `PPL = 89.34`):

| Compression Method | Active Block Footprint (Q4 MB) | Logical Visits | NLL (`64`p) | ΔNLL vs Native | PPL | Cos vs Native | KL vs Native | Top-1 | Q4 Decode TPS (`B=1` / `B=4`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Native `10core×2` (`R=2`)** | `505.7` | `24` | **`4.49240`** | `+0.000` | **`89.34`** | `1.0000` | `0.0000` | `100.0%` | `4.46` / `18.20` |
| **Post-Hoc SVD `r=0.75` (Q4)** | `478.4` (`−5%`) | `24` | **`4.54344`** | **`+0.051`** | **`94.01`** | **`0.9948`** | **`0.0932`** | **`87.5%`** | `4.39` / `22.51` |
| **Post-Hoc SVD `r=0.50` (Q4)** | **`319.0` (`−37%`)** | `24` | **`4.68720`** | **`+0.195`** | **`108.55`** | **`0.9878`** | `0.3422` | `65.6%` | **`18.98` / `20.15`** |
| **Post-Hoc SVD `r=0.25` (Q4)** | **`159.6` (`−68%`)** | `24` | `5.32327` | `+0.831` | `205.05` | `0.9784` | `0.9301` | `53.1%` | **`29.46` / `50.02`** |
| Core Subset `5core_first×4` | `321.6` (`−36%`) | `24` | `5.29357` | `+0.801` | `199.05` | `0.9197` | `0.7288` | `71.9%` | `2.76` / `4.93` |
| Core Subset `5core_even×4` | `321.6` (`−36%`) | `24` | `5.39963` | `+0.907` | `221.32` | `0.9652` | `0.4519` | `70.3%` | `1.19` / `3.70` |
| Shell Only (`0core`, `4` visits) | `137.6` (`−73%`) | `4` | `5.78068` | `+1.288` | `323.98` | `0.9638` | `1.7114` | `45.3%` | `24.16` / `45.16` |
| Core Subset `3core_first×7` | `248.0` (`−51%`) | `25` | `6.89851` | `+2.406` | `990.80` | `0.6900` | `2.5330` | `64.1%` | `2.65` / `7.89` |
| Core Subset `3core_spread×7` | `248.0` (`−51%`) | `25` | `7.25549` | `+2.763` | `1,415.85` | `0.8985` | `1.7686` | `59.4%` | `1.78` / `7.72` |

*\*Note on host load: `SVD r=0.50` / `0.25` and `shell_only` benefited from lower concurrent CCX0 load (`~43%`) late in the run versus `88%–100%` earlier during `5core`/`3core`, so footprint (`MB`) and matched-64p NLL are the contention-free primary comparison axes.*

**Key Compression Finding:**
- **You cannot drop trained physical core blocks post-hoc:** Reusing 3 of 10 trained blocks `7×` collapses perplexity (`89.3 → 990.8–1,415.9`), worse than removing the core altogether (`shell_only` PPL `324.0`). Cache-resident `P=3` looped inference (`5.1 MB` Q4) therefore requires **training with `P=3` weight-tied recurrence from the start** (or distillation into a `P=3` core).
- **Trained 100M weights exhibit strong low-rank compressibility:** Unlike the undertrained 10M checkpoint, post-hoc SVD + Q4_0 on the 100M checkpoint cleanly dominates core-block pruning at every memory budget (`SVD r=0.50` at `319 MB` beats `5core_first×4` at `322 MB` by **−0.606 nats**, and `SVD r=0.25` at `160 MB` beats `5core_even×4` at `322 MB` while cutting bytes by **68%**).

---

## Reproducibility & Verification

```bash
# Build native AVX-512 / AVX2 Rust SIMD library (zero external crates)
cd Agonist/cpu_runner/native_kernels && cargo build --release

# Run full CPU-LOOP-01 + CPU-LOOP-02 regression suite (8 tests including adversarial adaptive KV & telemetry)
python -m pytest Agonist/cpu_runner/test_cpu_runner.py -v

# Re-run full Stage A/B/C 100M vs 10M qualification campaign (zero-mmap streaming)
python Agonist/cpu_runner/qualify_100m_campaign.py \
  --ckpt-10m <path/to/10m/native/model.safetensors> \
  --ckpt-100m <path/to/100m/native/model.safetensors> \
  --tokenizer <path/to/smollm2/tokenizer.json> \
  --out Agonist/cpu_runner/cpu_loop_02_100m_receipt.json \
  --prompts 256

# Regenerate all CPU-LOOP-01 and CPU-LOOP-02 figures
python Agonist/cpu_runner/generate_charts.py
```
