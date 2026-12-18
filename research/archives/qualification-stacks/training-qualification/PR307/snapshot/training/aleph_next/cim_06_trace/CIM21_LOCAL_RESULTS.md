# CIM-21: Local RTX 5080 CUDA Synthetic Transfer Qualification Results

2026-12-08. Executed against pinned handoff commit `2a66b266c5e60589b5e3b738c4ee85ba8cdb0f4d` (`training/aleph_next/cim_06_trace`, branch `research/cim-06-native-trace-20261207`, draft PR `#307`), following `AGENTS.md` and `CIM21_EXECUTION.md`.

## Decision and verdict

**Verdict: `PARTIAL`**

- **Stage 1 (`micro`)**: **`MICRO_GATE_PASS`** — `114,081,792` submitted bytes (exact match to frozen CPU expectation), 4 payload sizes × 5 measured repeats, allocator peaks within `128 MiB` cap (`16,777,216 B` allocated, `23,068,672 B` reserved).
- **Stage 2 (`single`)**: **`CPU_LEDGER_PARITY_PASS`** — `458,791,364` submitted bytes and deterministic CPU ledger `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` independently recomputed and verified bit-for-bit across all 6 cells, 4 arms, and 3 timed repeats plus audit; allocator peaks within `128 MiB` cap (`182,784 B` allocated, `2,097,152 B` reserved).
- **Stage 3 (`mixed`)**: **`STOPPED_RLIMIT_CPU`** — terminated by the harness's registered `RLIMIT_CPU` hard ceiling (`--cpu-seconds 180`, soft/hard `180/181 s`) with exit code `152` (`128 + 24 = SIGXCPU`) at `183.278 s` wall time before writing a receipt. Execution stopped immediately per protocol; no retry and no automatic resource-cap increase.

Scope is synthetic `uint8` CUDA transfer qualification only. No checkpoint downloads, model weights, training, real KV allocations, actual inference, persistent planner integration, or asynchronous transfer optimizations were performed. Stopped for operator review.

## Environment, GPU identity, and admission window

- **Runtime**: WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`, Ubuntu 24.04.5 LTS), Python `3.12.3`, PyTorch `2.13.0+cu129` (CUDA `12.9`), NVIDIA driver `577.05`, `pytest 9.2.0`, `ruff 0.17.6`.
- **Physical GPU identity (`cuda:0`)**: `NVIDIA GeForce RTX 5080 Laptop GPU`, compute capability `(12, 0)` (`sm_120`), `16,303 MiB` (`17,094,475,776 B`) total device memory, `15,915 MiB` VRAMorama-reportable pool (`512 MiB` headroom).
- **Preflight integrity**: `sha256sum -c training/aleph_next/cim_06_trace/CIM21_SHA256SUMS` passed `4/4 OK` in a separate clean worktree at `2a66b266c5e60589b5e3b738c4ee85ba8cdb0f4d`.
- **VRAMorama admission and active job preservation**:
  - Pre-admission queue state: one active host GPU workload holding `4,581 MiB` (`4,586 MiB` total in use on card, `11–19%` GPU utilization; preserved untouched and verified still active post-run), one deferred `12,800 MiB` queue reservation waiting behind that active workload, and `10,817 MiB` available for a new lease; power status `ok` (`139–145 W` enforced cap vs `80 W` default).
  - Authorized `2 GiB` (`2,048 MiB`) VRAMorama backfill leases were obtained without displacing the active workload or violating the deferred reservation (`15,915 - 512 - 2,048 = 13,355 MiB >= 12,800 MiB`):
    - **Run 1 (lease `8e45f62e`, admitted after `16 s` settle)**: executed the full ordered sequence `micro` -> `single` -> `mixed` in fresh processes until `mixed` hit `RLIMIT_CPU` (`exit 152`). Because Run 1 placed raw receipts in `/tmp` and WSL2 `systemd` cleared `/tmp` when the distro idled after `wsl.exe` exited, Run 1's verified gate stdout and SHA-256 digests were preserved in the harness log while raw JSON payloads were lost.
    - **Run 2 (lease `6cb2a88a`, admitted after `16 s` settle)**: persistent archival capture of the two passing stages (`micro` and `single`) only, saved to persistent ext4 private storage outside Git under identical registered limits (`mixed` remained strictly un-retried). All per-cell tables, timings, allocator peaks, and GPU samples below come from Run 2's verified receipts; deterministic ledgers and submitted byte counts are identical across Run 1 and Run 2.
  - **Shared-card timing caveat**: because an active host GPU job (~`4.58 GiB` VRAM, `11–19%` GPU utilization) remained concurrently active per operator preservation instructions, host-observed timings reflect shared-card WSL2/WDDM execution rather than an exclusive idle GPU.

## Separate CUDA context overhead and GPU memory accounting

Measured in a separate fresh Python process inside the authorized `2 GiB` VRAMorama window prior to Stage 1:

| Measurement point | `nvidia-smi` card used (MiB) | Delta vs baseline (MiB) | `nvidia-smi` card free (MiB) | PyTorch allocated (B) | PyTorch reserved (B) | `torch.cuda.mem_get_info` free (B) |
|---|---:|---:|---:|---:|---:|---:|
| Pre-process baseline (active host job only) | 4,582 | 0 | 11,334 | — | — | — |
| Python started, before CUDA context init | 4,582 | 0 | 11,334 | 0 | 0 | — |
| After `torch.cuda.mem_get_info(0)` (context initialized) | 4,773 | **+191** | 11,143 | 0 | 0 | 15,685,648,384 |
| After `1 B` `uint8` CUDA tensor allocation | 4,775 | **+193** | 11,141 | 512 | 2,097,152 | 15,683,551,232 |
| Post-process exit | 4,582 | 0 | 11,334 | — | — | — |

- **CUDA context / driver overhead**: **`~191 MiB`** outside the `128 MiB` PyTorch caching-allocator cap (`0 B` allocated/reserved in PyTorch).
- **Stage peak memory reconciliation** (`250 ms` external `nvidia-smi` polling during Run 2):
  - `micro` (`n=20` samples): PyTorch allocator peak `16,777,216 B` (`16.00 MiB`) allocated / `23,068,672 B` (`22.00 MiB`) reserved (`<= 128 MiB` cap); card `nvidia-smi` used `4,582–4,795 MiB` (`+213 MiB` peak delta = `~191 MiB` context + `22 MiB` allocator reserved); host process max RSS `785,092 KiB`.
  - `single` (`n=277` samples): PyTorch allocator peak `182,784 B` (`178.5 KiB`) allocated / `2,097,152 B` (`2.00 MiB`) reserved (`<= 128 MiB` cap); card `nvidia-smi` used `4,582–4,775 MiB` (`+193 MiB` peak delta = `~191 MiB` context + `2 MiB` allocator reserved); host process max RSS `801,652 KiB`.
- **Sampling limitations**: under WSL2/WDDM, `nvidia-smi` reports whole-card aggregate memory (including concurrent Windows processes) rather than per-WSL-process VRAM, and `250 ms` polling can miss sub-interval transients. Neither sampled `nvidia-smi` peaks nor PyTorch allocator peaks are a hard physical VRAM ceiling.

## Registered stages and gate summary

All stages ran with `--device cuda:0 --allow-cuda --cuda-allocator-mib 128`, verified immediately after completion with `verify_cuda_receipt.py --device cuda:0 --allocator-mib 128 --gpu-name "RTX 5080"`.

| Stage | Registered caps (Alloc / I/O / CPU / Wall / Outer) | Frozen submitted bytes | Actual submitted bytes | Run 1 outcome (lease `8e45f62e`) | Run 2 archival capture (lease `6cb2a88a`) | Gate verdict |
|---|---|---:|---:|---|---|---|
| `micro` | `128 MiB` / `256 MiB` / `60 s` / `120 s` / `125 s` | 114,081,792 | 114,081,792 | exit `0`, `3.411 s` wall | exit `0`, `7.330 s` wall (`4.36 s` user + `2.22 s` sys = `6.58 s` CPU, `90%`) | `MICRO_GATE_PASS` |
| `single` | `128 MiB` / `512 MiB` / `120 s` / `180 s` / `185 s` | 458,791,364 | 458,791,364 | exit `0`, `87.256 s` wall | exit `0`, `89.565 s` wall (`86.97 s` user + `4.24 s` sys = `91.21 s` CPU, `101%`) | `CPU_LEDGER_PARITY_PASS` |
| `mixed` | `128 MiB` / `1536 MiB` / `180 s` / `300 s` / `305 s` | 1,360,716,400 | *(unwritten)* | **exit `152` (`SIGXCPU`), `183.278 s` wall** | *(not retried per protocol)* | **`STOPPED_RLIMIT_CPU`** |

## Stage 1: Microbenchmark (`cuda:0`)

One warmup and five measured repetitions per payload size; fixed device bypass scratch and pinned host readback scratch equal to payload size; `loads` verification mode; internal payload equality verified on every repeat. Submitted logical bytes: `114,081,792`. Allocator peaks: `16,777,216 B` allocated, `23,068,672 B` reserved.

Host-observed median timings (microseconds; synchronous non-blocking `copy_` submission plus device-wide `torch.cuda.synchronize()` fence — not CUDA event timing or physical PCIe bandwidth):

| Payload | Repeats | Allocate (µs) | Demand copy (µs) | Demand fence (µs) | Readback copy (µs) | Readback fence (µs) | Equality verify (µs) | Execute (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 5 | 1.854 | 24.456 | 53.221 | 15.589 | 43.303 | 8.466 | 395.631 |
| 64 KiB | 5 | 1.814 | 15.910 | 40.777 | 13.075 | 43.383 | 29.656 | 372.977 |
| 1 MiB | 5 | 3.566 | 30.918 | 171.596 | 31.109 | 124.496 | 432.270 | 1,074.859 |
| 8 MiB | 5 | 53.772 | 137.742 | 687.354 | 96.483 | 672.085 | 4,698.984 | 7,259.804 |

## Stage 2: Single-bank workload (`cuda:0`)

6 cells (`seeds 20001, 20002` × `budgets 64, 128, 256 KiB`, `4,096 B` device scratch, `4,096 B` pinned host readback buffer), 3 rotated/reversed timed repetitions per arm plus independent bytearray-oracle audit. Deterministic CPU ledger digest independently recomputed by `verify_cuda_receipt.py`: `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` (exact match). Total submitted logical bytes across audit + timed runs: `458,791,364`. Allocator peaks: `182,784 B` allocated, `2,097,152 B` reserved. Max resident weight payload: `129,666 B`. Zero boundary, capacity, completion-ledger, or payload violations (`attempted == completed == bytes` and `submissions == fences` on every arm and cell).

### Aggregate completed transfers and fences (6 single-bank cells, per repetition)

Full verification (`all`) reads back and verifies every requested weight including resident hits; loads-only verification (`loads`) verifies loads and bypasses while trusting immutable resident device storage on hits.

| Verification mode | Arm | Demand bytes | Readback bytes | Combined copied bytes | Demand submissions (= fences) | Readback submissions (= fences) | Resident allocations |
|---|---|---:|---:|---:|---:|---:|---:|
| Full (`all`) | `lru_all` | 14,418,172 | 29,026,308 | 43,444,480 | 14,734 | 28,890 | 14,488 |
| Full (`all`) | `zero_debt_all` | 8,239,918 | 29,026,308 | 37,266,226 | 7,146 | 28,890 | 761 |
| Loads-only (`loads`) | `lru_loads` | 14,418,172 | 14,418,172 | 28,836,344 | 14,734 | 14,734 | 14,488 |
| Loads-only (`loads`) | `zero_debt_loads` | 8,239,918 | 8,239,918 | 16,479,836 | 7,146 | 7,146 | 761 |

- **Demand byte saving (both modes identical)**: `33.7593%` mean per-cell, `42.8505%` aggregate (`4 wins / 2 ties / 0 losses`).
- **Combined copied byte saving**:
  - **Full verification (`all`)**: `13.0140%` mean per-cell, `14.2210%` aggregate (readback bytes are fixed at `29,026,308 B` for both arms).
  - **Loads-only verification (`loads`)**: `33.7593%` mean per-cell, `42.8505%` aggregate (readback bytes equal demand bytes).

### Per-cell transfers, fences, and matched `zero_debt / LRU` elapsed ratios

#### Full verification (`all`)

| Seed | Budget (KiB) | Steps | LRU demand (B) | Zero-debt demand (B) | Demand saving | Readback (B, each arm) | Demand sub/fence (LRU / ZD) | Readback sub/fence (each) | LRU wall (ms) | ZD wall (ms) | ZD/LRU wall ratio | ZD/LRU exec ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20001 | 64 | 16 | 5,149,152 | 4,122,262 | 19.94% | 5,344,992 | 5,340 / 3,560 | 5,400 | 2,610.134 | 1,787.237 | 0.684730 | 0.677729 |
| 20001 | 128 | 16 | 2,087,712 | 786,052 | 62.35% | 5,344,992 | 2,100 / 704 | 5,400 | 1,445.134 | 1,001.816 | 0.693234 | 0.685473 |
| 20001 | 256 | 16 | 129,666 | 129,666 | 0.00% | 5,344,992 | 131 / 131 | 5,400 | 877.680 | 901.873 | **1.027565** | **1.022592** |
| 20002 | 64 | 22 | 4,056,268 | 2,682,298 | 33.87% | 4,330,444 | 4,146 / 2,292 | 4,230 | 1,746.461 | 1,111.190 | 0.636252 | 0.629935 |
| 20002 | 128 | 22 | 2,865,708 | 389,974 | 86.39% | 4,330,444 | 2,886 / 328 | 4,230 | 1,423.144 | 724.467 | 0.509061 | 0.497851 |
| 20002 | 256 | 22 | 129,666 | 129,666 | 0.00% | 4,330,444 | 131 / 131 | 4,230 | 661.829 | 677.442 | **1.023592** | **1.012776** |

#### Loads-only verification (`loads`)

| Seed | Budget (KiB) | Steps | LRU demand = readback (B) | ZD demand = readback (B) | Demand & combined saving | Demand = readback sub/fence (LRU / ZD) | LRU wall (ms) | ZD wall (ms) | ZD/LRU wall ratio | ZD/LRU exec ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20001 | 64 | 16 | 5,149,152 | 4,122,262 | 19.94% | 5,340 / 3,560 | 2,115.331 | 1,316.086 | 0.622165 | 0.611867 |
| 20001 | 128 | 16 | 2,087,712 | 786,052 | 62.35% | 2,100 / 704 | 970.977 | 263.081 | 0.270945 | 0.253871 |
| 20001 | 256 | 16 | 129,666 | 129,666 | 0.00% | 131 / 131 | 68.146 | 72.339 | **1.061540** | **1.006408** |
| 20002 | 64 | 22 | 4,056,268 | 2,682,298 | 33.87% | 4,146 / 2,292 | 1,694.549 | 711.416 | 0.419826 | 0.411551 |
| 20002 | 128 | 22 | 2,865,708 | 389,974 | 86.39% | 2,886 / 328 | 1,120.553 | 147.927 | 0.132012 | 0.110055 |
| 20002 | 256 | 22 | 129,666 | 129,666 | 0.00% | 131 / 131 | 60.852 | 63.534 | **1.044088** | 0.988677 |

### Per-budget summary (2 seeds combined) and matched ratio distributions

| Budget (KiB) | Mean demand saving | LRU demand (B) | Zero-debt demand (B) | Full readback (B, each arm) | Mean paired ZD/LRU wall (`all` / `loads`) | Ratio-of-sums ZD/LRU wall (`all` / `loads`) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 26.9078% | 9,205,420 | 6,804,560 | 9,675,436 | `0.660491` / `0.520996` | `0.665296` / `0.532169` |
| 128 | 74.3702% | 4,953,420 | 1,176,026 | 9,675,436 | `0.601147` / `0.201479` | `0.601853` / `0.196511` |
| 256 | 0.0000% | 259,332 | 259,332 | 9,675,436 | `1.025578` / `1.052814` | `1.025857` / `1.053307` |

Matched CUDA arm paired ratio summary across the 6 single-bank cells:

| Comparison | Median ratio | Range (min–max) | Faster / Slower cells |
|---|---:|---:|---:|
| `zero_debt / lru` wall (`all`) | **0.688982** | 0.509061–1.027565 | 4/6 faster, 2/6 slower |
| `zero_debt / lru` wall (`loads`) | **0.520996** | 0.132012–1.061540 | 4/6 faster, 2/6 slower |
| `zero_debt / lru` execute (`all`) | **0.681601** | 0.497851–1.022592 | 4/6 faster, 2/6 slower |
| `zero_debt / lru` execute (`loads`) | **0.511709** | 0.110055–1.006408 | 5/6 faster, 1/6 slower |
| `loads / all` wall (`lru`) | **0.729637** | 0.077643–0.970276 | 6/6 faster, 0/6 slower |
| `loads / all` wall (`zero_debt`) | **0.233396** | 0.080210–0.736380 | 6/6 faster, 0/6 slower |

### Host-observed timing breakdown (sums of 6 per-cell medians, ms)

Nested and independently medianed fields do not sum identically to `execute` or `wall`.

| Arm | Setup | Plan | Preflight | Allocate | Demand copy | Demand fence | Readback copy | Readback fence | Verify | Execute | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lru_all` | 8.809 | 77.243 | 10.353 | 111.417 | 326.185 | 937.866 | 475.110 | 1,724.810 | 118.014 | 8,674.068 | 8,764.382 |
| `zero_debt_all` | 9.046 | 116.394 | 9.322 | 6.934 | 147.130 | 437.336 | 464.198 | 1,726.581 | 103.641 | 6,076.674 | 6,204.025 |
| `lru_loads` | 8.866 | 75.721 | 9.438 | 93.039 | 288.071 | 930.431 | 240.213 | 881.424 | 62.705 | 5,945.428 | 6,030.408 |
| `zero_debt_loads` | 8.186 | 109.018 | 7.248 | 6.857 | 126.323 | 430.580 | 117.455 | 436.782 | 30.343 | 2,456.784 | 2,574.384 |

Note on `execute` vs sub-timers: across `lru_all` (`14,734 + 28,890 = 43,624` 4 KiB chunk transfers + `14,488` allocations), the explicit copy/fence/verify/allocate timers sum to `3,693.4 ms`, while `execute` totals `8,674.1 ms`. The remaining `~4.98 s` inside `execute` comes from un-timed per-chunk overhead in `TensorBackend._copy_fenced` / `_demand` — notably calling `self.target.check_allocator()` (`torch.cuda.memory_reserved`) after every 4 KiB chunk transfer and every allocation, plus Python slicing and bookkeeping.

## Stage 3: Mixed-bank workload — exact blocker

- **Observed failure (Run 1, lease `8e45f62e`)**: `device_transfer.py --regime mixed` exited with status **`152`** (`128 + 24 = SIGXCPU`, stderr: `timeout: the monitored command dumped core`) after **`183.278 s`** wall time under the registered `--cpu-seconds 180` (`RLIMIT_CPU = (180, 181)`), `--wall-seconds 300`, `--max-io-mib 1536`, `--cuda-allocator-mib 128` limits. No valid receipt was written (`verify_cuda_receipt.py` was not reached; execution stopped immediately).
- **Root cause**: in `single`, `458,791,364` submitted logical bytes consumed **`91.21 CPU s`** (`86.97 s` user + `4.24 s` sys, **`101%` CPU**) over `89.56 s` wall — ~`11.3x` the CPU time of CIM-20's CPU-only `single` run (`8.07 s`) — because each 4 KiB chunk executes a synchronous `torch.cuda.synchronize()` (default spin-wait polling on CPU across WSL2/WDDM) plus `torch.cuda.memory_reserved()` in `check_allocator()`. Because `mixed` submits **`1,360,716,400` bytes** (`2.966x` `single`), synchronous execution projects to **`~265–275 CPU s`**, exceeding the registered `180 s` `RLIMIT_CPU` cap even before reaching the `300 s` wall limit.
- **No CUDA error, allocator overflow, or I/O violation was observed.** The gate functioned as designed. Per protocol, `mixed` was not retried and caps were not increased.

## Regressions

1. **Single-bank 256 KiB full-residency wall-time regressions (2/6 cells in both verification modes)**:
   - `seed 20001, 256 KiB`: demand tied (`129,666 B`, `0%` saving); `zero_debt/LRU` wall ratio **`1.027565`** (`+2.76%`, `877.680 -> 901.873 ms`) in `all` mode (`execute` ratio `1.022592`) and **`1.061540`** (`+6.15%`, `68.146 -> 72.339 ms`) in `loads` mode (`execute` ratio `1.006408`).
   - `seed 20002, 256 KiB`: demand tied (`129,666 B`, `0%` saving); `zero_debt/LRU` wall ratio **`1.023592`** (`+2.36%`, `661.829 -> 677.442 ms`) in `all` mode (`execute` ratio `1.012776`) and **`1.044088`** (`+4.41%`, `60.852 -> 63.534 ms`) in `loads` mode (`execute` ratio `0.988677`, wall slower due to planning).
   - Cause: unchanged Python CIM-14 `choose_plan` overhead (`2.4x–3.7x` higher `plan_ns` on 256 KiB cells: `3.194 -> 7.739 ms` / `2.445 -> 9.006 ms` in `all`; `2.406 -> 5.840 ms` / `1.830 -> 5.569 ms` in `loads`), plus minor `all`-mode hit-readback timing variance when demand transfers are identical.
2. **Operational CPU-time regression on CUDA (`mixed` stage `RLIMIT_CPU` stop)**:
   - Synchronous per-4 KiB-chunk `torch.cuda.synchronize()` spin-wait + per-chunk `check_allocator()` overhead on WSL2/WDDM increases process CPU time by ~`11.3x` vs the CIM-20 CPU control on `single` (`91.21 s` vs `8.07 s`), causing `mixed` (`2.966x` volume) to exceed `--cpu-seconds 180` (`SIGXCPU`, exit `152`).
3. **Environment-specific PyTorch WSL2 test observation**:
   - Under WSL2 `torch 2.13.0+cu129`, calling `torch.cuda.is_available()` with `CUDA_VISIBLE_DEVICES=""` aborts the interpreter (`SIGABRT`). This occurred only when mixing the CUDA PyTorch virtualenv with full-suite tests that toggle `CUDA_VISIBLE_DEVICES=""`; standalone targeted tests and clean CPU full-suite runs pass cleanly.

## Receipt hashes and custody

Raw receipts, gate JSON outputs, timing logs, and `nvidia-smi` sample CSVs are kept outside Git.

| Run / Lease | Stage | Deterministic ledger SHA-256 | Raw receipt SHA-256 | Gate output SHA-256 | Verdict |
|---|---|---|---|---|---|
| Run 1 (`8e45f62e`, `/tmp`, cleared on WSL idle) | `micro` | *(timing / payload checks)* | `34dfd16f5af9c5017d3411a2580911702a3d38b59e8c800c6f77be1d08b668ff` | *(verified stdout)* | `MICRO_GATE_PASS` |
| Run 1 (`8e45f62e`, `/tmp`, cleared on WSL idle) | `single` | `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` | `b4f65fb8c1f94bb07d1f3cd55d46d1edf0e335c2719c1ae7b70ddcc0f5962dc5` | *(verified stdout)* | `CPU_LEDGER_PARITY_PASS` |
| Run 1 (`8e45f62e`, `/tmp`, cleared on WSL idle) | `mixed` | *(unwritten — exit 152)* | *(none)* | *(none)* | `STOPPED_RLIMIT_CPU` |
| Run 2 (`6cb2a88a`, persistent private storage) | `micro` | *(timing / payload checks)* | `853518d53a39377aee038817d9b2f8cc7504fa4baa4052711ceba4d23409d6f3` | `31765796c29067625702e52c79800cc9abcd66e6852bcc38d13fa6b6697a43a5` | `MICRO_GATE_PASS` |
| Run 2 (`6cb2a88a`, persistent private storage) | `single` | `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` | `c05388209674eedee3fde59723fda62bf2516e5d661ccdccc0d85939bfb4e9c6` | `7c46c13200ccae1c77b9ca458b86a7b1136d450e22557e7476ad0f929729cf47` | `CPU_LEDGER_PARITY_PASS` |

## Verification, test status, and reproduction

- **Manifest integrity**: `sha256sum -c training/aleph_next/cim_06_trace/CIM21_SHA256SUMS` — `4/4 OK` (no source files or prior manifests modified).
- **Targeted tests (`tests/test_cim20_device_transfer.py`)**:
  - WSL2 (`Python 3.12.3`, `torch 2.13.0+cu129`, `pytest 9.2.0`): **`6 passed`** (`4.25 s`).
  - Windows (`Python 3.12.10`, `torch 2.11.0+cu128`, `pytest 9.1.1`): **`6 passed`**.
- **Prior CIM tests (`tests/test_cim08..19_*.py`)**: **`39 passed`** in WSL2 (`pytest 9.2.0`).
- **Full test suite (`python -m pytest`)**:
  - WSL2 native ext4 checkout (`Python 3.12.3`, `pytest 9.2.0`, CPU DataGoblin environment without optional `torch`/`autograd`/`hyperon`/`vramorama`): **`826 passed, 36 skipped, 0 failed`** (`91.99 s`).
- **Lint (`ruff check .`, `ruff 0.17.6`)**: **`All checks passed!`**.
- **Reproducibility** (from a clean WSL2 checkout at `2a66b266c5e60589b5e3b738c4ee85ba8cdb0f4d`, inside an authorized `2 GiB` VRAMorama window, using persistent private storage outside `/tmp` and outside Git):

```bash
set -euo pipefail
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM21_SHA256SUMS"
OUT=$(mktemp -d "${HOME}/cim21_private_receipts/run-XXXXXX")
DEVICE=cuda:0
run_stage() {
  local regime=$1 io=$2 cpu=$3 wall=$4
  timeout --kill-after=5s "$((wall+5))s" python "$D/device_transfer.py" \
    --device "$DEVICE" --allow-cuda --cuda-allocator-mib 128 \
    --max-io-mib "$io" --cpu-seconds "$cpu" --wall-seconds "$wall" \
    --regime "$regime" --out "$OUT/$regime.json"
  python "$D/verify_cuda_receipt.py" "$OUT/$regime.json" --regime "$regime" \
    --device "$DEVICE" --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080" \
    | tee "$OUT/$regime.gate.json"
}
run_stage micro 256 60 120
run_stage single 512 120 180
run_stage mixed 1536 180 300
sha256sum "$OUT/"*.json
```

## Review gate before next step

Do not integrate the persistent planner, optimize asynchronous transfers, or raise `--cpu-seconds` without operator approval. Recommended review decision for completing `mixed`: either authorize a revised synchronous WSL2 CPU-time limit (e.g., `--cpu-seconds 360` with matching `--wall-seconds 420` for `mixed` only) or first address per-chunk synchronization / `check_allocator()` overhead in a separate reviewed change.
