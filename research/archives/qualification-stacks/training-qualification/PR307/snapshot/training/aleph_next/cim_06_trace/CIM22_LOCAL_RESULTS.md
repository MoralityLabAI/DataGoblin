# CIM-22: Bounded CUDA Synchronization & Full RTX 5080 Qualification Results

2026-12-08. Executed from registered protocol [CIM22_REGISTRATION.md](CIM22_REGISTRATION.md) at commit `b1606b60a42c9cc59386ce7ecb8115d845fb8d7c` (parent CIM-21 report `e4db4dc2eaec11ee59688fdca01b4cf4cab20206`; parent hosted CI `47968894905` passed), branch `research/cim-06-native-trace-20261207`, draft PR `#307`.

## Decision and verdict

**Verdict: `CUDA_SYNTHETIC_TRANSFER_PARITY_PASS` (Selected arm: `B` — blocking event + reduced allocator checks)**

- **Primary gate (`mixed`, arm `B`, run once under unchanged `180 CPU s` ceiling)**: **`PASS`** — completed in **`145.32 CPU s`** (`80.49 s` user + `64.83 s` sys, `rusage 144.91 s`; `34.68 s` below `RLIMIT_CPU`) and **`143.73 s` wall** (`<= 300 s`), submitting exactly `1,360,716,400 B` with frozen deterministic CPU ledger `c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6` verified by **both** `verify_cim22_receipt.py` (`CIM22_SEMANTIC_PARITY_PASS`) and unchanged `verify_cuda_receipt.py` (`CPU_LEDGER_PARITY_PASS`).
- **Single-bank screening (`A -> B -> C`, target `<= 50 CPU s`, unchanged `120 CPU s` ceiling)**:
  - **Arm `A`** (`blocking=True` event, original per-copy allocator checks): parity `PASS`, **`96.92 CPU s`** (`97.56 s` wall) -> **missed `<= 50 s` screen**.
  - **Arm `B`** (`blocking=True` event, per-allocation + plan-boundary allocator checks): parity `PASS`, **`48.37 CPU s`** (`rusage 48.00 s`, `46.65 s` wall) -> **cleared `<= 50 s` screen; selected as first qualifying arm**.
  - **Arm `C`** (paired H2D+D2H single-stream fence): passed all CPU unit/fault/729-trace/full-replay gates and CUDA `micro` + `diagnostic` gates (`11.47 CPU s`, `-39.8%` vs `sync`, `-47.5%` physical waits); not run on `single`/`mixed` per registered first-qualifying-arm selection order.
- **Microbenchmark (`sync`, `A`, `B`, `C`)**: all four arms `CIM22_MICRO_GATE_PASS` (`114,081,792 B`, `<= 128 MiB` allocator cap).
- **Historical immutability**: `CIM21_SHA256SUMS` (`device_transfer.py`, `verify_cuda_receipt.py`, `tests/test_cim20_device_transfer.py`, `native_transfer.py`) remains `4/4 OK`; no prior manifests or historical sources modified.

Scope is synthetic `uint8` CUDA transfer qualification only. No checkpoint downloads, model weights, training, real KV allocations, physical bandwidth/energy claims, or persistent-planner integration occurred. Stopped for operator review.

## Implementation summary

- `training/aleph_next/cim_06_trace/cim22_transfer.py`: explicit CIM-22 executor and CLI implementing arms `sync` (original synchronous control), `A` (single explicit CUDA stream + `torch.cuda.Event(enable_timing=False, blocking=True)` per copy), `B` (`A` + removing redundant per-copy `torch.cuda.memory_reserved()` queries on allocation-free contiguous `uint8` copies while retaining per-allocation and successful-plan-boundary cap checks plus load-free hidden-allocation detection), and `C` (`B` + paired H2D/D2H single-stream chunk fence with one physical wait per load/bypass chunk and conservative group-level failure quarantine). Preserves unchanged CIM-14 `CPUBackend` preflight, planner, `4 KiB` scratch, seeds, arm rotation/reversal, 3 repeats, and bytearray-oracle audit.
- `training/aleph_next/cim_06_trace/verify_cim22_receipt.py`: fail-closed verifier that first validates an original CIM-20 CPU reference receipt using unchanged `verify_cuda_receipt.py`, verifies exact semantic projection equality (`regime/seed/budget/steps`, 4 arm names, ordered `boundaries`, `demand/reference/readback` bytes, `decisions`, `peak_weight`, `attempted/completed/submissions`, `copy_chunks`, `allocation_count`) and `submitted_total`, enforces zero unconfirmed bytes, `hidden_allocation_detected == False`, group-membership/physical-wait invariants, and rejects disguising paired physical waits as old fence fields. For `sync`/`A`/`B`, also invokes unchanged `verify_cuda_receipt.py`.
- `tests/test_cim22_transfer.py`: 22 new CPU tests covering wait/allocator-check accounting across all four arms, preflight rejections, arm `C` failure-quarantine seams (failure before demand submission, failure between paired H2D/D2H submissions, failed wait leaving the entire group unconfirmed, hit readback failure, and payload corruption), exhaustive `729`-trace parity across both verification modes and all four arms against unchanged `device_transfer.replay`, explicit CUDA authorization checks, and positive/negative `verify_cim22_receipt.py` gates.

## Environment, GPU identity, admission, and context overhead

- **Runtime**: WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`, Ubuntu `24.04.5 LTS`), Python `3.12.3`, PyTorch `2.13.0+cu129` (CUDA `12.9`), NVIDIA driver `577.05`, `pytest 9.2.0`, `ruff 0.17.6`.
- **Physical GPU (`cuda:0`)**: `NVIDIA GeForce RTX 5080 Laptop GPU`, compute capability `(12, 0)` (`sm_120`), `16,303 MiB` (`17,094,475,776 B`) total memory, `15,915 MiB` VRAMorama pool (`512 MiB` headroom).
- **VRAMorama admission and active job preservation**:
  - Pre-run queue state: one active host GPU workload holding `4,743 MiB` (`4,748 MiB` card total, `18–22%` GPU util; preserved untouched), one deferred `12,800 MiB` queue reservation waiting behind it, `10,655 MiB` available for a new lease; power status `ok` (`150 W` enforced vs `80 W` default, `clock events: none`).
  - Two authorized `2 GiB` (`2,048 MiB`) backfill leases were used (`15,915 - 512 - 2,048 = 13,355 >= 12,800 MiB`), storing all raw artifacts on persistent private ext4 storage outside Git:
    - **Lease `6ca7b39c`** (`15 s` settle): CUDA context/blocking-event probe, `micro` (`sync`, `A`, `B`, `C`), and matched `diagnostic` (`sync`, `A`, `B`, `C`). All runs shared the card with the active `~4.74 GiB` host job (`10–29%` util).
    - **Lease `e0d0d15f`** (`15 s` settle): sequential `single` screening (`A`, then `B`) followed by one `mixed` run with selected arm `B`.
  - **Shared-card host state timeline (`250 ms` `nvidia-smi` telemetry)**:
    - `single_A` (`308` samples): active `~4.74 GiB` host job ran for the first `250` samples (`~81%`) and exited cleanly on its own during the final `58` samples (`max_quiet = 268 MiB`).
    - `single_B` (`153` samples): card was quiet throughout (`0–268 MiB` used, `0–13%` GPU util).
    - `mixed_B` (`470` samples): card was quiet for the first `423` samples (`~90%`, median `268 MiB`), then shared the card for the final `47` samples (`~10%`) when VRAMorama cleanly admitted the previously deferred `12,800 MiB` job (`max = 9,467 MiB`, `98%` GPU util). Both jobs completed/continued with zero errors.
- **Separate CUDA context overhead and blocking-event probe (fresh process)**:
  - Pre-init `nvidia-smi`: `4,744 MiB` used / `11,172 MiB` free (`allocated = 0 B`, `reserved = 0 B`).
  - Post-`torch.cuda.mem_get_info(0)`: `4,935 MiB` used / `10,981 MiB` free -> **`+191 MiB` CUDA context/driver overhead** outside PyTorch's caching allocator (`allocated = 0 B`, `reserved = 0 B`).
  - Post paired `4 KiB` H2D+D2H `Stream` + `Event(enable_timing=False, blocking=True)` roundtrip: `4,949 MiB` used (`+205 MiB` vs baseline; `allocated = 4,096 B`, `reserved = 2,097,152 B`), payload equality `True`.
  - Post-exit `nvidia-smi`: returned to `4,744 MiB` used.
- **Sampling limitations**: WSL2/WDDM `nvidia-smi` reports whole-card aggregate memory at `250 ms` intervals, not per-WSL-process physical VRAM; neither `nvidia-smi` samples nor PyTorch allocator peaks represent a hard physical memory ceiling.

## Matched CUDA microbenchmark (`sync`, `A`, `B`, `C`)

All four arms ran in fresh processes under `--cuda-allocator-mib 128 --max-io-mib 256 --cpu-seconds 60 --wall-seconds 120`, submitting exactly `114,081,792 B` (`5` measured repeats + `1` warmup per size), `hidden_allocation_detected = False`, `CIM22_MICRO_GATE_PASS`.

| Arm | Process CPU (u+s, s) | Wall (s) | Max RSS (KiB) | Alloc peak (B) | Reserved peak (B) | Waits / repeat | Copies / repeat | Alloc checks / repeat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sync` | 4.41 (3.84+0.57) | 2.617 | 825,148 | 16,777,216 | 23,068,672 | 2 | 2 | 3 |
| `A` | 4.59 (3.98+0.61) | 2.866 | 827,176 | 16,777,216 | 121,634,816 | 2 | 2 | 3 |
| `B` | 4.81 (4.16+0.65) | 2.991 | 826,740 | 16,777,216 | 121,634,816 | 2 | 2 | 2 |
| `C` | 4.57 (3.96+0.61) | 2.745 | 826,944 | 16,777,216 | 121,634,816 | **1** | 2 | 2 |

Host-observed median timings across payload sizes (µs; synchronous submission + wait, not CUDA event duration or physical PCIe bandwidth):

| Arm | Payload | Allocate (µs) | Demand copy (µs) | Readback copy (µs) | Wait (µs) | Verify (µs) | Execute (µs) |
|---|---|---:|---:|---:|---:|---:|---:|
| `sync` | 4 KiB / 64 KiB / 1 MiB / 8 MiB | 3.0 / 3.1 / 2.9 / 11.2 | 27.9 / 29.5 / 28.9 / 132.7 | 13.4 / 13.1 / 16.8 / 101.9 | 102.2 / 124.3 / 273.9 / 1,392.4 | 6.8 / 29.5 / 378.8 / 3,101.0 | 394.5 / 384.9 / 924.5 / 5,367.6 |
| `A` | 4 KiB / 64 KiB / 1 MiB / 8 MiB | 26.5 / 25.2 / 27.2 / 58.4 | 39.3 / 40.2 / 41.5 / 93.4 | 24.9 / 19.5 / 19.7 / 67.8 | 113.7 / 119.5 / 307.4 / 1,313.7 | 6.4 / 26.3 / 349.6 / 2,793.2 | 524.9 / 449.1 / 960.4 / 4,722.9 |
| `B` | 4 KiB / 64 KiB / 1 MiB / 8 MiB | 42.8 / 37.5 / 36.9 / 87.5 | 56.8 / 49.5 / 67.6 / 118.0 | 37.1 / 22.5 / 60.4 / 82.4 | 126.9 / 145.8 / 321.7 / 1,345.9 | 9.7 / 27.3 / 424.4 / 2,994.7 | 580.2 / 413.6 / 1,280.0 / 5,070.0 |
| `C` | 4 KiB / 64 KiB / 1 MiB / 8 MiB | 36.0 / 26.5 / 33.5 / 67.3 | 44.6 / 39.5 / 66.6 / 101.2 | 18.2 / 17.2 / 25.2 / 25.9 | **58.7 / 53.3 / 213.8 / 1,231.9** | 5.4 / 27.9 / 362.4 / 2,987.2 | 355.6 / 308.6 / 1,056.4 / 4,869.8 |

## Matched CUDA diagnostic causal breakdown (`sync`, `A`, `B`, `C`)

Predeclared single-cell control: `single` regime, `seed 20001`, `budget 64 KiB`, `2` balanced repeats + audit (`96,969,850 B` submitted, `37,500` completed copy submissions across the 4 arms per repeat; semantic projection `77e72f11387dcccfc0f9447e2fada3f45a511aabd2da9a65b7ab09a2d6dc9d0d` matched the verified CIM-20 CPU `single` receipt across all four arms). All four ran sequentially under identical shared-card conditions (`~4,744 MiB` host job).

| Arm | User CPU (s) | Sys CPU (s) | Total CPU (s) | Delta CPU vs `sync` | Wall (s) | Summed arm wait (ms) | Completed copies | Physical waits | Allocator checks | Alloc / Res peak (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sync` | 17.98 | 1.06 | **19.04** | — | 17.206 | 2,299.8 | 37,500 | 37,500 | 48,338 | 89,600 / 2,097,152 |
| `A` | 15.46 | 5.94 | **21.40** | **+12.4%** | 19.580 | 2,523.2 | 37,500 | 37,500 | 48,338 | 89,600 / 20,971,520 |
| `B` | 8.73 | 5.42 | **14.15** | **-25.7%** (`-33.9%` vs `A`) | 12.337 | 2,186.0 | 37,500 | 37,500 | **10,902** (`-77.4%`) | 89,600 / 20,971,520 |
| `C` | 8.26 | 3.21 | **11.47** | **-39.8%** (`-18.9%` vs `B`) | **9.741** | **1,164.5** | 37,500 | **19,700** (`-47.5%`) | **10,902** (`-77.4%`) | 89,600 / 20,971,520 |

**Causal finding:**
1. **`A` (`blocking=True` event alone) did not reduce CPU time on WSL2 `/dev/dxg`** (`19.04 s -> 21.40 s`, `+12.4%`): kernel wait transitions raised `sys` time from `1.06 s` to `5.94 s` (`+4.88 s`) while cutting `user` time by only `2.52 s`.
2. **Removing redundant per-copy `memory_reserved()` queries (`A -> B`) was the single largest CPU reduction** (`-7.25 s` CPU, `-33.9%` vs `A`; allocator checks `48,338 -> 10,902`), with zero hidden allocations (`hidden_allocation_detected = False`).
3. **Pairing H2D+D2H per chunk (`B -> C`) cut physical waits by `47.5%`** (`37,500 -> 19,700`), reducing `wait_ns` by `46.7%` (`2,186 -> 1,165 ms`), `sys` time by `40.8%` (`5.42 -> 3.21 s`), and total CPU to `11.47 s` (`-39.8%` vs `sync`).

## Single-bank screening (`A -> B -> C`) and primary mixed-bank gate (`B`)

All stages used unchanged registered caps (`128 MiB` allocator; `single` `512 MiB / 120 CPU s / 180 wall s`; `mixed` `1536 MiB / 180 CPU s / 300 wall s`; outer timeout `wall+5 s`).

| Stage & Arm | User / Sys / Total CPU (s) | `rusage` CPU (s) | Wall (s) | Max RSS (KiB) | Submitted bytes | Alloc / Res peak (B) | Completed copies (4-arm sum) | Physical waits (4-arm sum) | Allocator checks | Gate & screen |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `single_A` | 65.90 / 31.02 / **96.92** | 96.23 | 97.556 | 765,468 | 458,791,364 | 182,784 / 67,108,864 | 123,420 | 123,420 | 153,918 | Parity `PASS`; **screen MISS (`> 50 s`)** |
| `single_B` | 25.58 / 22.79 / **48.37** | 48.00 | 46.645 | 804,392 | 458,791,364 | 182,784 / 67,108,864 | 123,420 | 123,420 | 30,954 | Parity `PASS`; **screen PASS (`<= 50 s`, SELECTED)** |
| `mixed_B` | 80.49 / 64.83 / **145.32** | 144.91 | 143.732 | 806,916 | 1,360,716,400 | 366,080 / 67,108,864 | 370,614 | 370,614 | 123,166 | **PRIMARY GATE PASS (`<= 180 CPU s`)** |

Note: both `single_B` and `mixed_B` passed **both** `verify_cim22_receipt.py` (`CIM22_SEMANTIC_PARITY_PASS`) and unchanged `verify_cuda_receipt.py` (`CPU_LEDGER_PARITY_PASS`), matching frozen CPU ledgers `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` (`single`) and `c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6` (`mixed`). Zero unconfirmed bytes and `hidden_allocation_detected = False` across all stages.

### Aggregate 12-cell transfers, physical waits, and allocator checks (selected Arm `B`, per repetition)

| Scope | Verification mode | Arm | Demand (B) | Readback (B) | Combined (B) | Demand sub | Readback sub | Physical waits | Allocator checks | Resident allocs | Wall sum (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` (6 cells) | Full (`all`) | `lru_all` | 14,418,172 | 29,026,308 | 43,444,480 | 14,734 | 28,890 | 43,624 | 14,602 | 14,488 | 4,462.672 |
| `single` (6 cells) | Full (`all`) | `zero_debt_all` | 8,239,918 | 29,026,308 | 37,266,226 | 7,146 | 28,890 | 36,036 | 875 | 761 | 2,987.534 |
| `single` (6 cells) | Loads-only (`loads`) | `lru_loads` | 14,418,172 | 14,418,172 | 28,836,344 | 14,734 | 14,734 | 29,468 | 14,602 | 14,488 | 3,313.351 |
| `single` (6 cells) | Loads-only (`loads`) | `zero_debt_loads` | 8,239,918 | 8,239,918 | 16,479,836 | 7,146 | 7,146 | 14,292 | 875 | 761 | 1,295.277 |
| `mixed` (6 cells) | Full (`all`) | `lru_all` | 44,960,138 | 67,108,380 | 112,068,518 | 44,759 | 66,690 | 111,449 | 43,880 | 43,610 | 12,061.514 |
| `mixed` (6 cells) | Full (`all`) | `zero_debt_all` | 37,424,798 | 67,108,380 | 104,533,178 | 34,319 | 66,690 | 101,009 | 17,703 | 17,433 | 9,616.599 |
| `mixed` (6 cells) | Loads-only (`loads`) | `lru_loads` | 44,960,138 | 44,960,138 | 89,920,276 | 44,759 | 44,759 | 89,518 | 43,880 | 43,610 | 10,351.905 |
| `mixed` (6 cells) | Loads-only (`loads`) | `zero_debt_loads` | 37,424,798 | 37,424,798 | 74,849,596 | 34,319 | 34,319 | 68,638 | 17,703 | 17,433 | 7,138.095 |
| **12-cell total** | Full (`all`) | `lru_all` / `zero_debt_all` | 59,378,310 / 45,664,716 | 96,134,688 / 96,134,688 | 155,512,998 / 141,799,404 | 59,493 / 41,465 | 95,580 / 95,580 | 155,073 / 137,045 | 58,482 / 18,578 | 58,098 / 18,194 | 16,524.186 / 12,604.133 |
| **12-cell total** | Loads-only (`loads`) | `lru_loads` / `zero_debt_loads` | 59,378,310 / 45,664,716 | 59,378,310 / 45,664,716 | 118,756,620 / 91,329,432 | 59,493 / 41,465 | 59,493 / 41,465 | 118,986 / 82,930 | 58,482 / 18,578 | 58,098 / 18,194 | 13,665.256 / 8,433.372 |

Demand savings (identical to frozen CIM-20 CPU ledger):
- `single` (6 cells): `33.7593%` mean per-cell, `42.8505%` aggregate (`4 wins / 2 ties / 0 losses`); combined `all` saving `13.0140%` mean / `14.2210%` aggregate.
- `mixed` (6 cells): `20.1982%` mean per-cell, `16.7600%` aggregate (`6 wins / 0 ties / 0 losses`); combined `all` saving `7.3885%` mean / `6.7239%` aggregate.
- **Full 12-cell grid**: `26.9788%` mean per-cell, `23.0953%` aggregate (`10 wins / 2 ties / 0 losses`); combined `all` saving `10.2013%` mean / `8.8183%` aggregate; combined `loads` saving `26.9788%` mean / `23.0953%` aggregate. Maximum resident weight payload: `129,666 B` (`single`), `254,464 B` (`mixed`).

### Per-cell breakdown and matched `zero_debt / LRU` ratios (Arm `B`)

#### `single_B` — Full verification (`all`) vs Loads-only (`loads`)

| Seed | Budget (KiB) | Steps | LRU / ZD demand (B) | Demand saving | Full readback (B) | LRU / ZD wall `all` (ms) | ZD/LRU wall `all` | LRU / ZD wall `loads` (ms) | ZD/LRU wall `loads` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20001 | 64 | 16 | 5,149,152 / 4,122,262 | 19.94% | 5,344,992 | 1,105.543 / 674.037 | 0.609688 | 1,067.068 / 540.675 | 0.506692 |
| 20001 | 128 | 16 | 2,087,712 / 786,052 | 62.35% | 5,344,992 | 775.091 / 528.916 | 0.682392 | 502.407 / 157.682 | 0.313853 |
| 20001 | 256 | 16 | 129,666 / 129,666 | 0.00% | 5,344,992 | 462.420 / 467.888 | **1.011824** | 48.563 / 53.175 | **1.094978** |
| 20002 | 64 | 22 | 4,056,268 / 2,682,298 | 33.87% | 4,330,444 | 969.433 / 549.719 | 0.567052 | 965.593 / 399.316 | 0.413545 |
| 20002 | 128 | 22 | 2,865,708 / 389,974 | 86.39% | 4,330,444 | 793.515 / 401.208 | 0.505609 | 685.692 / 97.545 | 0.142258 |
| 20002 | 256 | 22 | 129,666 / 129,666 | 0.00% | 4,330,444 | 356.670 / 365.767 | **1.025506** | 44.029 / 46.884 | **1.064862** |

#### `mixed_B` — Full verification (`all`) vs Loads-only (`loads`)

| Seed | Budget (KiB) | Steps | LRU / ZD demand (B) | Demand saving | Full readback (B) | LRU / ZD wall `all` (ms) | ZD/LRU wall `all` | LRU / ZD wall `loads` (ms) | ZD/LRU wall `loads` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20001 | 64 | 44 | 14,038,168 / 12,860,284 | 8.39% | 14,103,448 | 3,321.941 / 2,250.682 | 0.677520 | 3,295.722 / 2,053.911 | 0.623205 |
| 20001 | 128 | 44 | 6,214,488 / 5,624,264 | 9.50% | 14,103,448 | 2,047.459 / 2,025.627 | 0.989337 | 1,402.487 / 1,317.178 | 0.939172 |
| 20001 | 256 | 44 | 4,808,910 / 3,091,450 | 35.71% | 14,103,448 | 1,947.406 / 1,627.926 | 0.835946 | 1,239.928 / 738.020 | 0.595212 |
| 20002 | 64 | 46 | 8,213,788 / 7,209,958 | 12.22% | 8,266,012 | 1,836.149 / 1,330.856 | 0.724808 | 1,844.779 / 1,229.142 | 0.666281 |
| 20002 | 128 | 46 | 6,512,988 / 5,626,554 | 13.61% | 8,266,012 | 1,589.887 / 1,396.728 | 0.878507 | 1,430.601 / 1,176.952 | 0.822698 |
| 20002 | 256 | 46 | 5,171,796 / 3,012,288 | 41.76% | 8,266,012 | 1,318.671 / 984.780 | 0.746797 | 1,138.388 / 622.892 | 0.547170 |

### Paired ratio summaries (Arm `B`)

| Scope & comparison | Median ratio | Range (min–max) | Faster / Slower cells |
|---|---:|---:|---:|
| `single_B` `zero_debt / lru` wall (`all` / `loads`) | **0.646040** / **0.460118** | `0.505609–1.025506` / `0.142258–1.094978` | 4/6 / 4/6 |
| `single_B` `zero_debt / lru` execute (`all` / `loads`) | **0.633229** / **0.445534** | `0.485102–1.009537` / `0.111844–1.027280` | 4/6 / 5/6 |
| `mixed_B` `zero_debt / lru` wall (`all` / `loads`) | **0.791371** / **0.644743** | `0.677520–0.989337` / `0.547170–0.939172` | **6/6** / **6/6** |
| `mixed_B` `zero_debt / lru` execute (`all` / `loads`) | **0.767498** / **0.633966** | `0.667924–0.981567` / `0.504333–0.928782` | **6/6** / **6/6** |
| **12-cell combined** `zero_debt / lru` wall (`all` / `loads`) | **0.735803** / **0.609209** | `0.505609–1.025506` / `0.142258–1.094978` | **10/12** / **10/12** |
| **12-cell combined** `loads / all` wall (`lru` / `zero_debt`) | **0.863702** / **0.641388** | `0.105019–1.004700` / `0.113650–0.923572` | 11/12 / 12/12 |

### Host-observed timing sums (ms, 6-cell sums per regime, Arm `B`)

| Regime & Arm | Setup | Plan | Preflight | Allocate | Demand copy | Demand wait | Readback copy | Readback wait | Verify | Execute | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_B` `lru_all` | 8.415 | 63.351 | 8.226 | 140.636 | 280.294 | 869.549 | 410.212 | 1,562.779 | 49.934 | 4,387.949 | 4,462.672 |
| `single_B` `zero_debt_all` | 8.339 | 95.847 | 6.600 | 8.501 | 102.817 | 400.090 | 394.604 | 1,619.159 | 44.685 | 2,876.508 | 2,987.534 |
| `single_B` `lru_loads` | 9.724 | 59.860 | 7.099 | 139.587 | 286.036 | 823.750 | 219.051 | 749.902 | 28.607 | 3,241.416 | 3,313.351 |
| `single_B` `zero_debt_loads` | 8.375 | 87.234 | 5.335 | 8.720 | 105.228 | 399.023 | 98.148 | 388.164 | 12.623 | 1,195.359 | 1,295.277 |
| `mixed_B` `lru_all` | 8.482 | 223.161 | 20.925 | 430.659 | 855.531 | 2,695.553 | 958.510 | 3,561.991 | 119.037 | 11,813.334 | 12,061.514 |
| `mixed_B` `zero_debt_all` | 8.972 | 332.660 | 18.749 | 186.599 | 573.723 | 2,052.900 | 932.468 | 3,697.735 | 110.993 | 9,260.017 | 9,616.599 |
| `mixed_B` `lru_loads` | 8.484 | 224.542 | 19.247 | 429.675 | 845.443 | 2,683.610 | 660.429 | 2,348.790 | 86.746 | 10,103.768 | 10,351.905 |
| `mixed_B` `zero_debt_loads` | 8.714 | 320.954 | 16.610 | 184.420 | 570.765 | 2,030.882 | 494.380 | 1,915.905 | 64.299 | 6,793.558 | 7,138.095 |

## All regressions and caveats

1. **Full-residency `single` 256 KiB cells (`2/12` overall cells regress on wall time in both modes)**:
   - `seed 20001, 256 KiB`: demand tied (`129,666 B`, `0%` saving); `zero_debt/LRU` wall ratio **`1.011824`** (`all`) and **`1.094978`** (`loads`, execute `1.027280`).
   - `seed 20002, 256 KiB`: demand tied (`129,666 B`, `0%` saving); `zero_debt/LRU` wall ratio **`1.025506`** (`all`) and **`1.064862`** (`loads`, execute `0.983998`).
   - Cause: unchanged Python CIM-14 `choose_plan` overhead when demand traffic is identical.
2. **Arm `A` alone regressed CPU time vs `sync` (`+12.4%` in matched diagnostic; `96.92 CPU s` screen miss on `single_A`)**:
   - Under WSL2 `/dev/dxg`, `cudaEventBlockingSync` alone increased kernel `sys` time (`1.06 -> 5.94 s` in diagnostic; `31.02 s` on `single_A`) without removing redundant per-copy `memory_reserved()` checks.
3. **Per-backend non-default `torch.cuda.Stream` increased `allocator_reserved_peak` vs default stream**:
   - Creating a fresh `torch.cuda.Stream` per `CIM22Backend` instance retained per-stream caching-allocator slabs across repeated backends (`micro`: `22 -> 116 MiB`; `diagnostic`: `2 -> 20 MiB`; `single`/`mixed`: `2 -> 64 MiB`). All peaks stayed strictly within the `128 MiB` (`134,217,728 B`) cap with `hidden_allocation_detected = False`; future work should reuse one process-level stream.
4. **Minor `loads/all` jitter on `mixed_B` (`seed 20002, 64 KiB`, `LRU`)**:
   - `lru_loads / lru_all` wall ratio was `1.004700` (`1,844.779` vs `1,836.149 ms`, `+0.47%`) during shared-card transition (`LRU` demand bytes `8,213,788` are `99.37%` of full readback `8,266,012`).
5. **Non-constant background GPU occupancy between `single_A`, `single_B`, and `mixed_B`**:
   - The concurrent `~4.74 GiB` host job finished naturally near the end of `single_A`, leaving `single_B` and the first `90%` of `mixed_B` quiet until the deferred `12,800 MiB` job started during the final `10%` of `mixed_B`. The matched diagnostic (`sync`/`A`/`B`/`C`) all ran under uniform shared-card load and independently confirmed the `-33.9%` (`A -> B`) and `-39.8%` (`sync -> C`) CPU reductions.

## Receipt hashes and custody

All raw JSON receipts, gate outputs, `/usr/bin/time -v` logs, and `nvidia-smi` sample CSVs are retained privately on persistent ext4 storage outside Git.

| Category / Lease | Artifact | Deterministic / Semantic SHA-256 | Raw receipt SHA-256 | Gate output SHA-256 |
|---|---|---|---|---|
| CPU ref (CIM-20) | `micro.json` | *(micro)* | `af58ad3d5a85ddbf9eabb63eb4426a1d33e2c01b409cf37328a9a0858b261da6` | *(verified)* |
| CPU ref (CIM-20) | `single.json` | `eb1e9ca0...` / `48d23b2c...` | `e105084356febfa48f68361d8c4e154ec2f6d9af6f159735e19b7e6b25c88c02` | *(verified)* |
| CPU ref (CIM-20) | `mixed.json` | `c97400a4...` / `1234f848...` | `8e85a1a3258d3cc893b10fd29026a2e6d90a5fdba54d2c245d1ea0f674f98bc9` | *(verified)* |
| CUDA diag (`6ca7b39c`) | `micro_sync.json` | *(micro)* | `fd29372bca68f650a79749825ab26acde6c5b5da921ee4ebee26bc77f4cbd5cd` | `a9dd18f0dbe404a70205efc30bce1ba6b6535edecbf189516a9dee32352da16f` |
| CUDA diag (`6ca7b39c`) | `micro_A.json` | *(micro)* | `0a368f7d6b553b6f38ee92779f867d70fc447a2ff86535a5a06d72b8c467c697` | `23734c2a739ffd0c2fb7d597df4000c3c9574dcadcc02a93409f34ff0bf42fd9` |
| CUDA diag (`6ca7b39c`) | `micro_B.json` | *(micro)* | `fb6cec124f488248598fc7fc7b79f7b06f242d8f88fb81ab722acb463567cb95` | `1d4c0557da202a0caf06ae5fba01b163022ccb3083d7b68f53c4ebb313c8cc37` |
| CUDA diag (`6ca7b39c`) | `micro_C.json` | *(micro, 1 wait/repeat)* | `358e63e9497f5ed78537f9c1373c5ec5b47aa8f5e74844b7fc165ab9303a594c` | `2631093e4eb69445e3c1baeecf82a3bf62859794a0574949adc1535b8b96d864` |
| CUDA diag (`6ca7b39c`) | `diagnostic_sync.json` | `d0db9400...` / `77e72f11...` | `d80df0609392b2809bb1857ce01a6556d57e7074a1c0b3bddf5d0ca97661a5e1` | `6349adb6256911743ea67591af97b486152d5e963f02623f09297cc699775f80` |
| CUDA diag (`6ca7b39c`) | `diagnostic_A.json` | `d0db9400...` / `77e72f11...` | `77df8c58c854c4dc3d954ec43ab5599a34f7d7fc1498181f33592aa0d01af6b9` | `126b530ff50ee4c7aa23fcfe44349f1999c79f8eb82081ef2a4e01f0a5ce5117` |
| CUDA diag (`6ca7b39c`) | `diagnostic_B.json` | `d0db9400...` / `77e72f11...` | `7d20424aec413bdbd011e6b1dd9218219fc36fe1fe6415177a4c9e2815ab2d47` | `05a2aaf3cecebf85a2633f266a16327bfc80340ef86f7854809946a9b3a0f64a` |
| CUDA diag (`6ca7b39c`) | `diagnostic_C.json` | `0f723dfc...` / `77e72f11...` | `3f7ed89f202c5e6308b5cf8c9821444fb64ecf37cba77658431464a1c585e9ee` | `b24b64c8c9e3a28f27c1fb056503d23fe2a70d3384f01c10856c87580181ad68` |
| CUDA qual (`e0d0d15f`) | `single_A.json` | `eb1e9ca0...` / `48d23b2c...` | `76018917df091ec8d56507a6f3ae4e2c3c7e32fe2ad8171df0e39fdb03bcc3d3` | `577156fc...` (`verify_cuda`: `48ec2baa...`) |
| CUDA qual (`e0d0d15f`) | `single_B.json` | `eb1e9ca0...` / `48d23b2c...` | `20b1051ebc14511d9897f7e2ea14dd83c35cb436029273fa496472f7814f049d` | `48b7dfaf...` (`verify_cuda`: `06167fa3...`) |
| CUDA qual (`e0d0d15f`) | `mixed_B.json` | `c97400a4...` / `1234f848...` | `cf9b4b956a481299aaf338151d2cf895bbae0ee167869ccc25c4e55809aa7b9a` | `31782cb4...` (`verify_cuda`: `35006bd0...`) |

Full semantic projection digests (independent of timing and fence topology):
- `diagnostic`: `77e72f11387dcccfc0f9447e2fada3f45a511aabd2da9a65b7ab09a2d6dc9d0d`
- `single`: `48d23b2c0c3b1cb79052dce9c9767fc362d5a598c0536fd559fbd0ea1dd33db4`
- `mixed`: `1234f84836c438ad42b3361e5472a7ca396b8c2c4ca5cb74ce3c574a0a40b2e5`

## Verification, test status, and reproduction

- **Historical checksums (`sha256sum -c training/aleph_next/cim_06_trace/CIM21_SHA256SUMS`)**: `4/4 OK`.
- **Targeted tests (`tests/test_cim20_device_transfer.py` + `tests/test_cim22_transfer.py`)**: **`28 passed`** (`7.04 s`) in WSL2 (`Python 3.12.3`, `torch 2.13.0+cu129`, `pytest 9.2.0`), including `4 × 729 = 2,916` exhaustive short-trace pairs and all arm `C` fault-quarantine seams.
- **CPU semantic replay parity (`A`, `B`, `C` × `micro`/`diagnostic`/`single`/`mixed`)**: **`12/12 PASS`** against verified CIM-20 CPU reference receipts before CUDA execution.
- **Full `pytest` (WSL2 native ext4, clean CPU DataGoblin venv)**: **`826 passed, 37 skipped, 0 failed`** (`62.36 s`; skips are missing optional `torch`/`autograd`/`hyperon`/`vramorama`).
- **Lint (`ruff check .`, `ruff 0.17.6`)**: **`All checks passed!`**.
- **Reproducibility** (from a clean WSL2 checkout, inside an authorized `2 GiB` VRAMorama window, with persistent private ext4 receipt storage outside Git):

```bash
set -euo pipefail
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM21_SHA256SUMS"
sha256sum -c "$D/CIM22_SHA256SUMS"
OUT=$(mktemp -d "${HOME}/cim22_private_receipts/repro-XXXXXX")
for r in micro single mixed; do
  case "$r" in micro) io=256 ;; single) io=512 ;; mixed) io=1536 ;; esac
  python "$D/device_transfer.py" --device cpu --max-io-mib "$io" --regime "$r" --out "$OUT/cpu_$r.json"
  python "$D/verify_cuda_receipt.py" "$OUT/cpu_$r.json" --regime "$r" --device cpu --max-io-mib "$io"
done
for r in micro single mixed; do
  case "$r" in
    micro)  io=256  cpu=60  wall=120 ;;
    single) io=512  cpu=120 wall=180 ;;
    mixed)  io=1536 cpu=180 wall=300 ;;
  esac
  timeout --kill-after=5s "$((wall+5))s" python "$D/cim22_transfer.py" \
    --arm B --device cuda:0 --allow-cuda --cuda-allocator-mib 128 \
    --max-io-mib "$io" --cpu-seconds "$cpu" --wall-seconds "$wall" \
    --regime "$r" --out "$OUT/cuda_B_$r.json"
  python "$D/verify_cim22_receipt.py" "$OUT/cuda_B_$r.json" \
    --regime "$r" --arm B --device cuda:0 --cpu-ref "$OUT/cpu_$r.json" \
    --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080"
  python "$D/verify_cuda_receipt.py" "$OUT/cuda_B_$r.json" \
    --regime "$r" --device cuda:0 --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080"
done
```

## Review gate before next step

Synthetic CUDA transfer parity (`micro`, `single`, `mixed`) is now qualified under unchanged resource caps. Stop here for review before reusing a process-level CUDA stream, integrating the CIM-18/CIM-19 persistent planner, or authorizing any real KV / quantized checkpoint work.
