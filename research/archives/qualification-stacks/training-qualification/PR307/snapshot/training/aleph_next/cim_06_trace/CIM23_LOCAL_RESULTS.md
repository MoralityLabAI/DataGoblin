# CIM-23: Persistent Native Planner & Reusable CUDA Stream Qualification Results

2026-12-08. Executed against registered protocol [CIM23_REGISTRATION.md](CIM23_REGISTRATION.md) at commit `bec336ca1a460d329bfcb8e894c4cc2cdb5c0e00` (parent CIM-22 `3be5528a35b2e73ec39c47f9a0d722764eb8113f`, hosted CI `47979687323` green), branch `research/cim-06-native-trace-20261207`, draft PR `#307`.

## Decision and verdict

**Verdict: `CUDA_PERSISTENT_PLANNER_AND_STREAM_REUSE_PASS`**

- **Primary factorial diagnostic gates (`4 cells × 4 arms = 16` fresh processes, rotated factor order, `128 MiB` allocator cap, `512 MiB` I/O / `120 CPU s` / `180 wall s` caps)**: **`CIM23_DIAGNOSTIC_GATES_PASS`**
  - **Guard planning reduction (`P1` vs `P0`, gate `>= 30%`)**: **`82.78%` (`all`) / `82.84%` (`loads`)** median at `S0`; **`81.27%` (`all`) / `82.17%` (`loads`)** median at `S1` (every individual cell `75.05–87.64%`).
  - **Reserved-allocator reduction (`S1` vs `S0`, gate `>= 25%`)**: **`90.00%`** median (and on all 4 cells) at both `P0` and `P1` (`20.0 MiB -> 2.0 MiB`); **`81.03%`** on `micro` (`P0S0 116.0 MiB -> P1S1 22.0 MiB`).
  - **Exact parity & lifecycle**: `16/16` cells matched verified CIM-20 CPU reference rows and independent preflighted `submitted_total`; `0` boundary/capacity/hidden-allocation violations; `S1` created `1` stream across `10` sequential backends per diagnostic process (`S0` created `10`), with `10` verified close drains (`0.46–0.92 ms` total).
- **Full `P1S1` qualification (`single` then `mixed`, once each, unchanged original resource caps, executed alongside an untouched `9.20 GiB` / `97–99%` active host training job)**:
  - **`single_P1S1`**: **`PASS`** — **`46.21 CPU s`** (`26.24 s` user + `19.97 s` sys, `rusage 45.46 s`, **`<= 50 CPU s` screen PASS**), `46.83 s` wall (`<= 180 s`), `458,791,364 B` submitted, **`2.0 MiB` (`2,097,152 B`)** reserved allocator peak (`182,784 B` allocated), `1` stream (`5.925 ms`), `84` close drains (`1.424 ms`). Frozen CPU ledger `eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db` verified by **both** `verify_cim23_receipt.py` (`CIM23_FULL_PARITY_PASS`) and unchanged `verify_cuda_receipt.py` (`CPU_LEDGER_PARITY_PASS`).
  - **`mixed_P1S1`**: **`PASS`** — **`151.75 CPU s`** (`93.16 s` user + `58.59 s` sys, `rusage 150.37 s`, **`<= 180 CPU s` ceiling PASS** with `28.25 s` headroom), `150.26 s` wall (`<= 300 s`), `1,360,716,400 B` submitted, **`2.0 MiB` (`2,097,152 B`)** reserved allocator peak (`366,080 B` allocated), `1` stream (`5.779 ms`), `84` close drains (`1.643 ms`). Frozen CPU ledger `c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6` verified by **both** `verify_cim23_receipt.py` (`CIM23_FULL_PARITY_PASS`) and unchanged `verify_cuda_receipt.py` (`CPU_LEDGER_PARITY_PASS`).
- **Historical immutability**: `CIM21_SHA256SUMS` (`4/4 OK`) and `CIM22_SHA256SUMS` (`4/4 OK`) untouched; immutable `persistent_placement.c` compiled with `cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared` (zero warnings, zero new C code).

Scope is synthetic `uint8` CUDA transfer qualification only. No checkpoint downloads, real KV allocation, quantized kernel execution, or accelerator energy claims occurred. Stopped for operator review.

## Implementation summary

- `training/aleph_next/cim_06_trace/cim23_runtime.py`: four-arm factorial runtime (`P0S0`, `P1S0`, `P0S1`, `P1S1`) fixed on CIM-22 arm `B` synchronization/allocator semantics (`1` blocking event wait per copy; per-allocation and successful-plan-boundary allocator checks plus load-free hidden-allocation detection).
  - **`P1` planner stack**: `fast_reference.RunningLRU` on both `lru` and `zero_debt` arms; unchanged static `inventory_dispatch.declaration` + `inventory_dispatch.Envelope` on `zero_debt`; certified full-fit direct path (`"actual_lru"`, no native planner created) when `envelope.certified`; otherwise immutable C18 `persistent_planner.PersistentPlanner` (`register` / `prepare` / `finish(ticket, True)` after executor + boundary verification; aborts pending ticket and quarantines session on failure with zero shadow adoption).
  - **`S0`/`S1` stream ownership (`StreamOwner`)**: sequential single-owner stream lifecycle controller (`S0` creates a fresh stream/event per backend; `S1` owns one dedicated stream/event per process). Enforces single active holder, drops all `_resident`/`scratch` tensor references before close-time drain synchronization and `stream.query() and event.query()` check, records separate `streams_created`, `events_created`, `stream_create_ns`, `close_drains`, and `close_drain_ns` counters outside copy fences, and permanently poisons the process-owned stream on any allocation/copy/wait/verify/close error (refusing reuse or new sessions). Includes `FakeStreamFactory` for CPU lifecycle tests.
  - **Frozen row compatibility**: stores all new planner/stream diagnostics in top-level `stream_lifecycle` and `cim23_telemetry` fields outside frozen `rows`, keeping `micro`, `single`, and `mixed` receipts directly verifiable by unchanged `verify_cuda_receipt.py`.
- `training/aleph_next/cim_06_trace/verify_cim23_receipt.py`: fail-closed verifier for `micro`, `diag_cell`, `single`, and `mixed` receipts plus `--check-diagnostic-dir` primary gate evaluator (`>= 30%` planning reduction and `>= 25%` reserved-allocator reduction). Independently checks verified CIM-20 CPU reference receipts, preflighted `submitted_total`, exact deterministic + semantic parity, `stream_lifecycle` invariants, and arm `B` wait/allocator-check counts.
- `tests/test_cim23_runtime.py`: 10 CPU test suites covering `S0`/`S1` stream reuse and single-owner enforcement, stream poisoning on transfer/payload/close-query faults, preflight rejections, certified full-fit direct path (cold, empty, repeated requests), static declaration rejection, native ticket abort on mid-transfer fault, exhaustive `4 × 729 = 2,916` variable-capacity trace pairs across all four arms and both verification modes, and positive/negative `verify_cim23_receipt.py` gates.

## Environment, GPU identity, admission, and background occupancy

- **Runtime**: WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`, Ubuntu `24.04.5 LTS`), Python `3.12.3`, PyTorch `2.13.0+cu129` (CUDA `12.9`), NVIDIA driver `577.05`, `cc` (`gcc 13.3.0`), `pytest 9.2.0`, `ruff 0.17.6`.
- **Physical GPU (`cuda:0`)**: `NVIDIA GeForce RTX 5080 Laptop GPU`, compute capability `(12, 0)` (`sm_120`), `16,303 MiB` (`17,094,475,776 B`) total memory, `15,915 MiB` VRAMorama pool (`512 MiB` headroom).
- **Separate CUDA context overhead (fresh probe on quiet card)**: `nvidia-smi` `0 -> 192 MiB` on `torch.cuda.mem_get_info(0)` (`allocated = 0 B`, `reserved = 0 B`) -> **`+192 MiB` CUDA context/driver overhead** outside the `128 MiB` PyTorch caching-allocator cap.
- **VRAMorama admission & shared-card telemetry (`250 ms` `nvidia-smi` sampling)**:
  - **Lease `00442a82`** (`2 GiB`, `17 s` settle, `15,403 MiB` free): context probe, `micro` (`P0S0`, `P1S1`), and all 16 diagnostic processes. `micro`, `single 20001 64` (all 4 arms), `single 20001 256` (all 4 arms), and `mixed 20001 128` (`P0S1`, `P1S1`) ran on a quiet card (`0–244 MiB`, `0–11%` util); a concurrent `~9.20 GiB` / `50–99%` host training job started during `mixed 20001 128` (`P0S0`, `P1S0`) and stayed active across all 4 arms of `mixed 20001 256`. Accordingly, end-to-end wall/CPU comparisons on `mixed 20001 128` are **descriptive**, while `plan_ns` (CPU planning) and `allocator_reserved_peak` (deterministic allocator reservation) remain cleanly comparable across all 4 cells.
  - **Lease `75cc4763`** (`2 GiB`, `16 s` settle, `2,599 MiB` available alongside an active `12,800 MiB` host training lease holding `9,199 MiB` at `97–99%` GPU util, preserved untouched and verified still running at `97%` post-run): full `P1S1` `single` then `mixed`. Both stages ran under heavy shared-card load (`9,200–9,405 MiB`, median `98%` GPU util; `+205 MiB` total card delta = `~192 MiB` context + `2 MiB` allocator + `~11 MiB` driver/stream state). Do not treat cross-run wall comparisons against CIM-22 (different background occupancy) as causally isolated.
- **Sampling caveat**: under WSL2/WDDM, `nvidia-smi` reports whole-card aggregate memory at `250 ms` polling intervals, not per-WSL-process VRAM; neither `nvidia-smi` samples nor PyTorch allocator peaks represent a hard physical VRAM ceiling.

## Microbenchmark pre-check (`P0S0` vs `P1S1`)

Caps: `128 MiB` allocator / `256 MiB` I/O / `60 CPU s` / `120 wall s`. Both passed `verify_cim23_receipt.py` (`CIM23_MICRO_GATE_PASS`) and unchanged `verify_cuda_receipt.py` (`MICRO_GATE_PASS`) with `114,081,792 B` submitted and `hidden_allocation_detected = False`.

| Arm | Alloc peak (B) | Reserved peak (B / MiB) | Streams created | Close drains | Stream create (ms) | Close drain total (ms) | CPU (`u+s`, s) | Wall (s) | Max RSS (KiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `P0S0` | 16,777,216 | `121,634,816` (`116.0 MiB`) | 24 | 24 | 8.090 | 0.820 | 4.42 (`3.85+0.57`) | 3.532 | 827,368 |
| `P1S1` | 16,777,216 | **`23,068,672` (`22.0 MiB`, `-81.03%`)** | **1** | 24 | 5.076 | 0.531 | 4.22 (`3.70+0.52`) | 2.466 | 827,792 |

## Matched 4×4 factorial diagnostic

Four predeclared cells × four arms = 16 fresh processes (`2` timed repeats + full audit; single-stage caps `128 MiB` / `512 MiB` / `120 CPU s` / `180 wall s`; factor order rotated across cells: `64`: `P0S0,P1S0,P0S1,P1S1`; `256 single`: `P1S0,P0S1,P1S1,P0S0`; `128 mixed`: `P0S1,P1S1,P0S0,P1S0`; `256 mixed`: `P1S1,P0S0,P1S0,P0S1`). All 16 passed `CIM23_DIAG_CELL_PASS` with exact CPU semantic/row parity, `0` hidden allocations, and `10` close drains each.

### Primary diagnostic gate evaluation (`CIM23_DIAGNOSTIC_GATES_PASS`)

| Gate | Factor slice | Per-cell reductions (`single 64`, `single 256`, `mixed 128`, `mixed 256`) | Median | Threshold | Status |
|---|---|---|---:|---:|---|
| Guard `plan_ns` (`P1` vs `P0`) | `S0`, `zero_debt_all` | `82.31%`, `83.24%`, `77.26%`, `85.77%` | **82.78%** | `>= 30.0%` | **PASS** |
| Guard `plan_ns` (`P1` vs `P0`) | `S0`, `zero_debt_loads` | `82.65%`, `83.03%`, `78.30%`, `87.09%` | **82.84%** | `>= 30.0%` | **PASS** |
| Guard `plan_ns` (`P1` vs `P0`) | `S1`, `zero_debt_all` | `85.02%`, `77.53%`, `75.05%`, `86.18%` | **81.27%** | `>= 30.0%` | **PASS** |
| Guard `plan_ns` (`P1` vs `P0`) | `S1`, `zero_debt_loads` | `84.57%`, `79.77%`, `75.98%`, `87.64%` | **82.17%** | `>= 30.0%` | **PASS** |
| Reserved allocator (`S1` vs `S0`) | `P0` (`P0S1` vs `P0S0`) | `90.00%`, `90.00%`, `90.00%`, `90.00%` | **90.00%** | `>= 25.0%` | **PASS** |
| Reserved allocator (`S1` vs `S0`) | `P1` (`P1S1` vs `P1S0`) | `90.00%`, `90.00%`, `90.00%`, `90.00%` | **90.00%** | `>= 25.0%` | **PASS** |

Factor interaction: the two factors act orthogonally. `P1` delivers `81.3–82.8%` median guard planning reduction regardless of stream mode (`S0` vs `S1`), and `S1` delivers an exact `90.00%` reserved-allocator reduction (`20.0 -> 2.0 MiB`) regardless of planner mode (`P0` vs `P1`).

### Per-cell factorial diagnostic measurements

| Cell (`regime`, `seed`, `KiB`) | Arm | Reserved / Alloc peak | Streams | Create / Drain (ms) | Direct | CPU (`u+s`, s) | `plan_ns` (`lru_all` / `zd_all` / `zd_loads`, ms) | `zd/lru` wall (`all` / `loads`) | Card occupancy |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| `single 20001 64` (`96,969,850 B`) | `P0S0` | `20.0 MiB` / `89,600 B` | 10 | 8.07 / 0.61 | False | 13.40 (`8.96+4.44`) | 14.304 / 20.873 / 21.419 | `0.5551` / `0.4438` | quiet (`0–5%`) |
| `single 20001 64` | `P1S0` | `20.0 MiB` / `89,600 B` | 10 | 5.56 / 0.63 | False | 13.30 (`9.10+4.20`) | 2.896 / 3.692 / 3.717 | `0.5686` / `0.3981` | quiet (`0–6%`) |
| `single 20001 64` | `P0S1` | `2.0 MiB` / `89,600 B` | 1 | 5.06 / 0.53 | False | 12.65 (`8.38+4.27`) | 14.580 / 22.069 / 21.674 | `0.5803` / `0.4798` | quiet (`0–6%`) |
| `single 20001 64` | `P1S1` | `2.0 MiB` / `89,600 B` | 1 | 3.95 / 0.51 | False | 12.24 (`8.24+4.00`) | 2.834 / 3.307 / 3.345 | `0.5444` / `0.4300` | quiet (`0–6%`) |
| `single 20001 256` (`33,404,956 B`) | `P0S0` | `20.0 MiB` / `182,784 B` | 10 | 4.99 / 0.70 | False | 7.16 (`5.28+1.88`) | 2.445 / 7.807 / 5.370 | `0.9174` / `0.9475` | quiet (`0–5%`) |
| `single 20001 256` | `P1S0` | `20.0 MiB` / `182,784 B` | 10 | 5.05 / 0.60 | **True** | 6.63 (`4.86+1.77`) | 1.173 / 1.308 / 0.912 | `0.9793` / `1.0061` | quiet (`0–6%`) |
| `single 20001 256` | `P0S1` | `2.0 MiB` / `182,784 B` | 1 | 4.50 / 0.65 | False | 6.51 (`4.78+1.73`) | 1.925 / 6.458 / 4.961 | `0.9122` / `1.1357` | quiet (`0–6%`) |
| `single 20001 256` | `P1S1` | `2.0 MiB` / `182,784 B` | 1 | 4.17 / 0.63 | **True** | 7.03 (`5.27+1.76`) | 1.408 / 1.451 / 1.003 | `0.8907` / `1.1686` | quiet (`0–6%`) |
| `mixed 20001 128` *(descriptive wall)* | `P0S0` | `20.0 MiB` / `177,664 B` | 10 | 4.48 / 0.72 | False | 22.76 (`14.77+7.99`) | 29.973 / 44.483 / 44.696 | `0.7618` / `0.6762` | transition (`0–99%`) |
| `mixed 20001 128` *(descriptive wall)* | `P1S0` | `20.0 MiB` / `177,664 B` | 10 | 4.70 / 0.56 | False | 19.50 (`12.44+7.06`) | 5.783 / 10.116 / 9.700 | `0.9157` / `0.8340` | shared (`96–99%`) |
| `mixed 20001 128` *(descriptive wall)* | `P0S1` | `2.0 MiB` / `177,664 B` | 1 | 4.88 / 0.55 | False | 20.07 (`12.80+7.27`) | 26.621 / 40.916 / 40.198 | `0.9420` / `0.9191` | quiet (`0–11%`) |
| `mixed 20001 128` *(descriptive wall)* | `P1S1` | `2.0 MiB` / `177,664 B` | 1 | 4.32 / 0.61 | False | 19.81 (`12.73+7.08`) | 5.724 / 10.209 / 9.654 | `0.9087` / `0.9349` | quiet (`0–11%`) |
| `mixed 20001 256` | `P0S0` | `20.0 MiB` / `366,080 B` | 10 | 4.89 / 0.66 | False | 17.18 (`11.16+6.02`) | 54.970 / 77.982 / 75.467 | `0.8557` / `0.6025` | shared (`50–99%`) |
| `mixed 20001 256` | `P1S0` | `20.0 MiB` / `366,080 B` | 10 | 4.71 / 0.64 | False | 16.56 (`11.05+5.51`) | 5.906 / 11.099 / 9.746 | `0.7979` / `0.5714` | shared (`96–99%`) |
| `mixed 20001 256` | `P0S1` | `2.0 MiB` / `366,080 B` | 1 | 5.86 / 0.46 | False | 17.65 (`11.76+5.89`) | 56.070 / 78.699 / 77.521 | `0.8239` / `0.5985` | shared (`72–99%`) |
| `mixed 20001 256` | `P1S1` | `2.0 MiB` / `366,080 B` | 1 | 4.91 / 0.92 | False | 16.39 (`10.66+5.73`) | 5.899 / 10.879 / 9.584 | `0.7992` / `0.5617` | shared (`96–99%`) |

## Full `P1S1` qualification (`single` and `mixed`)

Executed once each with fixed arm `P1S1` under unchanged original caps (`128 MiB` allocator; `single` `512 MiB / 120 CPU s / 180 wall s`; `mixed` `1536 MiB / 180 CPU s / 300 wall s`; outer timeout `wall+5 s`).

| Stage | CPU (`u+s`, s) | `rusage` CPU (s) | Wall (s) | Max RSS (KiB) | Submitted (B) | Alloc / Res peak | Streams / Drains | Create / Drain (ms) | Frozen ledger & gates |
|---|---:|---:|---:|---:|---:|---|---|---:|---|
| `single_P1S1` | **`46.21`** (`26.24+19.97`) | 45.46 | 46.827 | 765,192 | 458,791,364 | `182,784 B` / **`2.0 MiB`** | `1` / `84` | 5.925 / 1.424 | `eb1e9ca0...` — **PASS (`<= 50 s` screen)** |
| `mixed_P1S1` | **`151.75`** (`93.16+58.59`) | 150.37 | 150.256 | 807,680 | 1,360,716,400 | `366,080 B` / **`2.0 MiB`** | `1` / `84` | 5.779 / 1.643 | `c97400a4...` — **PASS (`<= 180 s` cap)** |

### Aggregate 6-cell and 12-cell transfer, wait, and planner breakdown (`P1S1`)

| Regime & Arm | Demand (B) | Readback (B) | Combined (B) | Physical waits | Alloc checks | `plan_ns` (ms: `gate`/`ref`/`choose`/`commit`) | Execute (ms) | Wall (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `single` `lru_all` | 14,418,172 | 29,026,308 | 43,444,480 | 43,624 | 14,602 | `13.059` (`0.05`/`5.85`/`7.23`/`0.00`) | 4,185.998 | 4,214.587 |
| `single` `zero_debt_all` | 8,239,918 | 29,026,308 | 37,266,226 | 36,036 | 875 | `16.825` (`0.38`/`5.69`/`11.08`/`0.97`) | 2,542.535 | 2,579.099 |
| `single` `lru_loads` | 14,418,172 | 14,418,172 | 28,836,344 | 29,468 | 14,602 | `12.326` (`0.05`/`5.53`/`6.94`/`0.00`) | 3,183.997 | 3,208.833 |
| `single` `zero_debt_loads` | 8,239,918 | 8,239,918 | 16,479,836 | 14,292 | 875 | `14.466` (`0.27`/`5.02`/`9.45`/`0.65`) | 1,070.414 | 1,098.894 |
| `mixed` `lru_all` | 44,960,138 | 67,108,380 | 112,068,518 | 111,449 | 43,880 | `38.629` (`0.14`/`17.63`/`20.93`/`0.00`) | 11,765.783 | 11,838.802 |
| `mixed` `zero_debt_all` | 37,424,798 | 67,108,380 | 104,533,178 | 101,009 | 17,703 | `71.308` (`0.91`/`17.51`/`53.65`/`3.89`) | 9,010.822 | 9,115.892 |
| `mixed` `lru_loads` | 44,960,138 | 44,960,138 | 89,920,276 | 89,518 | 43,880 | `39.218` (`0.14`/`17.89`/`21.37`/`0.00`) | 10,274.790 | 10,346.132 |
| `mixed` `zero_debt_loads` | 37,424,798 | 37,424,798 | 74,849,596 | 68,638 | 17,703 | `69.349` (`0.87`/`17.00`/`52.07`/`3.55`) | 7,231.792 | 7,333.637 |

### Per-cell `P1S1` ratios and secondary full-fit endpoint

| Regime | Seed | Budget (KiB) | Direct (`sc`/`fb`) | `plan_ns` (`lru_all` / `zd_all` / `lru_loads` / `zd_loads`, ms) | `wall` (`lru_all` / `zd_all`, ms) | ZD/LRU wall `all` | `wall` (`lru_loads` / `zd_loads`, ms) | ZD/LRU wall `loads` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `single` | 20001 | 64 | False (`0`/`16`) | 2.992 / 3.373 / 2.966 / 3.264 | 1,119.407 / 592.396 | 0.529206 | 1,122.017 / 478.265 | 0.426255 |
| `single` | 20001 | 128 | False (`0`/`16`) | 1.981 / 3.292 / 1.985 / 2.678 | 687.866 / 444.352 | 0.645986 | 454.450 / 125.275 | 0.275663 |
| `single` | 20001 | 256 | **True (`0`/`0`)** | 1.244 / 1.205 / 1.005 / 1.043 | 395.497 / 396.900 | **1.003549** | 46.130 / 45.654 | 0.989695 |
| `single` | 20002 | 64 | False (`0`/`22`) | 2.864 / 4.076 / 2.794 / 3.493 | 938.704 / 462.623 | 0.492832 | 905.895 / 327.249 | 0.361244 |
| `single` | 20002 | 128 | False (`0`/`22`) | 2.450 / 3.366 / 2.576 / 2.967 | 719.364 / 330.330 | 0.459197 | 633.687 / 75.316 | 0.118854 |
| `single` | 20002 | 256 | **True (`0`/`0`)** | 1.529 / 1.513 / 0.999 / 1.021 | 353.750 / 352.498 | 0.996461 | 46.655 / 47.134 | **1.010261** |
| `mixed` | 20001 | 64 | False (`0`/`44`) | 7.991 / 12.665 / 7.903 / 14.411 | 3,092.046 / 2,202.719 | 0.712382 | 3,132.186 / 2,504.962 | 0.799749 |
| `mixed` | 20001 | 128 | False (`0`/`44`) | 5.977 / 11.301 / 5.891 / 10.297 | 1,963.047 / 1,835.847 | 0.935203 | 1,418.206 / 1,212.998 | 0.855305 |
| `mixed` | 20001 | 256 | False (`4`/`40`) | 6.415 / 12.536 / 6.244 / 11.200 | 1,762.547 / 1,439.678 | 0.816817 | 1,154.328 / 651.600 | 0.564485 |
| `mixed` | 20002 | 64 | False (`0`/`46`) | 6.343 / 9.616 / 6.760 / 9.540 | 1,876.159 / 1,180.888 | 0.629418 | 1,835.874 / 1,080.849 | 0.588738 |
| `mixed` | 20002 | 128 | False (`0`/`46`) | 5.819 / 11.214 / 5.829 / 12.113 | 1,691.814 / 1,352.094 | 0.799198 | 1,476.108 / 1,208.125 | 0.818453 |
| `mixed` | 20002 | 256 | False (`3`/`43`) | 6.085 / 13.975 / 6.591 / 11.788 | 1,453.189 / 1,104.667 | 0.760167 | 1,329.429 / 675.103 | 0.507815 |

- **Paired ratio summary (`P1S1`)**:
  - `single_P1S1` `zero_debt/LRU` wall: median **`0.587596`** (`all`, `5/6` faster, max `1.003549`) / **`0.393749`** (`loads`, `5/6` faster, max `1.010261`).
  - `mixed_P1S1` `zero_debt/LRU` wall: median **`0.779682`** (`all`, **`6/6` faster**, max `0.935203`) / **`0.694243`** (`loads`, **`6/6` faster**, max `0.855305`).
  - **Combined 12-cell `P1S1` `zero_debt/LRU` wall**: median **`0.736275`** (`all`, **`11/12` faster**, range `0.459197–1.003549`) / **`0.576611`** (`loads`, **`11/12` faster**, range `0.118854–1.010261`).
  - **Secondary full-fit endpoint (`single 256 KiB`, 2 cells, descriptive only)**: certified direct path (`direct=True`) eliminated the CIM-14 planner gap (`plan_ns` matched `LRU` within `<= 0.04 ms`), yielding `zero_debt/LRU` wall ratios `1.003549` / `0.996461` (`all`) and `0.989695` / `1.010261` (`loads`).

### Host-observed timing sums (ms, 6-cell sums, `P1S1`)

| Regime & Arm | Setup | Plan | Preflight | Allocate | Demand copy | Demand wait | Readback copy | Readback wait | Verify | Execute | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` `lru_all` | 7.221 | 13.059 | 9.015 | 146.355 | 285.601 | 733.128 | 433.081 | 1,327.547 | 51.683 | 4,185.998 | 4,214.587 |
| `single` `zero_debt_all` | 10.461 | 16.825 | 7.384 | 8.817 | 103.903 | 326.969 | 403.581 | 1,343.777 | 44.647 | 2,542.535 | 2,579.099 |
| `single` `lru_loads` | 7.140 | 12.326 | 7.805 | 147.702 | 286.472 | 737.645 | 225.160 | 663.622 | 29.277 | 3,183.997 | 3,208.833 |
| `single` `zero_debt_loads` | 11.562 | 14.466 | 5.727 | 8.701 | 103.927 | 328.618 | 96.245 | 322.499 | 12.149 | 1,070.414 | 1,098.894 |
| `mixed` `lru_all` | 7.972 | 38.629 | 24.134 | 491.974 | 958.338 | 2,284.994 | 1,066.501 | 3,091.541 | 133.380 | 11,765.783 | 11,838.802 |
| `mixed` `zero_debt_all` | 14.105 | 71.308 | 24.533 | 213.176 | 669.448 | 1,730.873 | 1,051.910 | 3,155.559 | 127.566 | 9,010.822 | 9,115.892 |
| `mixed` `lru_loads` | 8.032 | 39.218 | 22.257 | 493.541 | 946.659 | 2,302.631 | 743.345 | 2,082.739 | 99.142 | 10,274.790 | 10,346.132 |
| `mixed` `zero_debt_loads` | 14.425 | 69.349 | 22.728 | 222.540 | 785.720 | 1,777.301 | 671.457 | 1,677.110 | 89.389 | 7,231.792 | 7,333.637 |

## All regressions, lifecycle overhead, and caveats

1. **Residual near-parity variance on full-fit `single 256 KiB` cells**: `seed 20001 all` (`1.003549`, `+0.35%`) and `seed 20002 loads` (`1.010261`, `+1.03%`); in the `single 20001 256 KiB` diagnostic cell, `P1S1` `loads` showed `1.1686` (`~7 ms` variance on `46 ms` wall).
2. **Shared-card (`97–99%` GPU util) `loads/all` timing variance**: `single_P1S1` `seed 20001 64 KiB` `lru_loads/lru_all = 1.002332`; `mixed_P1S1` `seed 20001 64 KiB` `lru_loads/lru_all = 1.012982` and `zd_loads/zd_all = 1.137213` (where `loads` and `all` transfer nearly equal bytes: `99.5%` for `LRU`, `91.2%` for `ZD`, under `98%` concurrent host training load).
3. **Native planner per-session setup overhead**: constructing `PersistentPlanner` added `~3.2–4.4 ms` total across 6 cells on `single` (`setup_ns` `7.22 -> 10.46 ms`) and `~6.1–6.4 ms` across 6 cells on `mixed` (`7.97 -> 14.11 ms`) — less than `4%` of the `~79–261 ms` planning savings.
4. **Explicit stream lifecycle overhead (`S1`)**: one-time stream/event creation took `5.925 ms` (`single_P1S1`) and `5.779 ms` (`mixed_P1S1`); `84` explicit close-time drain waits took `1.424 ms` (`~17 µs`/backend) in `single_P1S1` and `1.643 ms` (`~20 µs`/backend) in `mixed_P1S1`, tracked separately from copy fences.
5. **Background occupancy caveats**: `mixed 20001 128` diagnostic arms saw a mid-cell occupancy transition (`P0S1`/`P1S1` quiet vs `P0S0`/`P1S0` shared); `single_P1S1` and `mixed_P1S1` both ran under `97–99%` concurrent training load (not matched to CIM-22's earlier occupancy).

## Receipt hashes and custody

All raw JSON receipts, gate JSONs, `/usr/bin/time -v` logs, and `nvidia-smi` CSVs are retained privately on persistent ext4 storage outside Git.

| Category / Lease | Artifact | Deterministic / Semantic SHA-256 | Raw receipt SHA-256 | Gate SHA-256 |
|---|---|---|---|---|
| CPU parity (`P1S1`) | `cpu_P1S1_micro.json` | *(micro)* | `b4b8a61f48f6826c7e9e872c25503d1266befc6bea47009a2226457607f7c170` | *(dual PASS)* |
| CPU parity (`P1S1`) | `cpu_P1S1_single.json` | `eb1e9ca0...` / `48d23b2c...` | `cbc18f29a73f468e7a806acad868286056ffe496a59a2ff4f6539cf5b95d771f` | *(dual PASS)* |
| CPU parity (`P1S1`) | `cpu_P1S1_mixed.json` | `c97400a4...` / `1234f848...` | `76f1be0cfde8edbf74698f92ce140bf62e2d7c3067a8e85d80ef034b68ba34ed` | *(dual PASS)* |
| CUDA diag (`00442a82`) | `micro_P0S0.json` | *(micro)* | `f3691a5a4ebbf8beb876da3ec5707edaeb86968d89d8942b286cd669abf9e1e3` | `e022e9f1...` (`cim21`: `4230fb2f...`) |
| CUDA diag (`00442a82`) | `micro_P1S1.json` | *(micro)* | `5b4997917bbfdd1c729a972ddd1f736580b844e2ff6cdd74ad719a16035124d6` | `e4ef4ba8...` (`cim21`: `50f66130...`) |
| CUDA diag (`00442a82`) | `diag_single_20001_64_{P0S0,P1S0,P0S1,P1S1}` | `d0db9400...` / `77e72f11...` | `ff9c4bf7...`, `715f1e9b...`, `07e87803...`, `3be1ca06...` | `9a8336bd...`, `aa1f194f...`, `7506c0b8...`, `53fe6c86...` |
| CUDA diag (`00442a82`) | `diag_single_20001_256_{P0S0,P1S0,P0S1,P1S1}` | *(matched CPU ref)* | `2e25302c...`, `c94d4370...`, `9f9a5235...`, `6a0e27da...` | `12e9d951...`, `53caff44...`, `ecf9e5ad...`, `fdd9de43...` |
| CUDA diag (`00442a82`) | `diag_mixed_20001_128_{P0S0,P1S0,P0S1,P1S1}` | *(matched CPU ref)* | `d8692bd4...`, `085cb383...`, `afae34b1...`, `c24569d1...` | `6c309a14...`, `cd2befaa...`, `f647ca42...`, `e499f1ee...` |
| CUDA diag (`00442a82`) | `diag_mixed_20001_256_{P0S0,P1S0,P0S1,P1S1}` | *(matched CPU ref)* | `040dc8ec...`, `05ff4fdf...`, `ac8ea9d2...`, `1ccae958...` | `5b74e311...`, `0a8772d1...`, `c7104b73...`, `a0f1d12e...` |
| CUDA diag (`00442a82`) | `diagnostic_gates_summary.json` | `CIM23_DIAGNOSTIC_GATES_PASS` | `1e2c384788e0beefa18c3c7c09ffac1092663fb583f76d0229c0c5480155a30e` | — |
| CUDA full (`75cc4763`) | `single_P1S1.json` | `eb1e9ca0...` / `48d23b2c...` | `7dcb016289f7812dfee10595efdd69f8be5c1a5e906309ec73d73f13dbe66008` | `dfbe8251...` (`cim21`: `578b6e9b...`) |
| CUDA full (`75cc4763`) | `mixed_P1S1.json` | `c97400a4...` / `1234f848...` | `6cb79d83b2b6bf19aedfff56691f1d118f51e33774d46bffdbac1a4184f14317` | `5f84909c...` (`cim21`: `dba4aa6b...`) |

## Verification, test status, and reproduction

- **Historical checksums**: `CIM21_SHA256SUMS` `4/4 OK`; `CIM22_SHA256SUMS` `4/4 OK`.
- **Targeted suite (`tests/test_cim14..23_*.py`)**: **`68 passed`** in WSL2 (`Python 3.12.3`, `torch 2.13.0+cu129`, `pytest 9.2.0`, `gcc 13.3.0`), including `4 × 729 = 2,916` exhaustive variable-capacity trace pairs, native ticket abort/commit, certified full-fit direct path, declaration rejection, stream lifecycle/poisoning, and verifier negative tests.
- **CPU `P1S1` parity replay**: `micro`, `single`, and `mixed` all passed both `verify_cim23_receipt.py` and unchanged `verify_cuda_receipt.py`.
- **Full `pytest` (WSL2 native ext4, clean CPU venv)**: **`826 passed, 38 skipped, 0 failed`** (`142.43 s`; skips are missing optional `torch`/`autograd`/`hyperon`/`vramorama`).
- **Lint (`ruff check .`, `ruff 0.17.6`)**: **`All checks passed!`**.
- **Reproducibility** (clean WSL2 checkout, authorized `2 GiB` VRAMorama window, persistent private ext4 receipt storage outside Git):

```bash
set -euo pipefail
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM21_SHA256SUMS" "$D/CIM22_SHA256SUMS" "$D/CIM23_SHA256SUMS"
OUT=$(mktemp -d "${HOME}/cim23_private_receipts/repro-XXXXXX")
python -c "import sys; sys.path.insert(0, '$D'); import persistent_planner as pp; pp.build('$OUT/libpersistent_placement.so')"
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
  timeout --kill-after=5s "$((wall+5))s" python "$D/cim23_runtime.py" \
    --arm P1S1 --library "$OUT/libpersistent_placement.so" --device cuda:0 --allow-cuda \
    --cuda-allocator-mib 128 --max-io-mib "$io" --cpu-seconds "$cpu" --wall-seconds "$wall" \
    --regime "$r" --out "$OUT/cuda_P1S1_$r.json"
  python "$D/verify_cim23_receipt.py" "$OUT/cuda_P1S1_$r.json" \
    --regime "$r" --arm P1S1 --device cuda:0 --cpu-ref "$OUT/cpu_$r.json" \
    --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080"
  python "$D/verify_cuda_receipt.py" "$OUT/cuda_P1S1_$r.json" \
    --regime "$r" --device cuda:0 --allocator-mib 128 --max-io-mib "$io" --gpu-name "RTX 5080"
done
```

## Review gate before next step

CIM-23 persistent native planner integration, certified inventory dispatch, and process-owned CUDA stream reuse passed all diagnostic and full-workload gates under unchanged caps. Stop here for review before any real KV allocation, native quantized kernel parity fixture, or checkpoint authorization.
