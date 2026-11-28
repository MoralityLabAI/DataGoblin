# AFG-08 scaling campaign on the 100M checkpoint (RTX 5080, FP32)

Complete registered AFG-08 campaign (`AFG-07`, `AFG-04` cells A & B, `AFG-05`
offline + online + cost-aware + joint mixture, and a 4-arm `AFG-06` compact-state
MTP sweep) on the finished Stage-1 100M Direct-A checkpoint (`999,352,320`
parameters, 14 physical blocks, 24 visits, step 383, `3,997,421,432` bytes,
SHA-256 `1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991`,
DataGoblin PR #122 `4c03b73`).

All runs used FP32 (TF32 off) on the RTX 5080 Laptop GPU under a renewed
`vramorama` lease and `afg03_watchdog.py` on the identical AFG-04 open split
(32 train, 16 CAL, 24 development rows from 36 open documents; the 24 sealed test
rows were never read). Every run passed strict native loading, AFG-01 FP32 cache
qualification, weight-free `--audit` / `--audit-report`, and **zero greedy
mismatches** across all audited development rollouts. Unlike the earlier 10M
cell B / AFG-05 / AFG-06 runs, **all 100M timing cells ran uncontended**
(`11.5–16.3 GiB` free host RAM, consistent `serial` `23.0–29.4 tok/s`, zero
watchdog violations).

## Executive findings (10M -> 100M)

1. **AFG-07 language qualification improves sharply but still fails 2/5 gates**:
   100M eliminates single-token looping (`adjacent_repeat_rate` `1.000 -> 0.200`,
   24/24 unique continuations, `next_token_js` `0.118 -> 0.495`) and cuts
   open-panel held-out CE by `3.06 nats` (`9.72 -> 6.66`), yet fails
   `heldout_ce_nats <= 5.0` (`6.663`) and `distinct_2 >= 0.3` (`0.224`). Per
   AFG-07/AFG-08, 100M results remain engineering scaling evidence rather than
   qualified language drafting.
2. **Suffix repetition collapses once looping ends**: from `2.18x` (`2.704 tok/vcall`)
   at 10M down to `1.046–1.074x` (`1.110 tok/vcall`) at 100M.
3. **Block-re-running drafters (AFG-04) never beat serial on 100M**: every
   fixed-depth schedule (`d2..d14`, all LRs, all 4 initializations) runs at
   `0.651–0.956x` serial (`1.091–1.193 tok/vcall`); `serial` is CAL-selected in
   both Cell A and Cell B.
4. **Zero-visit compact-state MTP heads (AFG-06) are the clear architectural
   winner on 100M**: costing only `0.91–1.08 ms`/call (~2.5% of a verifier call,
   zero draft block visits), MTP heads are **CAL-selected over both serial and
   repetition in all four arms**, reaching `1.239–1.247 tok/vcall` (exceeding
   every AFG-04/AFG-05 block drafter and repetition). **`coda [23] r=64` achieves
   `1.107x [1.037, 1.187]`** over serial (`25.45` vs `23.00 tok/s`), with 95% CI
   strictly above `1.0`.
5. **AFG-05 cost-aware training improves CAL acceptance at 4/6 depths** on 100M
   (`d6, d8, d12, d14`), lifting `d12` decoded throughput from `0.716x` (CE) to
   `0.802x` (`1.193` vs `1.129 tok/vcall`), while the online router collapses onto
   `repeat@4` (`1.022x [0.942, 1.110]`, `1.157 tok/vcall`).

## 1. AFG-07 language qualification (10M vs 100M)

Standalone `afg07_quality.py` (`414.0 s`) and `afg04` Cell B (`--quality`) agreed
bit-for-bit on every metric.

| measure | 10M [95% CI] | 100M [95% CI] | gate | 100M pass |
|---|---:|---:|---:|:---:|
| held-out CE (nats/token) | 9.72 [9.36, 10.09] | **6.663** [6.021, 7.259] | <= 5.0 | no |
| adjacent repeat rate | 1.000 [1.000, 1.000] | **0.200** [0.066, 0.367] | <= 0.5 | **yes** |
| distinct-2 | 0.011 [0.006, 0.014] | **0.224** [0.113, 0.228] | >= 0.3 | no |
| identical continuation pairs | 0.159 [0.126, 0.287] | **0.000** [0.015, 0.078]* | <= 0.2 | **yes** |
| next-token JS (nats) | 0.118 [0.085, 0.135] | **0.495** [0.432, 0.543] | >= 0.1 | **yes** |
| repeated 4-gram rate / longest run | – | 0.572 / 31 | reported | – |
| **qualified (all 5 gates)** | **no (2/5)** | **no (3/5)** | 5/5 | **no** |

*\*Cluster bootstrap resamples documents with replacement, producing non-zero duplicate pairs in resamples even when the point estimate is `0.000` (24/24 unique continuations).*

## 2. AFG-04 on 100M: depth x learning rate (Cell A) and initialization (Cell B)

Uncontended synchronized per-call medians (Cell A):
- Verifier width `1 / 2 / 3 / 5`: `29.8 / 30.1 / 32.1 / 32.6 ms` (Cell B: `28.4–30.6 ms`).
- Cache crop: `0.67 ms`.
- Draft call at `2 / 4 / 6 / 8 / 12 / 14` visits (`k=1..4`): `3.6–4.0 / 6.6–7.4 / 8.7–9.7 / 11.6–12.9 / 17.4–17.8 / 19.9–20.2 ms`.
- Break-even accepted tokens (`draft / verify`): `0.12` (2 visits) up to `0.68` (14 visits).

### Cell A (`949.5 s`, uncontended `serial = 29.02 tok/s`, CAL-selected: `serial`)

CAL mean accepted prefix (`k = 4`, 64 updates) and development decoding (every
drafter and `repeat` picked `k = 1` on CAL):

| policy | CAL acc (untr / sel) | sel LR | dev tok/s | speedup [95% CI] | tok/vcall |
|---|---:|---:|---:|---:|---:|
| `serial` | – | – | 29.02 | 1.000 | 1.000 |
| `repeat` (`k=1`) | – | – | 30.85 | **1.063 [1.004, 1.115]** | 1.110 |
| `d2` untr / trained | 0.062 / 0.100 | 1e-3 | 27.51 / 27.74 | 0.948 [0.899, 0.973] / 0.956 [0.912, 0.986] | 1.097 / 1.103 |
| `d4` untr / trained | 0.087 / 0.250 | 3e-4 | 25.72 / 26.48 | 0.886 [0.848, 0.914] / 0.913 [0.870, 0.948] | 1.091 / 1.129 |
| `d6` untr / trained | 0.075 / 0.463 | 1e-3 | 24.75 / 26.12 | 0.853 [0.819, 0.884] / 0.900 [0.858, 0.936] | 1.129 / **1.193** |
| `d8` untr / trained | 0.113 / 0.450 | 1e-3 | 23.52 / 24.26 | 0.810 [0.771, 0.844] / 0.836 [0.796, 0.864] | 1.143 / 1.171 |
| `d12` untr / trained | 0.287 / 0.463 | 1e-3 | 21.36 / 20.97 | 0.736 [0.704, 0.757] / 0.723 [0.691, 0.746] | 1.150 / 1.129 |
| `d14` untr / trained | 0.300 / 0.388 | 1e-3 | 20.36 / 19.90 | 0.701 [0.672, 0.726] / 0.686 [0.655, 0.708] | 1.150 / 1.123 |

Unlike 10M, training on 100M improves decoded acceptance over untrained controls
at `d2..d8` (peaking at `d6`: `1.129 -> 1.193 tok/vcall`), but still falls far
short of repaying draft block visits (`0.900x` at `d6`, `0.686x` at `d14`).

### Cell B (`805.4 s`, uncontended `serial = 29.42 tok/s`, CAL-selected: `serial`)

CAL mean accepted prefix by initialization (`k = 4`, Cell A learning rates):

| depth | identity | random | SVD | BPD-guided |
|---:|---:|---:|---:|---:|
| 2 | 0.100 | 0.100 | 0.100 | 0.100 |
| 4 | 0.250 | 0.312 | 0.263 | **0.338** |
| 6 | 0.463 | **0.550** | 0.475 | 0.463 |
| 8 | 0.450 | **0.562** | 0.463 | 0.438 |
| 12 | 0.463 | 0.450 | 0.475 | **0.500** |
| 14 | 0.388 | 0.362 | 0.375 | **0.400** |

BPD-guided starts beat identity on CAL at `d4, d12, d14` while random starts lead
at `d6, d8`. Decoded on development (uncontended), all `d2` starts land at
`0.910–0.946x` (`1.103 tok/vcall`) and all `d14` starts land at `0.651–0.698x`
(`1.123–1.157 tok/vcall`, vs `d14:untrained` `0.694x`, `1.150 tok/vcall`).

## 3. AFG-05 on 100M: offline router, online router, cost-aware & joint mixture

Offline (`selected_l2 = 0.1`): `dev_router = 0.0391 tok/ms [0.0322, 0.0498]`
(`1.164x [0.959, 1.484]` over `serial = 0.0336`; oracle `0.0515`), selecting
`repeat@4` on all 120 dev cuts (`1.000x` vs best fixed arm `repeat@4`).

Online (`817.9 s`, 0 thermal waits, uncontended `serial = 27.22 tok/s [27.0, 27.2, 27.6]`):
- `repeat` (`k=1`): **`29.23 tok/s` (`1.074x [1.013, 1.133]`)**, `1.110 tok/vcall`.
- `routed` (`repeat@4` on all 166 rounds): `27.81 tok/s` (`1.022x [0.942, 1.110]`),
  `1.157 tok/vcall` (`routed_over_cal_best_fixed` vs `serial`: `1.011x [0.942, 1.110]`).
  Choosing `k=4` emits slightly more tokens/call than `k=1` (`1.157` vs `1.110`)
  but loses ~1.4 tok/s to wider verification (`32.6` vs `30.1 ms`).
- `joint_routed` (`d2/d6/d14` joint soft-depth mixture, `lam_ce = 0.1`): shifted
  probability onto the cheapest depth (`d2: 127`, `d6: 26`, `d14: 16` rounds;
  final probs `[0.498, 0.311, 0.191]`) and lifted `d14` CAL acceptance to `0.500`
  (vs `0.388` CE), decoding at `23.61 tok/s` (`0.867x [0.836, 0.913]`, `1.136 tok/vcall`).
- **Cost-aware fits (`lam in {0, 0.1, 1}`) vs CE**: beat CE on CAL at 4 of 6
  depths (`d6`: `0.500 vs 0.463` at `lam=1`; `d8`: `0.525 vs 0.450` at `lam=0`;
  `d12`: `0.537 vs 0.463` at `lam=0.1`; `d14`: `0.412 vs 0.388` at `lam=0`). On
  development decoding (`k=1`), `d12:cost_aware:lam0.1` rose from `1.129 -> 1.193 tok/vcall`
  (`0.716x -> 0.802x`), and `d2:cost_aware:lam0` reached `1.001x [0.968, 1.048]`
  (`27.24 tok/s`).

## 4. AFG-06 on 100M: compact-state parallel MTP heads (4 registered arms)

All four arms ran uncontended (`201–282 s` each, `0` watchdog violations), with
zero draft block visits (`0.91–1.08 ms` head call). **MTP heads were CAL-selected
over both `serial` and `repeat` in all four arms** (every arm selected `k = 1`):

| arm (visits, rank) | sel LR | head call `k=1..4` (ms) | CAL acc (`k=4`) | `serial` tok/s | `repeat` speedup [CI] | **MTP speedup [95% CI]** | **MTP tok/vcall** |
|---|---:|---|---:|---:|---:|---:|---:|
| **`coda [23]`, `r=64`** | 1e-4 | 0.97 / 0.96 / 1.00 | **0.575** | 23.00 | 1.026 [0.978, 1.116] | **1.107 [1.037, 1.187]** | **1.239** |
| **`pass 2 [20]`, `r=64`** | 1e-4 | 1.08 / 1.01 / 1.08 | **0.575** | 23.06 | 1.102 [1.004, 1.162] | **1.085 [0.994, 1.135]** | **1.247** |
| `pass 1+2 [10, 20]`, `r=64` | 1e-4 | 0.91 / 0.97 / 1.06 | 0.525 | 23.00 | 1.079 [1.013, 1.180] | 1.027 [0.981, 1.127] | 1.239 |
| `pass 1+2 [10, 20]`, `r=16` | 1e-3 | 1.03 / 0.92 / 1.02 | 0.550* | 24.38 | 1.049 [0.984, 1.122] | 1.028 [0.979, 1.127] | **1.247** |

*\*Best CAL acceptance at `r=16` achieved `1.247 tok/vcall` on development, matching `r=64`.*

Every compact-state MTP arm achieves `1.239–1.247 tok/vcall` (head-1 top-1
`0.312–0.350` on CAL) with ~1 ms draft latency — decisively outperforming every
block-re-running drafter (`<= 1.193 tok/vcall`, `3.6–20.2 ms` draft latency). Under
AFG-09's proposed advancement gate (`lo95 > 1.05` vs serial and `> 1.0` vs repeat
on a qualified checkpoint), `coda [23] r=64` reaches `lo95 = 1.037` vs serial on
this not-yet-qualified 100M checkpoint, setting up the clear 250M+/500M+ test.

## 5. Failed attempts & resource accounting

- Before host memory contention cleared (`04:20–04:44` local, while another job's
  6.3 GB `llama-server` held available RAM at `3.2–5.7 GiB`), `afg07_100m` hit
  `min_available_bytes` during the 4 GB safetensors mmap load on 10 attempts (8 at
  the `1.0 GiB` floor, 2 at `0.5 GiB` floor; our runner peaked at `3.9–5.3 GiB`
  RSS). All 10 failed attempts are recorded in `campaign_queue_state.redacted.json`.
  `afg07_100m` succeeded cleanly on attempt 3 of lease `88eb6d23` (`414 s`, `0`
  violations), and once host RAM freed to `11.5–16.3 GiB`, every subsequent 100M
  step (`afg06` x4, `afg04` cells A & B, `afg05` offline & online) succeeded on
  Attempt 1 with zero watchdog violations.
- Peak GPU dedicated memory: `6.00 GiB` (Cell B with SVD cache), `4.46–4.64 GiB`
  all other cells; peak GPU shared memory `845 MiB` (<= 1 GiB cap); peak temp
  `82 C` (<= 95 C cap).
- The sealed AFG-04 test split (`24` rows, `12` documents) remains sealed and
  untouched pending later checkpoints (`250M, 500M, 1B`).
