# AFG-05 (online + cost-aware) and AFG-06 (compact-state MTP heads) on the 10M checkpoint

Native 10M checkpoint (`999,352,320` parameters, 14 physical blocks, 24 visits,
SHA-256 `2e40e32d…a8`), FP32, TF32 off, RTX 5080 Laptop GPU under `vramorama`
and `afg03_watchdog.py`. Panel: the identical AFG-04 open split (32 train, 16 CAL,
24 development rows from 36 open documents); the 24 sealed test rows were never
read. Both runs passed AFG-01 FP32 cache qualification, zero greedy mismatches
across every rollout (528 rollouts in AFG-05 online, 72 in AFG-06), target weights
`1cb2f0fa…` unchanged, and weight-free receipt audits (`--audit-report`) passed.

The 10M checkpoint failed AFG-07 (held-out CE `9.72` nats/token, single-token
looping), so these are engineering baselines rather than language drafting.

## Host-contention caveat (timing vs exact work)

Both 10M runs overlapped with CPU-heavy background jobs on the same host (including
a 6.3 GB `llama-server` and concurrent test suites), which depressed `serial`
throughput (`3.41 tok/s` in AFG-06; `8.65 tok/s` at the start of AFG-05 before
contention cleared midway through the development loop around `d8` repeat 3).
Consequently, **raw speedups relative to `serial` in these two 10M cells are
inflated by host-CPU scheduling contention** and must be read alongside the
exact, timing-invariant work counts (`tok/vcall`, `accepted/drafted`, arm choices)
and isolated head-call microbenchmarks. For uncontended RTX 5080 wall timings,
see the [100M AFG-08 report](../afg08_100m_5080_20261129/REPORT.md).

## AFG-05 online router, cost-aware objective, and joint mixture (10M)

Elapsed `2,303.6 s` (9 thermal cools totaling `384.4 s`, peak `4.46 GiB`
dedicated VRAM, `0` watchdog violations; 4 earlier attempts were killed during
checkpoint load by the external `min_available_bytes` host-RAM floor while
concurrent host processes held available RAM near `3.5–4.9 GiB`).

### Routed decoding vs controls (exact work & measured speed)

| policy | k | tok/vcall (exact) | accepted / drafted (exact) | median tok/s [3 repeats] | raw speedup [95% CI]* |
|---|---:|---:|---:|---:|---:|
| `serial` | 0 | 1.000 | – | 8.65 [8.5, 8.6, 9.8] | 1.000 |
| `repeat` (CAL-best fixed) | 4 | 2.704 | 0.612 | 21.14 [23.4, 19.3, 21.1] | 2.446 [2.231, 2.525] |
| **`routed`** (AFG-04 offline router) | dyn | **2.909** | **0.676** | 28.97 [29.0, 28.7, 39.2] | 3.350 [3.211, 3.837] |
| `joint_routed` (`d2/d6/d14` mixture) | 4 | 1.627 | 0.215 | 17.57 [17.6, 14.5, 18.3] | 2.032 [1.629, 2.214] |

*\*Raw speedups reflect host-contention clearing mid-cell (see caveat above).*

- **Online router arm selection**: `routed` selected `repeat@4` on `48` rounds and
  `d2:identity:lr0.001@4` on `18` rounds (primarily round 1, before repetition has
  a period to copy). That exact dynamic switch raised tokens per verifier call
  from `2.704` (`repeat`) to **`2.909`** (`routed`), confirming the offline
  router's round-1 strategy in live exact decoding.
- **Joint soft-depth mixture (`d2, d6, d14`, `lam_ce = 0.1`)**: converged cleanly
  (final mixture probabilities `[0.370, 0.329, 0.301]`, CAL held-out acceptance
  `d2: 1.500`, `d6: 1.500`, `d14: 2.250`) and dynamically dispatched across all
  three depths online (`d6: 76`, `d14: 35`, `d2: 7`).

### Cost-aware post-training objective (`lam in {0, 0.1, 1}`) vs AFG-04 CE

Final held-out CAL mean accepted prefix (`k = 4`, 64 updates, matched `Random(438)`
draws and per-depth cell A learning rates):

| depth | lr | AFG-04 CE | `lam=0` | `lam=0.1` | `lam=1` | selected | dev `tok/vcall` (CA vs CE, k=1) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 2 | 1e-3 | 1.500 | 1.500 | 1.500 | 1.500 | `lam=0` | 1.171 vs 1.171 |
| 4 | 3e-4 | 1.500 | 1.500 | 1.500 | 1.500 | `lam=0` | 1.171 vs 1.171 |
| 6 | 3e-4 | 1.500 | 1.500 | 1.500 | 1.500 | `lam=0` | 1.171 vs 1.178 |
| 8 | 1e-4 | 1.500 | **1.512** | **1.512** | 1.488 | `lam=0` | 1.362 vs 1.343 |
| 12 | 1e-4 | 1.500 | 1.425 | 1.488 | 1.500 | `lam=1` | 1.391 vs 1.401 |
| 14 | 1e-4 | 2.250 | 1.875 | 2.138 | 2.250 | `lam=1` | 1.488 vs 1.488 |

On the collapsed 10M target, pure survival loss (`lam = 0`) matched CE at shallow
depths (`d2..d8`, edging CE at `d8`: `1.512 vs 1.500`), while deep schedules
(`d12, d14`) required `lam = 1` CE regularization to match CE acceptance.

## AFG-06 compact-state MTP heads (10M, `[10, 20]`, `r = 64`)

Elapsed `718.1 s` (1 thermal cool of `48.1 s`, peak `4.62 GiB` dedicated VRAM,
`0` watchdog violations).

- **Isolated head-call cost (zero draft block visits)**: `1.215 ms` (`k=1`),
  `1.325 ms` (`k=2`), `1.579 ms` (`k=4`) — ~2.8% of an uncontended 10M verifier
  call (`57 ms`), vs 69% for a 14-visit drafter.
- **CAL fits (256 steps, batch 32)**: `lr=1e-4` `2.300/4` (`CE=4.341`),
  `lr=3e-4` **`2.312/4`** (`CE=4.300`, selected; head top-1 `[0.588, 0.575, 0.588, 0.588]`),
  `lr=1e-3` `2.312/4` (`CE=4.682`).
- **Development work (exact)**: `serial` `1.000`, `mtp:lr0.0003` (`k=1`) `1.391`
  (`8.67 tok/s`, raw `2.546x [1.729, 2.645]` against contended `serial = 3.41 tok/s`),
  `repeat` (`k=4`, CAL-selected) `2.704` (`15.32 tok/s`, raw `4.498x [3.668, 4.905]`).

## Files

`afg05_online/`, `afg06_p12_r64/`: redacted `report.json` (qualification prompt
token IDs hashed), `progress.json`, `development_rollouts.jsonl` (exact bound
digests), `watchdog.jsonl`, and scrubbed `watchdog_summary.json`. Local panel,
sealed test split, weights, adapters, and MTP head checkpoints remain local.
