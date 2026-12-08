# CIM-10: causal adaptive placement under session and context shifts

2026-12-07. Deterministic CPU accounting experiment. Extends [CIM-09](https://github.com/MoralityLabAI/DataGoblin/blob/957d9554f5562b838b0639a344c2619e3cfc72b7/training/aleph_next/cim_06_trace/CIM09.md). No native model weights, hardware measurements, training, sealed evaluations or paid compute.

## Workload and policies

All policies replay identical immutable whole-tensor schedules using the CIM-08 INT4 matrix + group-64 scale / FP32 norm storage assumptions. Compact KV is hypothetical BF16, 2048 bytes per position per logical visit. Sessions choose one, two or four shared core passes (14, 24 or 44 logical block visits), fixed within each session: changing depth within a sequence would require a separate KV backfill protocol. Each session has a separate KV allocation, even when model weights are shared. Final decode frees that session's allocation. The synthetic stationary workload uses one depth-two session, prompt 256, 32 generated tokens. Interleaved and mixed workloads run three waves of two round-robin sessions, with prompts chosen from 128/512/1024 and decode lengths 8/12/16. Interleaved shares one physical weight bank. Mixed uses bank A in wave one, bank B in wave two, and both banks in wave three. Banks have identical geometry but distinct addresses. Requests retain prior session KV until completion.

Two KV modes: reserve all currently live KV bytes, or stream all compact reads and append writes. Current available weight capacity is total resident budget minus current live KV for the first mode. No mixed KV allocation or live-KV migration in this experiment. All weight misses, including first reads and repeated loads after discard, are charged at their tensor byte size. Discarded immutable weights have no writeback; record discarded bytes separately rather than counting a nonexistent write. No prefetch. Oversize weights bypass with a charged miss. No activation scratch, bandwidth, latency, asynchronous copies, contention, or physical power model.

Policies:
- LRU: capacity shrink evicts oldest; admit on demand.
- Frozen: greedy packing by request-frequency score, fixed counts from two separate synthetic calibration seeds (7,19) for each workload regime, repack against current capacity.
- Current: same packing using only the current request schedule.
- Rolling: count current schedule plus previous eight completed predictions.
- Sticky: rolling with a two-request score bonus for currently resident candidates.
- Hindsight: full-trace frequencies as an explicitly noncausal descriptive comparator, not a full dynamic optimum.

Each greedy pack sorts by score, descending byte size, then identity. It removes unselected resident tensors at the prediction boundary and loads selected tensors only on demand. Rolling and sticky do not read future schedules. The request schedule of the current prediction and current KV reservation are known. The regime-specific calibration baselines have prior knowledge of the regime.

Development roster: three evaluation seeds 101,202,303, three regimes, five budgets 256/384/512/768/1024 MiB, two KV modes, six policies. Ninety matched cells, 540 policy replays, 31,200 scored prediction steps including repeated capacity/policy conditions. The stationary seed traces are identical, so neither 90 cells nor 31,200 steps constitute independent statistical samples. No population inference or scientific confirmation.

## Results

Per-cell relative saving = 1 - policy external bytes / LRU external bytes, averaged with equal cell weights. Positive values mean less traffic. All configured arms included.

| Policy | Win/tie/loss vs LRU | Mean saving all cells | Mixed/resident mean | Mixed/stream mean |
|---|---:|---:|---:|---:|
| Frozen | 49/33/8 | 24.386% | 24.223% | -11.220% |
| Current | 45/33/12 | 15.556% | 25.735% | -65.907% |
| Rolling | 55/30/5 | 34.006% | 49.898% | 19.869% |
| Sticky | 56/30/4 | 34.539% | 51.554% | 21.444% |
| Hindsight | 51/33/6 | 25.195% | 27.076% | -9.447% |

Rolling and sticky each beat LRU at all 15 mixed/resident cells. Sticky versus rolling: 22 wins, 51 ties, 17 losses. Rolling versus frozen: 31 wins, 47 ties, 12 losses. Sticky versus frozen: 36 wins, 48 ties, 6 losses. Retention bonus has a modest mean incremental benefit and is not a universal improvement. Worst sticky regression: mixed seed 101, budget 512 MiB, streamed KV, 16,025,845,760 bytes vs LRU 11,669,905,408 (+37.33%). Current-only worst: mixed seed 303, budget 1024 MiB, streamed KV, 20,093,104,128 vs 3,097,522,176 (+548.68%). Keep these negative outcomes; do not promote the allocator. The fixed hindsight ranking is not an optimum over adaptive allocations.

Mixed model / fully resident KV, mean GB over the three seeds (decimal GB):

| Budget MiB | LRU | Frozen | Current | Rolling | Sticky | Hindsight |
|---:|---:|---:|---:|---:|---:|---:|
|256|70.968|55.417|43.803|44.255|44.212|53.982|
|384|55.990|42.365|26.207|27.461|27.365|42.844|
|512|38.711|31.049|15.768|16.743|16.326|31.728|
|768|12.525|15.135|13.809|8.669|7.886|12.267|
|1024|12.374|1.948|13.809|2.545|2.361|2.787|

Peak live KV across the synthetic roster: 100.1171875 MiB. At 1024 MiB in mixed/resident, the frozen policy outperforms sticky on mean traffic. At tight budgets, current-only sometimes wins, but can discard a competing model's useful weights even if the next step will need them.

## Verification

Python 3.13.5. 567 exhaustive four-request words/capacity cases checked against an independent exact finite subset oracle; all six policy costs lower-bounded, capacity verified, and the five causal policies checked for prefix invariance. Four additional schedule/workload invariance checks (571 cases total). Local pytest for CIM-08/09/10: nine passed in 0.24 s; compileall passed. Explicit capacity-shrink regression checks reload/discard accounting and streamed KV cost. Prior CIM-06/07 fixture tests were not rerun in this step. No native checkpoint or energy measurement.

First sweep completed; then before locking final results the implementation was corrected to preserve selected pins before trimming capacity, report peak occupancy including the start of each request, validate positive depth, and use starred list construction. The original exploratory receipt remains local (SHA-256 fe74bcfddd6c422dbe77cc99a063b4af8c9ccb1e717627cad0d1c69b8eba875a). This correction changes some numeric outcomes; the final source is authoritative. Final sweep 5.42 s, peak RSS 102172 KiB, independent replay 5.74 s / 102048 KiB. Byte-identical final receipt 82151 bytes, SHA-256 9e6c67c45175264c1fdd7ed2181c85432cd3566c6cf99b02ef45ab6a897346dd. Raw generated runs remain outside Git per AGENTS.md; the deterministic source reproduces all cell/policy summaries, including cold loads, reloads, discards, KV traffic and peak residency. No claim that controller planning compute overhead is negligible; simulator runtime is not device performance.

Prior hosted CI [run 47801980503](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47801980503) passed 809 pytest tests with 20 skips, then failed Ruff on SIM102 in placement.py. This branch fixes that single nested-if finding; historical manifests remain pinned to their original commits. Local Ruff and full checkout remain unavailable. New hosted CI needs separate verification. New source and tests are locked in CIM10_SHA256SUMS.

## Reproduce

From repository root:

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM10_SHA256SUMS"
python -m pytest -q tests/test_cim08_residency.py tests/test_cim09_placement.py tests/test_cim10_adaptive_placement.py
python "$D/adaptive_placement.py" --out /tmp/cim10.json
sha256sum /tmp/cim10.json
```

## Next gate

A causal controller should explicitly compare the cost of retaining, switching, or bypassing a weight plan, against LRU and frozen placement. A shadow simulator can score alternative policies on past requests, but their hypothetical cache states cannot be adopted for free. Start with the observed worst mixed/stream regression as exposed diagnostic only; register fresh schedules for testing and charge actual reloading and controller overhead. Include variable request bursts, more than two banks, and fixed versus rolling frequency. No per-token depth changes without KV backfill accounting. Before native quantized or CiM evaluation, qualify actual model formats, temporary scratch, counters and a local checkpoint, and measure end-to-end latency and power separately. Current synthetic workload and idealized precision, capacity, demand-only bypass and KV modes were chosen for engineering exploration. Verdict: SYNTHETIC_DEVELOPMENT_ONLY.
