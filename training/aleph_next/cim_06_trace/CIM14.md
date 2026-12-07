# CIM-14: CPU transfer backend and zero-debt admission

2026-12-07. [CIM-13 predecessor](https://github.com/MoralityLabAI/DataGoblin/tree/141d4e6c5375d08984915936daf14b0aa9c9603f/training/aleph_next/cim_06_trace). Registration committed at cd1f6ccfebaec755219a6c4b499bb2ba06f28b1f. Engineering CPU implementation and scaled synthetic payload benchmark. No trained checkpoint, GPU, paid compute, protected inputs or real KV payloads.

## Decision

PASS successful-boundary byte and capacity gate. Guarded actual CPU payload copies: 64,739,820 bytes vs 91,253,394 bytes for LRU across 24 cells, 29.05598% aggregate reduction and 32.05334% equal-cell mean reduction. Wins/ties/losses: 18/6/0. All admitted prediction boundaries preserve zero debt and cumulative transferred bytes <= independently tracked LRU. Latency improvement is unestablished: first-run median paired wall-time ratio 1.15863x LRU, repeat 1.12049x. First run 7/24 faster cells, repeat 10/24. The higher-level Python controller consumes more planning time than the copy savings recover on this fixture.

## Runtime design and invariant

The CPU backend owns immutable bytes in a backing dictionary, resident bytearray destinations, and a separate fixed 4 KiB bypass scratch buffer in the benchmark. Bypass copies are chunked through scratch and verified; resident loads allocate the final buffer and copy into it by the same chunk size. Copy volume counts completed payload assignments, not CPU cache-line traffic, allocator zeroing, verification reads, or memory-bus bytes. Backing and Python metadata live outside the logical resident budget. Peak resident accounting is logical payload, not process RSS. All calls are synchronous and single-owner. No asynchronous hardware cancellation or exclusive bandwidth lease is implemented.

Before executing a transition, independently replay a proposed operation list against the actual generation, starting order, old capacity, declared requests, and expected end state/cost. Drop before contracting the capacity. Reject malformed plans without copying or mutating residency. Cancellation increments the generation and invalidates old plans before execution. If a transfer raises during execution, quarantine the backend, retain completed copy byte counters and prohibit further use. This is fail-stop, not transactional rollback. The bound is claimed only at successful committed prediction boundaries; an interrupted or failed copy can consume bytes without committing. The injected fault is at a chunk boundary, not a measured DMA fault.

The controller knows the current request schedule. It updates a separate list-based LRU reference. The three candidates start from the actual resident set: static protected pins (include the entire new reference set, then fill spare capacity by current and past-eight schedule frequency and size), actual LRU, or exact fallback. Require the candidate's resulting set to cover the new reference set and cumulative actual cost to stay <= reference cost. Among feasible candidates minimize current copied bytes, then prefer more resident bytes and a deterministic name tie-break. No positive recovery debt is admitted. The fallback drops extras, restores old reference order using metadata only, then takes the same capacity transition and demand requests as the reference. Since all reference tensors already reside in actual storage at the previous successful boundary, the fallback costs exactly the reference increment. The invariant follows by induction as in CIM-12/13. No claim about arbitrary mid-step preemption, simultaneous callers, external mutation of backend internals or unmodeled transfer overhead.

## Benchmark contract

The three synthetic banks each have 128 granules and 129,666 bytes (total 388,998 bytes); CIM-13 idealized INT4/FP32 norm sizes divided by 4096 with per-tensor upward rounding. Fixed recurrent depth 1/2/4 per session, prompt length 128/256/512, 4/6/8 predictions per session, three waves; single-bank and three-bank interleaved regimes, public seeds 14001/14002/14003, budgets 64/128/256/384 KiB including scratch. KV reservation uses ceil(2048/4096)=1 byte per logical visit per context position, so its scaled relative footprint is conservative and differs from exact fractional scaling. KV payload is not allocated or copied. Fixed synthetic per-tensor repeating byte patterns are verified against backing bytes; this is not a model inference, tensor math, or trained-weight parity test. 24 cells, 48 policy replays, 728 predictions per arm, 1456 total. Both arms use the same backend, current trace, scratch and modeled KV capacity. LRU also computes the independent reference for parity. Policy order alternates by seed parity, so timings remain exploratory, not randomized hardware benchmarking. Raw runs excluded from Git per AGENTS.md.

### Cell-group results (means over three seeds, first run)

| Regime | Budget KiB | Mean per-cell saving | LRU mean bytes | Guard mean bytes | LRU mean elapsed ms | Guard mean elapsed ms |
|---|---:|---:|---:|---:|---:|---:|
| Single | 64 | 33.5999% | 4217924 | 2929589.3 | 47.067 | 41.441 |
| Single | 128 | 84.1214% | 2347044 | 391287.3 | 35.796 | 32.077 |
| Single | 256 | 0% | 129666 | 129666 | 6.032 | 11.463 |
| Single | 384 | 0% | 129666 | 129666 | 7.027 | 11.176 |
| Mixed | 64 | 11.7170% | 10803840 | 9537934.7 | 121.014 | 120.756 |
| Mixed | 128 | 11.6128% | 6041600 | 5337054 | 85.940 | 103.246 |
| Mixed | 256 | 48.3108% | 4765390 | 2460687.3 | 135.854 | 142.389 |
| Mixed | 384 | 67.0647% | 1982668 | 664055.3 | 97.539 | 154.823 |

First run, sum across all 24 cells per arm (ms, nested counters are not additive):

| Counter | LRU | Guard |
|---|---:|---:|
| Planning (including independent reference) | 943.319 | 1374.204 |
| Preflight | 93.375 | 76.905 |
| Execute total | 561.818 | 393.063 |
| Copy assignments | 21.032 | 14.241 |
| Verification | 303.410 | 222.714 |
| Allocate destination | 24.695 | 10.554 |
| Full replay elapsed | 1608.808 | 1852.112 |

Copy chunks: LRU 91,935; guard 58,437. Guard decisions: protected 494, actual LRU 234, fallback selected 0. Explicit fallback is exercised separately. Guard aggregate elapsed 1.151x LRU on first run, 1.032x on second. Planning dominates in this scaled, Python-heavy fixture. Real copy assignments count bytes and time, but this is not a DRAM bandwidth or accelerator throughput measurement.

### CPU microbenchmark (first run, median over 10 measured repeats after one warm-up)

Standalone contiguous bytearray allocation, memoryview assignment, and full bytes equality check, no tensor execution. Times in microseconds.

| Payload | Allocation | Copy | Verification |
|---|---:|---:|---:|
| 4 KiB | 0.246 | 0.258 | 0.153 |
| 64 KiB | 1.129 | 2.141 | 1.541 |
| 1 MiB | 35.252 | 45.629 | 38.115 |
| 8 MiB | 343.836 | 814.385 | 653.278 |

The microbenchmark uses one contiguous copy, whereas the runtime chunks loads and bypasses. Timing numbers are host-specific, unpinned, and affected by CPU caches, memory allocation, instrumentation and competing load. No extrapolation to the RTX 5080 or CiM.

## Verification

Python 3.13.5, pytest 9.0.2, x86_64 CPU. Seven targeted tests passed twice (0.18 s and 0.23 s), including 729 exhaustive three-request/three-capacity words, reference parity and bound checks at all 2,187 successful boundaries per arm, cancellation and stale generation, malformed receipt and backing/capacity rejection, partial-copy quarantine (2 bytes recorded before injected failure), bypass payload and scratch accounting, zero-cost metadata restoration with contraction, and causal prefix invariance. Compileall passed. Independent repeat preserved the deterministic receipt digest: e747e93da4f18c122230d2e18a4bc7264015d69a5038c2b9bc1d2b0fc143aa17 (canonical JSON of every workload row, excluding timing fields; microbenchmark timings excluded). Full first receipt SHA-256 724eb735f2adbd3b8bb60cda4cb34d4ee31c55d961fce147d7b67ba929317539; second receipt 3fa3c9834e329b0ac290dae4e5445fc0e0170d99dc8281373cdceebf5738e361. Full receipts intentionally differ in timings. First execution 5.05 s, peak RSS 123132 KiB, exit 0; repeat 7.32 s, peak RSS 123060 KiB, exit 0. These process measurements include setup, microbenchmarks and writing the receipt. Source and test Git blob identities match the locally executed files.

Local full-checkout testing blocked by Git DNS (Could not resolve host: github.com). Local Ruff unavailable (No module named ruff). Parent CIM-13 CI [47828124226](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47828124226) completed successfully. New hosted CI is separate. Lean remains unqualified; no new Lean result.

## Reproduce from repository root

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM14_SHA256SUMS"
python -m pytest -q tests/test_cim14_native_transfer.py
python "$D/native_transfer.py" --out /tmp/cim14-new.json
python -c 'import json; print(json.load(open("/tmp/cim14-new.json"))["deterministic_sha256"])'
```

## Next gate

Move the placement decision to a compiled controller or precompute the reference-constrained candidate templates; retain identical bytes and end-state checks. Compare full candidate planning against a cheap cached planner with matched copy and verification settings. Qualify a local CUDA adapter only on an authorized GPU under explicit process/VRAM/time limits: actual pinned host buffers, device-resident destination storage, event-completed copy accounting, failure quarantine, and synchronized CUDA event timing; compare copy-only and end-to-end overhead. Start with public synthetic payloads and a small GPU fixture, then a SHA-locked checkpoint only with operator authorization. No real KV payload, trained inference, physical counters, energy or speedup claim. Verdict CPU_PAYLOAD_AND_BYTE_BOUND_PASS, CONTROLLER_LATENCY_NOT_IMPROVED, GPU_UNQUALIFIED.
