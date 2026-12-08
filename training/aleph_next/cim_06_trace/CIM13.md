# CIM-13: recoverable residency with transfer reservations

2026-12-07. [CIM-12](https://github.com/MoralityLabAI/DataGoblin/tree/70ab1604c7caaf7a00101d687d73606283a87a2f/training/aleph_next/cim_06_trace). Registration committed at 0fdbf808b31a4f29cf10f5089966a66faf766687 before execution. Engineering scheduler model and tiny actual CPU byte-copy fixture; no trained checkpoint, GPU, paid compute, physical device counter, or protected data used.

## Result

PASS the registered intermittent-lease engineering gate: zero byte-budget and lease violations; 21.001875% mean relative byte savings vs LRU (target >=5%). All six policy arms and 120 paired cells included.

| Policy | Wins/ties/losses vs LRU | Mean saving | Mean saving after final debt | Recovery bytes actually paid | Forced sync count |
|---|---:|---:|---:|---:|---:|
| LRU | 0/120/0 | 0% | 0% | 0 | 0 |
| Time-unrestricted zero-regret | 81/39/0 | 28.9941% | 28.7802% | 0 | 0 |
| Loose lease | 81/39/0 | 28.9941% | 28.7802% | 0 | 0 |
| Tight lease | 67/53/0 | 20.6828% | 20.6765% | 0 | 0 |
| Intermittent lease | 70/50/0 | 21.0019% | 20.9864% | 1549393920 | 43 |
| Immediate preemption | 48/72/0 | 13.8769% | 13.8769% | 0 | 0 |

Final settlement is hypothetical extra recovery, not silently charged in the actual traffic column. Mean savings are equal-cell averages of relative reductions, not byte-weighted or independent population estimates.

| Policy | Lease rejections | Unstable-capacity rejections | Insufficient-service rejections | Reserved ticks summed over boundaries | Consumed ticks | Max reserved ticks |
|---|---:|---:|---:|---:|---:|---:|
| Loose | 0 | 0 | 0 | 293808 | 0 | 276 |
| Tight | 3170 | 0 | 3170 | 2698 | 0 | 8 |
| Intermittent | 3138 | 721 | 2417 | 26657 | 1302 | 64 |
| Immediate preemption | 3675 | 3675 | 0 | 0 | 0 | 0 |

These are candidate rejections following byte-gate approval, rather than counts of failed prediction steps. The intermittent arm had 880 positive-debt reservations and a max debt of 204718080 bytes. Its 43 forced syncs were natural in the synthetic roster. Reserved ticks represent contingency windows across sequential boundaries, not elapsed time or simultaneous outstanding reservations. No measured scheduler overhead or guaranteed physical rate.

Intermittent mean savings versus LRU by regime (resident KV / streamed KV): stationary 18.6389% / 23.6569%; alternating 13.4285% / 18.8153%; burst 18.4696% / 26.3081%; rare return 22.5784% / 26.1192%. Recovery bytes by regime and mode are in the reproducible receipt.

## Transfer contract

At a committed boundary, maintain actual set S, independently updated LRU set R, current weight capacity, and an exclusive recovery lease. Debt D = sum of stored bytes for tensors in R minus S. The plan lists actual-only tensors to discard, missing reference tensors to copy, and final reference order. Immutable backing bytes are assumed available. Preallocated execution scratch is outside the modeled resident weight/KV pool (16 MiB reserved in every arm). Each transfer writes directly into its final storage. A deterministic serial service model charges ceil(size/rate) plus one setup tick per tensor. The lease must guarantee sufficient service and old capacity until completion. One recovery lease at a time is assumed; there is no concurrent arbitration implementation. A positive-debt plan must have stable capacity; a zero-debt plan needs no transfer service. For each proposed state, require cumulative actual bytes + D <= independent LRU bytes and a schedulable plan.

The candidate set and past-only forecast follow the zero-regret CIM-12 arm: the prior guard proposal, actual-state LRU and retain-first. Lease failure rejects a candidate even when its byte budget is valid. If none pass, execute the previously reserved plan before applying the new capacity/KV transition, and then take exactly the independent LRU transition. All paid copies are charged. Given the old invariant A+D <= L and the next reference cost c, the fallback cost is A+D+c <= L+c; new debt and its required ticks are zero. Accepted candidates satisfy both conditions by construction, completing the induction. This is an abstract byte and serial-service theorem under the explicit transfer contract, not an asynchronous preemption or hardware latency bound.

A recovery executor checks the plan's starting order, lease generation, prior capacity and promised service before mutation. For unexpected revocation of a positive-debt lease the executor fails closed. The mathematical guarantee is conditional on a valid lease; it cannot ensure progress or a traffic bound after the hardware violates that lease. An immediate-preemption lease is advertised before the candidate decision and prohibits new positive debt, a different case. Copy failures during execution, hardware allocator fragmentation, DMA registration, simultaneous requests for transfer bandwidth, and live KV migration remain outside this model. No driver or OS bandwidth reservation has been integrated.

## Workload and verification

Self-contained JS source inherits geometry and causal proposal helpers from the pinned CIM-12 source (Git blob 2c3f2a2c407f6a4b501aa07ad0fb2e51b01cfb1c). This is the same repository's prior authored research, not an external code copy. The new generator seeds are public 13001/13002/13003 and calibration 12901/12902. Three disjoint model banks, 531111936 bytes each in idealized INT4 layout with group-64 scales and FP32 norms; compact BF16 KV, fixed depth within session. Four regimes, five resident budgets 256/512/768/1024/1536 MiB including scratch, two KV modes, six arms. The rate of 32 MiB/tick and one setup tick are hypothetical; no real-world duration assigned to a tick. Loose 1024 ticks, tight 8 ticks, unrestricted finite 10^9 ticks (nonbinding on this roster). Intermittent period 7: phase 3 has zero service and unstable capacity; phases 0,1,4 have 8 ticks; remaining phases 64. Immediate preemption always zero service and unstable. This phase assignment is a concrete implementation choice within the preregistered pattern.

720 policy replays, 47040 prediction steps, 23520 candidate checks per adaptive arm, 117600 total candidate checks. All actual+debt, service, capacity, and byte-conservation assertions passed. All six arms audited at every prediction boundary. A full initial V8 execution and independent execution of the fetched final JS source matched check counts, receipt size and every summary metric. The fetched-source full receipt is 332732 ASCII bytes including newline, SHA-256 0f812b1aa7b789ec5b24357692ff819d5c1f014d801993c7f64c19aaa0ea7198. A byte-for-byte comparison of two captured complete receipts was not performed. Standalone Node execution remains unrun.

10152 small finite lease cases against an independent serial tick-count reference, including 6319 feasible executions and 1945 positive-debt revocation tests preserving starting state. One explicit injected fallback in the reachable stationary 256 MiB logical workload copies 204718080 modeled bytes in 63 ticks before the next step. The normal intermittent grid also naturally required paid fallback. The actual CPU Uint8Array fixture copied 40960 bytes over two distinct backing-to-destination copies, checked content equality and nonaliasing, and peaked at 45056 logical resident payload bytes; reserved and consumed service were seven modeled ticks. Injected short-service revocation failed before copying. These are real CPU buffer contents with a synthetic scheduling clock, not device throughput, system RSS, or allocator peak.

CIM13_Bound_DRAFT.lean expresses the abstract induction and lease predicate. Lean and Lake are unavailable in the container; the file is explicitly uncompiled and must not be treated as a checked Lean theorem. It abstracts over the cost/debt calculation, correct physical restore and lease contract; those are not proved from device code.

Local Git cannot resolve github.com, Ruff is unavailable, and repository-wide local testing is blocked. Parent CIM-12 hosted CI run 47820267619 completed successfully; this does not qualify the new JS or Lean. The new hosted CI status is separate. Raw generated runs are not committed under AGENTS.md.

## Replay

```sh
D=training/aleph_next/cim_06_trace
(cd "$D" && sha256sum -c CIM13_SHA256SUMS)
node "$D/transfer_scheduler.mjs" > /tmp/cim13.json
sha256sum /tmp/cim13.json
# Optional: independently qualify the draft with an installed compatible Lean compiler.
lean "$D/CIM13_Bound_DRAFT.lean"
```

## Next gate

Turn the exclusive lease contract into a concrete driver-facing service interface with measured transfer completion and explicit admission, cancellation and capacity-transition ordering. Measure actual DMA granularity, temporary buffers, scheduler planning costs, deadline misses, and recovery bandwidth under competition. Retain the immediate-preemption zero-debt mode if no exclusive service window is available. Compile and audit the Lean draft separately. No native quantized checkpoint, actual device reservation, physical latency, power or energy claim. Verdict: RESERVED_BYTE_MODEL_PASS; CPU_PAYLOAD_FIXTURE_PASS; LEAN_AND_NATIVE_UNQUALIFIED.
