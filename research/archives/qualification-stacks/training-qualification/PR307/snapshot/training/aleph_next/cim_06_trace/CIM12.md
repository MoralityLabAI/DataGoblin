# CIM-12: recoverable cumulative byte regret

2026-12-07. [CIM-11 predecessor](https://github.com/MoralityLabAI/DataGoblin/tree/55575405ef995be32b6baaf2392a0ac49da82a6e/training/aleph_next/cim_06_trace). Registration committed before execution at 83553fde7fa82f5991fdd3e58e53d8c24871a77f. Engineering development only. No native checkpoint, training, protected data, hardware measurement, GPU or paid compute.

## Theorem (mathematical induction, not a Lean proof)

Let A and L be cumulative integer-byte traffic of the actual policy and an independently maintained LRU reference at a prediction boundary. Both see the same ordered demand trace and capacity changes. Let S and R be the actual and reference immutable weight sets, including LRU order metadata. Define recovery debt D(S,R) as sum of byte sizes of tensors in R absent from S. Assume each state fits the current weight capacity, discard is free, shared immutable tensors can be retained without data transfer, and fetching each missing tensor costs its full byte size. The runtime may synchronize before the next capacity transition, including the next KV reservation, under the old capacity. Restoring reference order costs metadata operations only. No reference state may be adopted without the corresponding transfer.

For integer percent p >= 0 and additive B >= 0, define H(L)=floor((100+p)*L/100)+B. Initially A=L=D=0. At the next boundary, compute the reference transition and cost increment dL, including any common streamed KV cost. A candidate transition is admissible exactly when A + its measured-model cost + its resulting debt <= H(L+dL). Execute only one such transition. If there is no admissible candidate, discard actual extras and fetch each missing old reference tensor, costing D_old; both old sets fit, and after discarding extras the restore never exceeds the old reference footprint. Reorder metadata to match old R, then execute the identical reference capacity change and demand step. Actual incremental cost is D_old+dL and new debt is zero. The induction hypothesis A+D_old <= H(L) yields A_new <= H(L)+dL <= H(L+dL), since dL is nonnegative integer and p>=0. Thus every boundary satisfies A+D <= H(L), even for an inaccurate past-only forecast. This includes the option to pay final recovery debt, which is reported as a hypothetical settlement and is not silently incurred at termination.

At p=B=0 this guarantees cumulative byte traffic no greater than LRU at every prediction boundary, including potential synchronization. It is not a guarantee for individual substeps, physical latency, bandwidth peaks, scheduler compute, wall power, arbitrary asynchronous preemption or capacity changes that cannot permit prior-boundary synchronization. The bound is conditional on this model and runtime contract. Positive B permits additive overhead and does not guarantee a fixed relative percentage.

## Development experiment

Three disjoint weight banks, each 531,111,936 idealized bytes in 128 immutable whole-tensor granules (INT4 matrices with two-byte group-64 scales, FP32 norms). Compact BF16 KV uses 2048 bytes per logical visit per position. Depth fixed for a session; no mid-sequence backfill. Four generator regimes, public development seeds 12001/12002/12003, calibration seeds 11901/11902, budgets 256/512/768/1024/1536 MiB, full resident or fully streamed KV. 120 paired cells from 12 constructed traces. Stationary means bank identity remains constant; session depth and length may change. No claim of independent statistical samples.

The bounded controller ranks the prior guard proposal, actual LRU, and retain-first with current step plus up to four past steps, at current capacity. Every proposed transition is simulated from the same trimmed actual set. Check actual traffic and recovery debt against the shadow budget, then commit only the selected action. Forecast ties prefer lower current cost, lower resulting debt, fixed candidate order. If none pass, restore under the prior capacity before applying the next shrink; explicitly charge each recovery load. Use integer budget products within JavaScript's exact safe-integer range. Discard bytes, demand, recovery, cold loads, reloads, KV traffic and peak capacity are separately recorded. The shadow LRU follows identical capacity and requests independently of actual decisions. The source includes a test-only forced-fallback seam; normal sweep never uses it.

## Results

Primary registered arm p=5, B=0: PASS engineering byte gate (mean saving >=5%, every debt-inclusive prefix within allowance). This is not a native deployment approval.

| Policy | Wins/ties/losses vs LRU | Mean saving vs LRU | Worst final regression | Worst prefix including debt |
|---|---:|---:|---:|---:|
| Sticky | 56/28/36 | -4.0195% | +487.6193% | +490.3755% |
| CIM-11 guard | 62/41/17 | +22.5463% | +43.4469% | +98.1722% |
| Bound 0%, B=0 | 63/57/0 | +22.4442% | 0% | 0% |
| Bound 5%, B=0 | 61/42/17 | +23.3165% | +4.1755% | +4.9803% |
| Bound 10%, B=0 | 63/40/17 | +23.0336% | +8.6062% | +9.9913% |
| Bound 0%, B=53,477,376 B | 62/54/4 | +22.8370% | +0.7242% | +4.4576% observed |

The additive budget equals one largest weight tensor, 51 MiB. The observed percentage in its last column is descriptive, not its guarantee. Actual prefix maxima for the 5% and 10% arms were 4.9503% and 9.9116%. The settled mean savings after adding final debt were 22.2645%, 23.1090%, 22.8009%, and 22.6573% for zero, five, ten and additive arms respectively. Maximum debt in the five-percent arm: 628,097,024 bytes. Minimum slack: 1,193,984 bytes. No natural full-grid recovery was needed, so the full experiment cannot estimate typical recovery overhead. The forced test below exercises the paid branch. The five-percent arm beats/ties/loses to the old guard 23/69/28; equal-cell mean relative saving against the guard is -1.2516%, despite its higher mean saving versus LRU. All losses are retained.

Worst five-percent final regression: burst, seed 12001, 768 MiB, streamed KV, 6,571,737,088 vs 6,308,331,520 bytes. Old guard on this cell: 9,049,104,384 bytes. Zero-budget results are attractive for subsequent engineering development; this is an exploratory recommendation from the exposed grid, not a newly registered primary.

| Regime | Resident KV: mean five-percent savings vs LRU | Streamed KV |
|---|---:|---:|
| Stationary | 28.2960% | 11.5111% |
| Alternating | 43.0711% | 24.3755% |
| Burst | 28.8321% | 7.9503% |
| Rare return | 34.7595% | 7.7364% |

## Verification and evidence custody

840 policy replays, 55,720 prediction steps, including 31,840 actual bounded-policy steps and 95,520 checked candidate transitions. Exhaustive tiny domain: 81 four-request words crossed with 81 capacity words (6,561 cases), four bound arms, 26,244 prefix invariance checks and 104,976 direct boundary checks. Also 3,960 feasible ordered prior-cache pair / capacity-change / next-request fallback transitions, 103 hand/integer checks. All passed. Injected fallback with request word [1,0,0,0], capacities [2,2,0,0], B=3, costs one real byte to restore before contraction; one forced synchronization and exact next reference state, budget preserved. No natural fallback on the full grid or tiny trace sweep. The injected test is not evidence of a natural fallback rate.

Initial executed source published at b5b15d30a659c08eca0bac13333073e6ce08bfbe. Added explicit forced-path and exhaustive recovery coverage, and debt-inclusive prefix statistics for unbounded arms, at fe533581b11bb75e4f0c9cef8915e867d9cebcee. Full final version executed in the V8 tool isolate and independently executed again from the fetched GitHub blob. An intervening two-run-in-one-call replay exceeded the execution timeout; a subsequent single full replay succeeded. Final reported check counts and summary metrics match. The single fetched-source replay produced the complete 352179-byte receipt (newline included), SHA-256 9f15c207d9b80b8f72dd0016f4e313b5329c305cf6a499fb73d58c9458c064c1. Byte-for-byte comparison of two captured complete receipts was not completed. Standalone Node and repository-wide local tests were not run. New files are JavaScript and Markdown. Previous exact-head hosted CI [47816185948](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47816185948) for CIM-11 passed 812 tests, skipped 20, Ruff passed; it does not execute this new JS experiment. Latest CI status is separate. Source and registration hashes locked in CIM12_SHA256SUMS. Generated runs remain outside Git per AGENTS.md.

## Reproduce

```sh
D=training/aleph_next/cim_06_trace
(cd "$D" && sha256sum -c CIM12_SHA256SUMS)
node "$D/bounded_placement.mjs" > /tmp/cim12.json
sha256sum /tmp/cim12.json
```

## Next gate

Implement boundary synchronization as an explicit transfer plan with resource reservation in a native memory runtime. Measure bytes at the actual device interface, distinguish storage and scratch, preflight whether the old-capacity restore is schedulable, and test enforced synchronization on adversarial changing-capacity and preemption cases. Quantify scheduler and recovery overhead rather than infer speed from this byte invariant. Consider a formal Lean statement of the abstract induction separately. Real checkpoint, quantized kernel parity, physical counters and energy remain unavailable. The idealized byte geometry, fixed forecast horizon, candidate set and allowance roster are engineering choices. No promotion into Aleph pretraining or inference deployment. Verdict: BOUNDED_BYTE_MODEL_PASS, NATIVE_UNQUALIFIED.
