# CIM-11: same-state guarded adaptive placement

2026-12-07. Continuation of [CIM-10](https://github.com/MoralityLabAI/DataGoblin/tree/cb872d9db8ce931ffd23b33aabae0aaf050b6349/training/aleph_next/cim_06_trace). Registration committed before execution at 014e77ef2483b29088d664a4bf0966c0783450fa. This is deterministic engineering development on constructed traces, with no native model, hardware counter, GPU, training, protected data, or power measurement.

## Registered decision: FAIL worst-case gate

The guard saves 15.1457% on average relative to sticky placement, exceeding the registered 3% target. Its worst LRU regression is +104.2474%, exceeding the permitted +10%. Do not promote. All losses remain in the replayable grid.

| Policy | Wins/ties/losses vs LRU | Mean relative saving vs LRU | Worst regression vs LRU |
|---|---:|---:|---:|
| Frozen | 46/36/38 | -65.6093% | +671.1308% |
| Current-only | 36/30/54 | -177.3914% | +3550.0000% |
| Rolling | 57/31/32 | +3.9069% | +309.1055% |
| Sticky | 57/31/32 | -1.6436% | +361.6914% |
| Guarded | 65/44/11 | +22.8718% | +104.2474% |

Guarded vs sticky: 79 wins, 33 ties, 8 losses; worst regression +11.4190% (alternating, seed 11001, streamed KV, 512 MiB, 30,808,731,648 vs 27,651,248,128 bytes). Mean is the equal-cell average of (1 - candidate/baseline) rather than aggregate byte-weighted savings. Negative savings indicate extra traffic.

Worst guarded vs LRU: burst seed 11003, resident KV, 768 MiB: 13,119,135,744 bytes vs 6,423,158,784 bytes. The candidate uses 2.042474x LRU bytes. Worst sticky and rolling regressions are in burst seed 11002, streamed KV, 512 MiB. Current-only can repeatedly discard another bank's weights even when both could fit. The guard reduces but cannot eliminate this failure mode.

| Regime | KV mode | Guarded saving vs LRU | Guarded saving vs sticky |
|---|---|---:|---:|
| stationary | resident | 28.8105% | 0.0697% |
| stationary | stream | 11.3028% | 0.1466% |
| alternating | resident | 44.6450% | 0.8463% |
| alternating | stream | 25.5731% | 0.6344% |
| burst | resident | 21.1020% | 27.3970% |
| burst | stream | -0.5014% | 28.5719% |
| rare return | resident | 41.0232% | 33.2027% |
| rare return | stream | 11.0194% | 30.2971% |

The single-bank "stationary" regime is stationary in bank identity only; depth, prompt and session length vary between waves. Depth is fixed within a session. Evaluation uses 12 public seed/regime traces crossed with five budgets and two KV modes, so 120 cells are repeated conditions rather than independent population samples. No statistical significance, causal model-quality result, or confirmation release.

## Design and accounting

Independent implementation of the CIM-08 tensor geometry, with exactly 531,111,936 idealized stored bytes and 128 weight granules per bank, three disjoint banks. INT4 matrices plus group-64 scales, FP32 norms and compact BF16 KV. All policies share the generated request order, depth, per-session KV lifetime and budgets. A capacity contraction trims the real resident set in LRU order before selecting a plan in all arms. This ordering is a deliberate CIM-11 convention and may differ from CIM-10's pin-selection-before-trim behavior. No claim of strict numerical replay of earlier regimes. Weight reads on every miss, first load or reload, are charged; discarded immutable weights incur no fictitious writeback. Streamed KV charges compact reads and append writes. Transient scratch, memory-bus timing, migration of live KV, and physical overhead are absent.

The guard uses current schedule plus the four latest completed schedules, all at current available capacity. A projected LRU rollout starts from a copied actual resident set. Candidate fixed pin plans use exact forecast costs: for a pinned tensor with forecast count n>0, charge one read if absent from initial residency and zero if resident; for an unpinned tensor, charge n reads. Generate frozen, current, rolling, sticky and retain-first plans. Choose the plan with minimum forecast traffic that has current-step traffic <= same-state LRU and saves at least max(1 byte, ceil(discarded bytes/4)) in the forecast. Ties prefer fewer discarded bytes and fixed candidate order. Retain-first preserves the trimmed current resident set and fills spare capacity in rolling rank order. A rejected plan leaves actual state unchanged. LRU fallback executes on actual state. The hurdle is a selection preference and is not added as physical traffic. All actual demands and transitions are executed on the selected real resident set. Forecast error and differences between actual LRU and guard resident sets explain the lack of a cumulative bound.

Guard decisions over 8,920 predictions: LRU fallback 4,735; sticky 1,764; rolling 886; current 711; frozen 456; retain-first 368. Six candidate evaluations per prediction (53,520 total); 43,400 simulated LRU forecast steps plus five static plan cost calculations per decision. These are logical planning work counts, not measured runtime overhead. No amortized cost or device latency claim.

## Verification

V8 JavaScript tool isolate executed the complete deterministic function twice; receipt text matched exactly. 120 cells, 720 policy replays, 53,520 actual simulated prediction steps across all policies. 567 tiny exhaustive four-request words/capacity cases check every policy against a dynamic subset oracle lower bound, with causal prefix invariance; 2,592 exact static forecast vs actual transition checks over feasible tiny pin subsets and the prescribed starting states; six hand/workload checks. Full sweep also asserts capacity, cold/reload conservation, same-state immediate guard equality and matched logical work. All checks passed. No standalone Node or full-repository tests executed in this step. The local container Git CLI cannot resolve github.com; local Ruff is unavailable. New files are Markdown and JavaScript, with no Python changes. Previous exact-head hosted CI [47804708190](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47804708190) at cb872d9d completed successfully: 812 pytest passed, 20 skipped, Ruff passed. That status applies to CIM-10, not this new commit.

Raw generated receipts remain outside Git under AGENTS.md. The deterministic source prints every cell/policy summary, including bytes, decisions, discards, peak and comparison failures; no dependency installs or model downloads.

```sh
D=training/aleph_next/cim_06_trace
(cd "$D" && sha256sum -c CIM11_SHA256SUMS)
node "$D/guarded_placement.mjs" > /tmp/cim11.json
sha256sum /tmp/cim11.json
```

Expected exact receipt SHA-256: d4ee9aa31ee336eed2aba5abf03d1f0324a6ba8b4e1f5f95c693abaac2512b96 (188945 ASCII bytes including newline). V8 replay matched this hash; standalone Node >=18 command remains unexecuted in this step.

## Next gate

A real safety controller needs a cumulative regret account against a separately maintained LRU reference, with an explicit paid recovery plan. Keep both physical state and shadow state. A shadow state must never be substituted for the physical state for free. Candidate transitions should be assessed against the cost of restoring the reference resident set, including any needed external reads, and a predeclared allowance. If proposing a hard additive bound, prove the invariant on small finite traces and charge actual synchronization traffic, including capacity changes. A hard relative bound can be harder at the beginning of a cold run; report additive and relative results separately. Retain CIM-11 failures as exposed diagnostics and test fresh traces. Do not claim that the present same-state local guard supplies cumulative safety. Native quantized kernel storage, transient buffers, measured controller overhead, physical transfers, latency and power remain unqualified.
