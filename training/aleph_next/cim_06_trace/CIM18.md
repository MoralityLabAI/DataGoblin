# CIM-18: persistent compiled placement descriptors

2026-12-08. Parent [CIM-17](https://github.com/MoralityLabAI/DataGoblin/tree/4fa81054d3f32bc9dbf8f46ae9ba285d5d995573/training/aleph_next/cim_06_trace). Registration committed before execution at 1d90cdf9e1d0b7d4bc3d9f854e2ba0387fb9b678. CPU engineering only. No native checkpoint, real KV payload, GPU, protected data, training, paid compute or power measurement.

## Decision

PASS exact original Plan parity and registered >=30% median chooser-time reduction gate. Persistent/original compiled median chooser ratio 0.394865, reduction 60.5135%; wall ratio 0.755299, reduction 24.4701%. All 24 fresh cells improved on the original compiled guard in both metrics. Persistent/optimized LRU median wall ratio 0.893315, reduction 10.6685%; 16/24 cells faster. This establishes a matched CPU synthetic workload improvement, with losses retained. All six single-bank full-fit cells still favor optimized LRU. No production or GPU promotion.

## Implementation and contract

The C11 context owns a validated immutable dense tensor-size table, up to 64 immutable copied request descriptors, per-descriptor frequency counts, and a ring of the previous eight committed schedule IDs. Maintain running counts by subtracting the oldest descriptor on ring replacement and adding the newly committed descriptor. The original C15 chooser and transition primitives are included unchanged. For an eligible all-hit boundary, apply the exact CIM-17 theorem inside C and emit actual_lru; otherwise call the original candidate selection rule with counts from the native ring plus current descriptor. No cached decisions. Resident/reference order arrays, capacities and remaining cumulative byte budget still cross FFI each prediction; the independent RunningLRU and CPUBackend remain unchanged. Python reuses immutable operation tuples, retains at most 64 identity-cache references for schedule lookup, validates new descriptors, and lazily registers schedules on first use. The native descriptor limit is a hard rejection, not silent eviction. Existing descriptors can be reused; arbitrary streams with more than 64 distinct schedules require a new interface or context policy and are outside this prototype.

Prepare issues a unique pending ticket only after a valid plan was emitted. Finish(ticket, true) updates committed counts, while finish(ticket, false) clears pending without changing counts. Pending overlap, wrong/stale tickets, unknown IDs, unsupported sizes and capacity, and insufficient output buffer are checked. The synchronous Python replay commits only after successful real CPUBackend execution and the existing byte, reference-subset and capacity checks. On a raised execution exception it aborts the pending ticket and terminates replay; inherited backend quarantine semantics apply on copy failure. This is a single-owner trusted controller contract: native finish itself cannot inspect real memory completion or prove that a caller waited for it. No thread safety, asynchronous device completion, stale pointer defense or transaction rollback. The guard applies at successfully committed prediction boundaries. The Python caller must use the fixed geometry, correct reference state and valid immutable request tuples, and maintain the original executor preflight; unsafe or malicious FFI callers are outside scope.

On the local x86_64 compiler, sizeof(Context)=275536 bytes and sizeof(Descriptor)=4112 bytes; maximum separately allocated request arrays total 2097152 bytes (64*8192*4). Actual descriptor count per fresh replay at most six. Python metadata, native context, backing arrays, history used for comparison/audits, and output buffers remain outside modeled payload budget; this is not a total process-memory or accelerator-capacity measurement. Fixed native limits inherited: 1024 dense IDs, 8192 requests per prediction, 2^40 bytes per tensor/capacity. Explicit context close frees registered arrays.

## Benchmark

Same CIM-14 scaled three-bank synthetic geometry, fixed per-session recurrent depth, logical KV reservation, 4 KiB bypass scratch, real bytearray payload copies and unchanged verification. Two regimes and four budgets (64/128/256/384 KiB); exposed public seeds 17001-17003 (24 cells, audit only) and fresh public seeds 18001-18003 (24 cells, three repetitions per arm). Arms are optimized LRU, original optimized compiled, CIM-17 Python-side specialization, persistent native. Timing excludes initialization, compilation, and untimed audit; lazy descriptor registration, prepare, materialization and commit are included in chooser time, and wall includes normal executor/preflight checks. Rotate and reverse arm order by seed/repetition. Ratios are medians of paired cell ratios, with within-cell medians across three runs. No population inference.

192 audited replays across all four arms and 48 cells (1488 predictions per policy, 5952 total). Every guard Plan matched the original Python chooser, including ordered operations, cost, name and end state. Each persistent committed-count snapshot matched an independent Python count of the last eight committed requests. Independent slow LRU order and cost audited at every step. 288 timed replays over the 24 fresh cells (8736 predictions), with deterministic ledger equality to audit. Total 480 replays / 14688 predictions. Prior cohort deterministic hashes exactly match CIM-17. Fresh native shortcut hits 184/728; fallback 544/728; sum of descriptor counts across 24 fresh cells is 100. No successful-boundary violation.

Fresh byte totals: LRU 88636914; all three guard paths 61993462. Mean per-cell relative reduction 31.3104%; aggregate reduction 30.0591%; wins/ties/losses 18/6/0. Real completed buffer assignments, not measured physical memory-bus traffic.

| Comparison | Reference ratio median | Chooser ratio median | Planning ratio median | Wall ratio median |
|---|---:|---:|---:|---:|
| Persistent / compiled |0.987503|0.394865|0.514393|0.755299|
| Persistent / specialized |0.970465|0.406010|0.484724|0.825874|
| Persistent / optimized LRU |1.001624|2.083462|1.612395|0.893315|
| Compiled / optimized LRU |1.020894|4.595984|2.974527|1.160896|
| Specialized / optimized LRU |1.038113|3.930567|2.645887|1.107578|

Persistent/compiled chooser ratio range 0.328605-0.557740; wall 0.630251-0.876234. Persistent/specialized wall range 0.581804-1.215938, faster 18/24. Persistent/optimized LRU wall range 0.433774-1.310114, faster 16/24. Negative cases retained. Sums of cell medians (ms, nested timers not additive):

| Arm | Reference | Chooser | Commit (within chooser) | Planning | Preflight | Execution | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| LRU |41.405|53.029|0|94.351|61.649|434.960|596.704|
| Compiled |41.818|231.733|0|273.771|54.827|300.011|635.659|
| Specialized |42.457|215.095|0|258.236|54.227|300.051|618.529|
| Persistent |41.365|101.625|1.817|143.173|53.968|299.354|502.818|

| Regime | Budget KiB | Shortcut hits / steps | Persistent/compiled chooser | Persistent/compiled wall | Persistent/LRU wall |
|---|---:|---:|---:|---:|---:|
| Single |64|0/56|0.350986|0.853388|0.655107|
| Single |128|0/56|0.403261|0.741781|0.502462|
| Single |256|53/56|0.383221|0.667018|1.281045|
| Single |384|53/56|0.375438|0.642431|1.291251|
| Mixed |64|0/126|0.349864|0.855501|0.826816|
| Mixed |128|0/126|0.433289|0.826762|0.974965|
| Mixed |256|13/126|0.502775|0.782939|0.845955|
| Mixed |384|65/126|0.527829|0.730579|0.982700|

The full-fit cases retain overhead without transfer savings. A workload-level direct LRU dispatch when the complete known active weight inventory fits and remains capacity-safe is a possible next engineering optimization, with exact Plan and state equivalence audits required. For accelerator work, qualify actual copy completion and device allocation first; synthetic CPU ratios do not predict accelerator throughput.

## Verification and custody

Linux x86_64 Python 3.13.5, pytest 9.0.2, GCC Debian 14.2.0-19. Reconstructed the five inherited source files from the pinned GitHub content and verified exact Git blob identities and SHA-256 before running. C11 -O3 -Wall -Wextra -Werror -fPIC -shared succeeded. Five new pytest tests passed in 0.64 s; all five passed again with UBSan in 0.77 s. Coverage: 729 exhaustive request/capacity words (2187 successful boundaries with original Plan/slow shadow/count checks), descriptor limits and duplicate/invalid registration, wrong ticket, overlapping pending, abort/commit and 20-step ring rollover, malformed capacity/order and output buffer rejection, injected 2-byte partial transfer with no committed history, 128 randomized actual-payload steps across four arms and 64-step prefix check. Compileall passed. Source file line-length audit <=120 for new Python files. Inherited full test suite not reconstructed or rerun locally. Local Ruff unavailable (No module named ruff), Git CLI checkout blocked (Could not resolve host: github.com). Parent exact-head hosted CI [47858236220](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47858236220): 831 tests passed, 20 skipped, Ruff passed. New hosted CI separate.

Streaming exec session unavailable; completed four independent bounded shard runs: single-prior 2.10 s/99216 KiB RSS, single-fresh 3.89 s/99216 KiB, mixed-prior 6.60 s/99856 KiB, mixed-fresh 11.33 s/100000 KiB, all exit 0. Process measurements include audit/setup/output. Raw generated runs remain outside Git under AGENTS.md. Each deterministic row digest excludes coverage and timing fields, uses compact sorted-key JSON. Timing hashes are custody records, not reproducible equality targets. Timed repeats matched audit rows; no separate second full benchmark run.

| Shard | Audit steps per policy | Deterministic SHA-256 | Full receipt SHA-256 |
|---|---:|---|---|
| single-prior |240|2caabefbb08337ff678e5947b9970862e1dec756c18a5dc18f5e986ec9853241|845e0ba19d75560fa85b73f9c8f964974ac1aa0ab315ea14229e921d8471d3cd|
| single-fresh |224|7507df7f5e6902bb40625a677f63936d66baea7d3ce3e10d4bbee8088ece04c3|0c6476d7f1a479b6916257b3b063f80b7a8b5080230f828f1d21882217feebf1|
| mixed-prior |520|e0a177254acb4c7ddc743a30c2535120e69743888b91862beab0bcde24c14a8f|395077e8ebcc884e07765104b881410c37713b4931117d0708aeb685e5488d83|
| mixed-fresh |504|54465dd0bf1bce663fa05469b130458406487b68a206c5f0c61be5f46a4eed67|02451f96d08da68e22425da3f0133302e7966608fba20a7253b92156514b8e4a|

Combined deterministic SHA-256 389aa24ad8e268d0d6e254f55108276e6ecd9fbf4dea5b7846025f02ca565d22 (row lists in the table order, compact sorted-key JSON excluding coverage, timings and timing_repeats).

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM18_SHA256SUMS"
python -m pytest -q tests/test_cim18_persistent_planner.py
CIM18_UBSAN=1 python -m pytest -q tests/test_cim18_persistent_planner.py
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared "$D/persistent_placement.c" -o /tmp/cim18.so
for regime in single mixed; do
  for cohort in prior fresh; do
    python "$D/persistent_planner.py" --library /tmp/cim18.so --regime "$regime" --cohort "$cohort" --out "/tmp/cim18-$regime-$cohort.json"
  done
done
```

Verdict: PERSISTENT_PLAN_PARITY_PASS; REGISTERED_CHOOSER_GATE_PASS; FRESH_CPU_MEDIAN_LATENCY_ADVANTAGE; NATIVE_GPU_UNQUALIFIED. Design choices: C context includes unchanged C15 implementation, descriptor max 64, commit protocol and Python operation tuple reuse; logical payload budgets omit host metadata. No trained inference, real KV, hardware transfer counters, asynchronous driver or energy claim.
