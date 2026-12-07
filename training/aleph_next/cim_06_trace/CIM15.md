# CIM-15: compiled placement parity and timing

2026-12-07. Parent [CIM-14](https://github.com/MoralityLabAI/DataGoblin/tree/8fa302533fc494bc17ab30ea5078302fef84c932/training/aleph_next/cim_06_trace). Registration committed before execution at 7f57433d102f8cbc0266f9794bf82d18070d3c15. CPU engineering benchmark; no trained weights, protected data, GPU, paid compute, real KV payloads or device-energy measurements.

## Registered decision

PASS exact plan/payload ledger parity. FAIL fresh median planning-time reduction >=30% target: measured 11.9093%. No production promotion. The native planner was faster than the Python guard in 23 of 24 fresh cells, but the end-to-end median ratio to LRU remains 1.09144x. Actual transfer bytes and the CIM-14 zero-debt cumulative byte guarantee are unchanged.

## Implementation

Rust/Cargo unavailable on this host; selected C11 via GCC and ctypes to obtain a real compiled comparison. The C code uses bounded dense tensor identities, uint64 byte arithmetic, array-backed doubly linked cache order, and exact rank ordering by frequency, size, then identity. It evaluates all three original candidates (actual LRU, fallback, protected), checks cumulative remaining bytes and shadow-set coverage, and emits only the winning full operation sequence. Tie-break exactly reproduces Python: minimum cost, maximum resident bytes, then lexicographic candidate name. All plans still pass the unchanged Python CPUBackend preflight, real buffer copy, payload verification and postcondition checks. The independent Python list-based LRU shadow also remains unchanged. The wrapper precomputes/caches complete schedule counts (bounded 64 entries) and transfers bounded arrays via ctypes; it never caches a placement decision. ABI bounds: 1024 distinct dense IDs, 8192 requests/step, 2^40 bytes per tensor/capacity, 64-bit remaining budget. Given those limits, total request bytes fit uint64. The library and wrapper assume trusted buffers, valid pointer lengths and single-owner synchronous calls; not an adversarial C ABI or thread-safe shared instance. Python validation and native validation reject malformed IDs, duplicates, unsupported sizes/capacity and infeasible plans. Compiled artifact remains local.

## Design and receipts

Same CIM-14 scaled geometry, actual synthetic CPU buffer copies, independent reference, two regimes, four budgets (64/128/256/384 KiB including 4 KiB bypass scratch). Original exposed seeds 14001-14003 (24 cells); fresh public seeds 15001-15003 (24 cells). No real KV buffers; identical modeled KV reservation. For each cell, run an untimed parity audit comparing the full chosen Plan object at every step, then three repetitions each of LRU, Python zero-debt, compiled zero-debt. The execution and planning timing boundaries are matched to CIM-14; LRU uses the old replay and both zero-debt arms use the same replay implementation with chooser substitution. Alternating arm order by seed+repeat parity; median of three timings per cell and median paired ratios over cells. Planner construction/library load and backing creation are outside the timed replay. This is a host-dependent microbenchmark, with verification and shadow tracking included, no statistical population inference.

48 audited replays + 432 timed replays = 480 complete replays. 1,384 exact Plan comparisons in the benchmark (728 exposed, 656 fresh), 12,456 timed predictions. Every compiled/Python deterministic row matched its untimed audit, including copied bytes, per-boundary resident bytes, decision names and copy chunks. All successful boundaries had zero debt and cumulative copied bytes <= independent LRU. The original 24 cells reproduce the CIM-14 totals exactly.

| Cohort | LRU bytes | Guard bytes | Mean cell saving | Win/tie/loss |
|---|---:|---:|---:|---:|
| Exposed prior | 91253394 | 64739820 | 32.05334% | 18/6/0 |
| Fresh | 90122454 | 69757670 | 26.73479% | 18/6/0 |
| All | 181375848 | 134497490 | 29.39406% | 36/12/0 |

Both guard implementations copy identical bytes, including 122135 copy chunks total per full 48-cell replay. Decisions: protected 893, actual LRU 491, fallback 0 on full benchmark. Prior tested fallback/cancellation/failure semantics remain exercised by unchanged CIM-14 tests.

| Cohort | Compiled/Python planning ratio median | Compiled/Python wall median | Python/LRU wall median | Compiled/LRU wall median |
|---|---:|---:|---:|---:|
| Prior | 0.925731 | 0.936458 | 1.134015 | 1.072738 |
| Fresh | 0.880907 | 0.920986 | 1.199438 | 1.091437 |
| All | 0.898593 | 0.931131 | 1.147352 | 1.082658 |

Fresh compiled/Python planning ratio range 0.747960-1.268736; wall ratio 0.667253-1.282899. 23/24 fresh cells were faster on planning and 23/24 faster on total wall than Python; 9/24 faster than standalone LRU on wall. All-cell planning sums of per-cell medians: 1551.350 ms LRU, 2200.358 ms Python guard, 1970.836 ms compiled guard. Corresponding wall sums 2715.768, 3064.623, 2837.496 ms. These sums differ from medians of ratios.

Fresh groups, median of three seed-wise paired ratios:

| Regime | Budget KiB | Plan compiled/Python | Wall compiled/Python | Wall compiled/LRU |
|---|---:|---:|---:|---:|
| Single |64|0.88944|0.95124|0.84753|
| Single |128|0.89997|0.90299|0.88816|
| Single |256|0.95308|0.95479|1.48830|
| Single |384|0.95370|0.93333|1.45955|
| Mixed |64|0.85915|0.92350|0.93731|
| Mixed |128|0.87008|0.90296|1.11606|
| Mixed |256|0.93535|0.95646|1.10481|
| Mixed |384|0.82735|0.85129|1.13123|

## Diagnostic bottleneck

Post-readout cProfile diagnostic (mixed seed 15001, 256 KiB, 44 predictions, one execution per arm, profiler overhead included). Python total 0.592 s, LRU reference cumulative 0.453 s, chooser cumulative 0.084 s. Compiled total 0.538 s, LRU reference cumulative 0.435 s, chooser cumulative 0.052 s. This identifies repeated whole-cache sum in the deliberately independent Python reference as a major cost under profiling (1,888,671 generator calls at the same line in each arm). It does not isolate native C kernel-only time or establish representative timing percentages across the roster. Next gate: a running-occupancy reference and/or separate compiled LRU reference, verified against the old slow list implementation in untimed audit; keep independent verification and original end-to-end control, expose actual marshaling overhead, and test fresh workloads before GPU work. A Rust port alone does not resolve this shared bottleneck.

## Reproduction and verification

Local Linux x86_64 Python 3.13.5, GCC Debian 14.2.0, no Rust/Cargo, local Ruff absent, Git DNS failure. C build -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared succeeded. 11 targeted pytest passed (7 prior +4 new, 2.42 s); compiled four-test suite passed with GCC UndefinedBehaviorSanitizer (1.68 s). This is a sanitizer-instrumented shared library under Python, not standalone ASan qualification. Tests include 729 exhaustive request/capacity words (2187 boundary comparisons), 64 randomized multi-request 12-step traces, invalid geometry/budget/order, full mixed geometry. After adding shard CLI, four targeted tests passed again (1.33 s). No new Python model or actual quantized kernels. Compileall passed before CLI split. Full-repository local pytest/Ruff blocked by incomplete checkout and unavailable Ruff. Parent exact-head hosted CI [47829645834](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47829645834) passed 819 tests, 20 skips, Ruff passed; current hosted CI is separate.

Initial monolithic benchmark timed out with empty output; streaming tool session unavailable. Added regime/cohort CLI filters only, ran all four shards with identical registered repetitions. Wall times 3.68/4.06/13.41/12.82 s (single prior/fresh, mixed prior/fresh), process peak RSS 98580/98596/99492/99480 KiB, exit 0. Do not treat profiler or process elapsed as device performance. Each completed shard contains timing repeats, medians, per-boundary ledgers, and deterministic digest (excluding timing fields). Full raw generated runs remain outside Git per AGENTS.md.

| Shard | Audit predictions | Deterministic SHA-256 | Full receipt SHA-256 |
|---|---:|---|---|
| single-prior |216|10341a17349743c85c9e279b4d79b9a1b8eaf6fcf338e7fbc5fd22a71b9605d6|8d81bd3ba570a5b94e05822519543eb2982a90f1a2501002fe61bbbad35c0c6f|
| single-fresh |200|a35cf42e3060cbc45dab99958cb69ea7568ccd1f6bbe5c89192eb1a48e2ccb9e|5f9444619f113950f5398cdf372110fd2eb72810dc2f506153b4b5e169639afa|
| mixed-prior |512|50e250c5b3ceba22152f6da00d2b8c6b987715abedb76de9230bc0a7d90d9c89|8dcdbe4dbc1562d76eb9cd27386a2ae84356bffb2496f2f95ca6ba762a37c96e|
| mixed-fresh |456|47e501c6031f16e97d8f0b214f6a659e9d0ddd2020483da32bbcef2ba7a32542|523ca88dd4f46110171a32d1cc8d4c82292201ea89c46ed2085373829b1959a0|

Combined deterministic SHA-256 fcad8b82d6cfbbb6e7d55d83412ad4eb562eec263dedda33d97f1048bff66b02, rows sorted by regime (single then mixed), seed, budget; remove timings and timing_repeats, sorted keys compact JSON as in source. Timing hashes are custody records, not reproducible equality targets.

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM15_SHA256SUMS"
python -m pytest -q tests/test_cim14_native_transfer.py tests/test_cim15_compiled_planner.py
CIM15_UBSAN=1 python -m pytest -q tests/test_cim15_compiled_planner.py
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared "$D/compiled_placement.c" -o /tmp/cim15.so
for regime in single mixed; do
  for cohort in prior fresh; do
    python "$D/compiled_planner.py" --library /tmp/cim15.so --regime "$regime" --cohort "$cohort" \
      --out "/tmp/cim15-$regime-$cohort.json"
  done
done
```

Verdict: COMPILED_PLAN_PARITY_PASS; REGISTERED_PLANNING_SPEED_GATE_FAIL; NATIVE_GPU_UNQUALIFIED. C instead of Rust, bounded FFI metadata cache, shard CLI, and post-readout profiling are explicit engineering choices. Native accelerator energy, latency, model parity, real KV payload and asynchronous transfer behavior remain unmeasured. Keep native deployment off until these are qualified.
