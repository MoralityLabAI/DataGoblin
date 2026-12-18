# CIM-17: exact all-hit specialization

2026-12-07. Parent [CIM-16](https://github.com/MoralityLabAI/DataGoblin/tree/8432cf5527c080dca0e0d2500b83be27a411f788/training/aleph_next/cim_06_trace). Registered before execution at 51073481848629b2e767c6ae4166093d8e25d59a. CPU engineering only, with actual synthetic buffer copies and modeled KV reservations. No native checkpoint, GPU, training, protected data, paid compute, real KV buffers or energy measurement.

## Registered decision

PASS exact plan parity and full-residency chooser reduction >=30%. In the six fresh single-bank cells at 256/384 KiB, median paired specialized/original compiled chooser ratio 0.245489 (75.4511% lower chooser time), planning ratio 0.303134, wall ratio 0.561822 (43.8178% lower elapsed). Shortcut coverage 114/120 predictions (95%). The specialization is faster than the existing compiled controller in all six cells, but faster than optimized LRU in only one of six. Full 24-cell median chooser ratio to original compiled = 1.137909, wall ratio = 1.034775. The checks introduce overhead on misses, and the broad latency advantage is unestablished. Keep negative results; no general deployment promotion.

## Exact argument and implementation

The existing controller considers actual LRU, fallback and protected pins. It minimizes copied bytes, then maximizes final resident bytes, then chooses lexicographically smallest name. Assume a valid synchronous controller boundary, fixed positive tensor sizes, actual resident set S fits old and new capacity, all requests hit S, both old and new reference sets are subsets of S, and remaining byte allowance is nonnegative. Actual LRU performs no loads or evictions and ends with exactly S, reordered by touches. A zero-cost competing candidate can only retain or discard existing tensors (each new immutable tensor costs positive bytes); it cannot retain more bytes than S. Actual LRU has the first name in the original tie-break. Therefore its full Plan is the exact winner. Emit one capacity operation followed by the original ordered hit sequence. End order = untouched starting tensors in their original order followed by requested tensors ordered by their last occurrence. No future information or decision caching. Both eligibility and emitted Plan remain subject to the original executor preflight, payload verification, reference inclusion and cumulative byte bound.

The specialization lives before the existing C11/ctypes chooser in a single-owner Python wrapper, avoiding the native call and output conversion when eligible. It caches validated request metadata (set, last occurrence order, hit operations), clearing at 64 cached schedules; no cached decisions. It checks sizes, IDs, nonnegative bounded capacities/budget, duplicate-free actual and reference sets, old/new coverage, occupancy, and all-hit requests. Ineligible cases use the unchanged compiled chooser. The wrapper assumes valid trusted history and geometry from the controller; it is not a replacement for adversarial API input validation. In particular, irrelevant history need not be examined on a valid all-hit path. Slow independent reference and full original Plan are checked on every audited guard boundary. C code and transfer backend are unchanged. The sole inherited Python edit resolves the prior hosted SIM108 conditional without changing its intended behavior.

## Workload and results

CIM-14 scaled three-bank synthetic tensor geometry, fixed depth per session and logical KV occupancy, single/mixed regimes, 64/128/256/384 KiB budgets including 4 KiB scratch. Public prior seeds 16001/16002/16003 (24 exposed cells, audit only); fresh seeds 17001/17002/17003 (24 cells, three timed repeats for each of optimized LRU, original optimized compiled, and specialization). Rotate/reverse arm order by seed and repetition. All use the same RunningLRU and actual CPUBackend. Timing excludes initialization and untimed audits. Compare medians within each cell, then median paired ratios across cells. No independent statistical sample or hardware performance claim.

144 untimed audits across 48 cells and three policies, 4512 prediction steps (1504 per policy). Both guarded arms independently match the original Python full Plan at every step; all LRU reference orders and costs match the old slow list oracle. 216 timed replays / 6840 prediction steps, 360 replays / 11352 steps in total. Every timed deterministic execution row matches its audit, including boundary cost/state, copy chunks and decision counts. Both prior deterministic hashes reproduce CIM-16 fresh hashes. The specialization triggers in 366/1504 total audited predictions; fresh 197/760 and full-fit 114/120. All successful boundaries satisfy zero debt and cumulative bytes <= reference. Fresh LRU bytes 93883336, both guard arms 67687422; mean per-cell saving 30.7952%, wins/ties/losses 18/6/0. Copy bytes count actual assignments, not physical bus traffic.

| Fresh subset | Specialized/compiled chooser median | Planning median | Wall median | Specialized/LRU wall median |
|---|---:|---:|---:|---:|
| All 24 |1.137909|1.115705|1.034775|1.085302|
| Full fit (6) |0.245489|0.303134|0.561822|1.127370|
| Other (18) |1.157027|1.128293|1.049001|1.019077|

Overall specialized/compiled chooser range 0.229161-1.266655, wall range 0.508102-1.154150, nine faster cells on each metric. Against optimized LRU, specialized wall range 0.674204-1.287914, ten faster cells. Original compiled/LRU wall median 1.115903. Medians of ratios are not ratios of medians or sums.

| Regime | Budget KiB | Shortcut hits / predictions | Specialized/compiled chooser | Specialized/compiled wall | Specialized/LRU wall |
|---|---:|---:|---:|---:|---:|
| Single |64|0/60|1.235217|1.135186|0.880184|
| Single |128|0/60|1.175309|1.090797|0.788041|
| Single |256|57/60|0.245075|0.548116|1.099830|
| Single |384|57/60|0.252529|0.570196|1.154910|
| Mixed |64|0/130|1.123606|1.029886|0.959713|
| Mixed |128|0/130|1.177142|1.048266|1.276409|
| Mixed |256|6/130|1.143527|1.052797|1.085052|
| Mixed |384|77/130|0.710369|0.819565|1.198480|

Sum of per-cell median times in fresh cells (ms):

| Arm | Reference | Chooser | Planning | Preflight | Execution | Wall |
|---|---:|---:|---:|---:|---:|---:|
| LRU |45.103|56.059|101.378|67.920|471.027|649.033|
| Compiled |45.599|246.376|292.667|61.384|331.176|691.489|
| Specialized |45.347|230.668|275.790|61.889|331.622|676.698|

Separate medians and nested timers need not add exactly. Specialized shortcut-path sum of cell median times 14.366 ms; fallback path (including unsuccessful eligibility checks) 210.752 ms. Both measured in normal timed runs. The full-workload median regression coexists with lower summed elapsed time due to differing workload weights.

## Diagnostic phase costs

Untimed audit runs instrument a separate inherited CompiledPlanner on each fallback step. The wrapper intercepts the actual ctypes function call, measures validation/count/rank-input preparation up to call entry, call duration (including FFI and C computation), and post-return Plan reconstruction. Each instrumented plan matches the original. Fresh fallback diagnostic: 563 calls, metadata 137.673 ms (70.0% of summed phases), FFI/native 17.659 ms (9.0%), output 41.459 ms (21.1%). These are instrumented diagnostic totals, not primary timings, pure native compute, or a representative device profile. Across all audits 1138 diagnostic calls. The next experiment should reduce wrapper validation/marshaling and plan emission, using persistent validated immutable geometry and schedule descriptors. Measure eligibility precheck overhead, use cheap occupancy and request membership at the actual boundary, and compare exact decisions against the original chooser. Do not assume a blanket fast-path speedup from the full-fit subgroup.

## Verification and reproducibility

Linux x86_64, Python 3.13.5, GCC Debian 14.2.0-19. Inherited local source hashes checked against pinned CIM-16 manifest; C11 build -O3 -Wall -Wextra -Werror -fPIC -shared passed. All 19 reconstructed CIM-14--17 targeted pytest tests passed in 4.21 s. New exhaustive checks enumerate 26,068 valid small boundary configurations (all ordered actual subsets, all ordered reference subsets of actual, empty and length-three request words, seven capacities), exact full Plan equality. Additional negative guards, 69 unique schedule metadata-cache cases, and 128 randomized actual payload replay steps across three arms passed. An initial test assertion incorrectly expected a miss when capacity shrink preserved the requested tensor; implementation matched the full original planner. Corrected the assertion to test exact original parity and expanded the exhaustive reference-order roster before timed runs. Compileall passed. No new sanitizer run; inherited C source unchanged. Local Ruff unavailable (No module named ruff); full checkout blocked by Git DNS (Could not resolve host: github.com). Parent hosted CI [47851416745](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47851416745) passed 827 tests, skipped 20, failed Ruff on SIM108 in fast_reference.py; this branch fixes that finding. Current hosted CI status separate.

All four shards exited 0. Process wall/RSS: single-prior 1.82 s/100236 KiB, single-fresh 3.37 s/99736 KiB, mixed-prior 5.61 s/100624 KiB, mixed-fresh 9.96 s/100764 KiB (includes audit/setup/output). Raw generated runs remain outside Git per AGENTS.md. Deterministic digest excludes timing and coverage diagnostic fields, matches complete row ledgers; timing hashes are custody records, not reproducible equality targets. Timed repeats reproduced deterministic rows; separate whole-benchmark rerun not performed.

| Shard | Steps per audited policy | Deterministic SHA-256 | Full receipt SHA-256 |
|---|---:|---|---|
| single-prior |224|b24df5a53f2786e569c996ff2a19196b8cb1d87854817ee2acad3c741e4bfa40|57bdc175609bc54b6c5a9c80a7bdf53f78775936344eae6a5d5eb8b29c5f33c1|
| single-fresh |240|2caabefbb08337ff678e5947b9970862e1dec756c18a5dc18f5e986ec9853241|0f7b0fc3147650f2fd5fc608775b38ce8741110ba78190c0ac8d68813e4ba715|
| mixed-prior |520|7b323e020640fc372d32649e18227600a7b97c763c3ed84df2d16881acb32a53|62b5bef5233e9dadc52fe3527274fbbef296e078a6cd5d0f84821682a04dabec|
| mixed-fresh |520|e0a177254acb4c7ddc743a30c2535120e69743888b91862beab0bcde24c14a8f|34185aa996f2c8d03e19e893bddf219b9ab9f324b2db6e59ce8800c4c4780e3a|

Combined deterministic SHA-256 349381f5888d2460feba90b7367f51b66515973339ff68bfc9fbaae846f0f7dc; concatenate row lists single-prior, single-fresh, mixed-prior, mixed-fresh, remove timing/coverage fields, compact sorted-key JSON.

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM17_SHA256SUMS"
python -m pytest -q tests/test_cim14_native_transfer.py tests/test_cim15_compiled_planner.py tests/test_cim16_fast_reference.py tests/test_cim17_zero_load.py
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared "$D/compiled_placement.c" -o /tmp/cim17.so
for regime in single mixed; do
  for cohort in prior fresh; do
    python "$D/zero_load.py" --library /tmp/cim17.so --regime "$regime" --cohort "$cohort" --out "/tmp/cim17-$regime-$cohort.json"
  done
done
```

Verdict: EXACT_ZERO_LOAD_PARITY_PASS; FULL_FIT_CHOOSER_GATE_PASS; ALL_WORKLOAD_LATENCY_ADVANTAGE_UNESTABLISHED; NATIVE_GPU_UNQUALIFIED. Decisions made: Python-side shortcut before FFI, bounded metadata cache, strict trusted-boundary scope and separate fallback diagnostics. Actual GPU transfers, trained inference and energy remain unqualified.
