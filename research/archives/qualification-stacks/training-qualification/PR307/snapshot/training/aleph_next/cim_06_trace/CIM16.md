# CIM-16: running-occupancy LRU reference

2026-12-07. Parent [CIM-15](https://github.com/MoralityLabAI/DataGoblin/tree/a7c1e88f0266c2ec8106282633ab95f4f728e280/training/aleph_next/cim_06_trace). Registration committed before execution at 48a33c2b6823cf81b362b408478d492f9fc83131. CPU engineering benchmark with actual synthetic byte-buffer copies. No trained model, real KV payload, protected inputs, GPU, paid compute, or device energy measurement.

## Decision

PASS the registered exact parity and >=30% median planning reduction gate. On 24 fresh cells, median paired optimized/slow-reference compiled planning ratio 0.332327 (66.7673% reduction), reference component ratio 0.090778 (11.0159x faster), and whole replay wall ratio 0.602162 (39.7838% lower elapsed time). All 24 improve on the matched slow-reference compiled path. Equally optimizing standalone LRU changes the comparison: optimized compiled guard / optimized LRU median elapsed ratio 1.140725 (14.0725% slower), only eight of 24 cells faster. Do not promote as a general latency optimization over LRU. Actual transfer traffic and zero-debt invariants are unchanged by this optimization.

## Implementation

RunningLRU owns a copied tensor-size dictionary, persistent ordered dictionary of resident immutable tensors, and running occupied-byte count. Membership, touches and individual evictions are expected O(1); per prediction, request validation/iteration, capacity-shrink evictions and conversion of old/new order to tuples still cost work. This is not an O(1) whole-prediction algorithm. Oversized misses bypass without altering other resident entries, matching the prior list oracle. Negative capacity and unknown IDs are rejected before state mutation; convert request iterables to a tuple first. Sizes are fixed under the single-owner interface. The old CIM-14 independent list oracle, CIM-15 C11 chooser and its Python ctypes wrapper, CPUBackend preflight, actual buffer copy and verification all remain byte-for-byte unchanged. No shortcut bypasses the zero-debt gate or copies from an uncharged shadow state. Every successful boundary requires reference resident set contained in actual and cumulative transferred bytes no greater than the independent reference. This inherits the CIM-14 fail-stop and synchronous-call scope.

Use the same replay timing boundary for all five arms: slow LRU, fast LRU, slow compiled zero-debt, fast Python zero-debt, fast compiled zero-debt. The LRU arms make the same original LRU operation plan; guard arms use identical candidate sets and ties. Each measures reference processing (including old/new order snapshots and cumulative cost), chooser time (including argument construction), combined planning and total elapsed time. Timing excludes initialization, compilation, and untimed correctness auditing. No disabled payload validation. Three repeats in every fresh cell, five-arm order rotated by seed+repeat and reversed on alternating repeats. Medians are calculated within cells, then paired ratios across cells; timings are host-specific and affected by Python, FFI, allocator behavior, CPU caching and competing load.

## Workload and parity

Inherited three-bank scaled synthetic payload geometry and KV reservation (CIM-14); single/mixed regimes, public exposed seeds 15001/15002/15003, new development seeds 16001/16002/16003, capacities 64/128/256/384 KiB with 4 KiB bypass scratch. 24 exposed cells (audit only), 24 fresh cells (audit and timing). The fresh cells share traces across capacities, not independent population samples. The KV bytes reserve capacity logically; no KV tensor is allocated. Copy bytes count completed buffer assignments, not actual bus traffic or verification reads.

96 untimed audited replays across the two policies (1,400 guard prediction steps and 1,400 LRU prediction steps). Every optimized reference output and incremental cost matches the original list oracle, with running occupancy checked against an independent sum. Every compiled guard plan equals the full original Python Plan object (including operation order) in the guard audits. 360 timed replays (11,160 predictions) across five arms, three repeats, 24 fresh cells; all deterministic rows match their untimed audit, including boundary byte ledgers, decision counts and copy chunks. Total 456 replays / 13,960 prediction steps. Both prior cohort deterministic hashes exactly match the original CIM-15 fresh hashes.

Fresh byte totals: LRU 100,050,476, each guard 76,684,448. Equal-cell mean relative reduction 26.3885%, wins/ties/losses 18/6/0. No successful-boundary byte, capacity, payload or reference inclusion violation.

## Fresh timing results

| Comparison | Reference median ratio | Chooser median ratio | Planning median ratio | Wall median ratio |
|---|---:|---:|---:|---:|
| Fast compiled / slow compiled |0.090778|0.983548|0.332327|0.602162|
| Fast LRU / slow LRU |0.084121|0.947655|0.172713|0.606544|
| Fast compiled / fast Python |0.982854|0.748683|0.762260|0.937036|
| Fast compiled / fast LRU |1.014930|4.399903|2.824343|1.140725|
| Fast Python / fast LRU |1.041578|6.297041|4.031356|1.306944|

Fast compiled / slow compiled planning range 0.191082-0.912993; wall range 0.284656-0.968845. Fast compiled / fast LRU wall range 0.666196-2.171788. Optimized compiled vs optimized Python is faster in 22/24 wall and planning cells. Both LRU implementations use the same real payload executor; optimizing the reference speeds up both. No claim that the current optimized controller is generally faster than LRU.

Sum of per-cell median times (ms; nested counters are not additive, separate medians may not sum exactly):

| Arm | Reference | Chooser | Planning | Preflight | Execution | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Slow LRU |806.589|64.897|870.471|76.707|524.601|1482.144|
| Fast LRU |51.033|62.741|114.125|74.126|519.565|721.328|
| Slow compiled |801.762|263.978|1069.140|69.210|390.252|1540.546|
| Fast Python |50.367|376.924|429.174|64.895|381.165|880.353|
| Fast compiled |49.741|255.217|305.947|67.979|390.709|774.214|

Fresh group-wise median paired ratios:

| Regime | Budget KiB | Fast/slow compiled planning | Fast/slow compiled wall | Fast compiled/fast LRU wall | Fast compiled/fast Python wall |
|---|---:|---:|---:|---:|---:|
| Single |64|0.328981|0.608787|0.793670|0.950460|
| Single |128|0.282248|0.456793|0.792326|0.939878|
| Single |256|0.785606|0.876406|1.904757|0.975612|
| Single |384|0.894795|0.947780|1.931751|1.004934|
| Mixed |64|0.365946|0.669241|0.995441|0.934194|
| Mixed |128|0.341943|0.597735|1.157946|0.923877|
| Mixed |256|0.193098|0.360791|1.136340|0.832196|
| Mixed |384|0.233965|0.331544|1.242550|0.711245|

Single-bank full-fit cells have no transfer saving but still pay the guard's planning cost. A cheap exact zero-load path is the next promising target: when current resident bytes fit the new capacity, every current request hits and current residency covers the next reference set, actual LRU has zero cost and preserves all resident bytes. Any other zero-cost candidate can only keep or discard existing bytes, so cannot beat actual LRU on resident bytes; its name wins the original tie. Test this fast path against the original full Plan and preserve full payload verification. This avoids speculative changes in the decision rule. The remaining measured cost of the chooser includes Python marshaling, count aggregation, native computation and rebuilding the Plan object; their separate costs are not yet measured.

## Verification and reproduction

Local Linux x86_64 Python 3.13.5, pytest 9.0.2, GCC Debian 14.2.0-19. Reconstructed the original three source files and original CIM-14/15 test files from GitHub and checked each Git blob and SHA-256 against their pinned hashes. C build with -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared passed. New tests passed twice after iterable validation improvement, and the combined reconstructed CIM-14/15/16 suite passed 15/15 in 2.99 s. New exhaustive test covers 20,736 request/capacity words and 82,944 boundaries, 640 randomized multi-request/empty-request transitions over five inventories, invalid input and copied geometry, and five-arm actual payload parity at two mixed-model capacities. Compileall passed. Full checkout blocked (Git CLI: Could not resolve host: github.com); local Ruff attempted and failed to start (No module named ruff). Parent exact-head hosted CI [47834820159](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47834820159) passed 823 tests, 20 skips, Ruff green. Current hosted CI status separate. New sanitizer rerun not performed; unchanged CIM-15 C library was previously UBSan-qualified.

All four bounded shards completed (single-prior 1.44 s / 98216 KiB RSS, single-fresh 4.90 s / 98452 KiB, mixed-prior 3.56 s / 99088 KiB, mixed-fresh 16.52 s / 99112 KiB; exit 0). These are process measurements, including audits, setup and output. Raw generated runs stay outside Git under AGENTS.md; report, code, tests and source manifest are committed. Deterministic digest covers complete cell rows excluding timing fields and repeats, sorted-key compact JSON. Full receipt hashes are custody records (timings change).

| Shard | Audit steps per policy | Deterministic SHA-256 | Full receipt SHA-256 |
|---|---:|---|---|
| single-prior |200|a35cf42e3060cbc45dab99958cb69ea7568ccd1f6bbe5c89192eb1a48e2ccb9e|0620770142ab70f2b5c9e4123fb0bcae1a253325d2695e3c4f9440a8542700e9|
| single-fresh |224|b24df5a53f2786e569c996ff2a19196b8cb1d87854817ee2acad3c741e4bfa40|519c210a0883658ddc6988e2c77181428e48897e5505ae679871d11ef9b6346a|
| mixed-prior |456|47e501c6031f16e97d8f0b214f6a659e9d0ddd2020483da32bbcef2ba7a32542|e776c342dc1c220525735104a01b6d796470be1b47dad2e3ea40b78ae642e8f1|
| mixed-fresh |520|7b323e020640fc372d32649e18227600a7b97c763c3ed84df2d16881acb32a53|3e1eb77327266ce9d89fc841855d27507d9366c11ca73a5d8b2c2ab38c772137|

Combined deterministic SHA-256 e34c02ca2c447ac1daa5f652582c61b8475e3499baaf4df5b33327529a8341f3 (concatenate single-prior, single-fresh, mixed-prior, mixed-fresh row lists; remove timing fields; compact sorted JSON). Timing repetitions matched the deterministic audit; a separate full benchmark rerun was not performed.

From repository root:
```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM16_SHA256SUMS"
python -m pytest -q tests/test_cim14_native_transfer.py tests/test_cim15_compiled_planner.py tests/test_cim16_fast_reference.py
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared "$D/compiled_placement.c" -o /tmp/cim16.so
for regime in single mixed; do
  for cohort in prior fresh; do
    python "$D/fast_reference.py" --library /tmp/cim16.so --regime "$regime" --cohort "$cohort" \
      --out "/tmp/cim16-$regime-$cohort.json"
  done
done
```

Verdict: FAST_SHADOW_PARITY_PASS; PLANNING_GATE_PASS; OPTIMIZED_LRU_LATENCY_ADVANTAGE_UNESTABLISHED; NATIVE_GPU_UNQUALIFIED. Running occupancy, rotated timing order, explicit iterable validation, and stateless Plan materialization are engineering choices. No trained-model, accelerator, energy, real KV or asynchronous transfer claim. Next: zero-load exact fast path, separately time FFI/counting/plan emission, verify the zero-regret byte bound and exact decision parity, then qualify synthetic GPU transfers with actual local hardware before any checkpoint.
