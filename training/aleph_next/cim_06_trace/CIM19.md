# CIM-19: certified whole-inventory dispatch

2026-12-08. Parent [CIM-18](https://github.com/MoralityLabAI/DataGoblin/tree/56f5b878759b5c52c519bda1c06aab31cd72d801/training/aleph_next/cim_06_trace). Registered before execution at 8c55d498871d1c5f1fcbe856af9c6bd6a24fbd73. CPU engineering pilot using scaled synthetic weight payloads and modeled KV occupancy. No model checkpoint, GPU, real KV buffers, protected data, training or physical device energy measurement.

## Decision

PASS registered exact Plan/byte parity and certified-cell chooser reduction >=30%. On 12 certified fresh cells, median paired dispatch/persistent chooser ratio 0.294630 (70.5370% reduction), planning ratio 0.398416, wall ratio 0.760120 (23.9880% lower elapsed). All 12 certified cells are faster than persistent on chooser and wall. Dispatch/optimized LRU median wall ratio in certified cells is 1.041797 (4.1797% slower); three of 12 are faster. Whole-roster dispatch/LRU median wall ratio is 1.004573; 15 of 30 faster. Thus the direct path closes much of the full-fit control overhead, while the aggregate latency advantage over equally optimized LRU is unestablished on this roster. No deployment or accelerator claim.

## Certificate and implementation

Declare the complete set of allowed immutable request schedules before observing the workload. Define U as their tensor-ID union, W as sum of positive stored byte sizes over U, M as total modeled resident budget, S as separate scratch, K as admitted upper bound on live KV. A sufficient certificate is W <= M-S-K. Start with a cold actual cache and cold independent reference. Every accepted request tuple belongs to the declaration and every live KV value is within the bound and available budget. Consequently all requested tensors, including every previously resident tensor, fit throughout the session. There are no evictions, no bypasses and no recovery debt on the direct path.

At each boundary, the original actual_lru candidate loads every missing requested immutable tensor exactly once, then retains every previous resident tensor plus newly requested tensors. Every competitor must load each initially absent requested tensor at least once and can retain only a subset of those same tensors. Thus actual_lru attains minimum transfer cost and maximum possible final resident byte count; lexicographic tie-break selects actual_lru. This covers cold loads, repeated requests and empty requests as well as all-hit steps. Actual and reference order/cost coincide by induction. Direct path emits the original Plan with name actual_lru and the complete cap/hit/load sequence. The original CPUBackend preflight, verified buffer assignment, payload hit check, capacity and cumulative byte guard remain in place. The independent RunningLRU still executes every step; slow list oracle and original Python chooser are used in untimed audits.

Admission fixes the session route. Certified dispatch allocates no native planner context. Uncertified dispatch uses the original persistent planner from cold state with unchanged prepare/finish tickets and history semantics; no live switching or free adoption of shadow state. Both dispatch routes check declared request schedule and KV bounds before mutating shadow or actual state. Schedule tuple identity lookup retains strong references to the validated declaration; a distinct equal-valued tuple is validated for exact integer IDs before value membership. The declaration is immutable by trusted single-owner contract (Python fields are not a hardened immutable API). A later unauthorized request or excess KV fails before mutation; execution errors quarantine the session and inherited backend. No arbitrary concurrent mutation, asynchronous preemption, device bandwidth reservation, or transactional rollback claim. The fixed declaration cap of 64 schedules matches CIM-18 descriptor capacity. The certificate concerns logical stored weight and modeled KV bytes, not all host metadata or device memory.

## Workload

Inherited CIM-14 scaled three-bank synthetic tensor geometry, 128 granules and 129666 bytes/bank. Public fresh seeds 19001/19002/19003, single/mixed regimes, five budgets 64/128/256/384/512 KiB, 4096-byte bypass scratch. The complete legal schedule family is declared from bank identity and all depths 1/2/4; no future trace inspection. Single-bank union 129666 bytes; maximum modeled KV 44*(512+8-1) = 22836 bytes; minimum total certificate budget 156598 bytes. Three-bank union 388998 bytes; conservative maximum three simultaneous sessions gives KV bound 68508 bytes and minimum certificate budget 461602 bytes. Single-bank budgets 256/384/512 KiB and mixed-bank 512 KiB certify, as preregistered. Other budgets use persistent guard. The mixed 64 KiB declaration is deliberately conservative: its declared maximum exceeds available weight/KV budget, so cannot certify; all actual fresh events were feasible and checked individually. There are no omitted cells. Modeled KV reserves capacity without allocating real tensors.

Each of 30 cells has three audited replays (optimized LRU, persistent guard, dispatch), then three measured repetitions for each arm. Rotate/reverse arm order by seed/repetition. Each audit verifies slow reference order/cost, exact original Python guard Plan including every ordered operation, and persistent committed counts against independent last-eight history. All execution ledgers match, including transfer bytes, boundary state and decision names between guard arms. Timed repeats match audited deterministic rows. Setup measured separately; chooser includes envelope gate and commit, wall includes normal planning, preflight, copies and verification, and total includes setup plus wall. Library build, backing creation, untimed auditing and teardown are excluded from these measured ratios. Timing excludes hardware synchronization since the CPU interface is synchronous. Median paired ratios use within-cell medians, then median across cells. The six workload roots are crossed with budgets; no independent population or statistical claim.

Final sweep: 90 audited and 270 timed replays, 360 total. 990 prediction steps per arm for one full grid; 2970 audited and 8910 timed prediction steps, 11880 total. 326 steps on the certified dispatch route, 664 on the persistent route per grid. Guard plans: 473 actual_lru, 517 protected, zero fallback. Every certified step selects actual_lru.

| Subset | Cells | LRU bytes | Persistent/dispatch bytes | Mean cell savings vs LRU | Wins/ties/losses |
|---|---:|---:|---:|---:|---:|
| All |30|96827786|71237646|23.2915%|18/12/0|
| Certified |12|2333988|2333988|0%|0/12/0|
| Uncertified |18|94493798|68903658|38.8192%|18/0/0|

Completed buffer assignments are counted, not physical bus traffic. The certified route avoids chooser work where no byte saving is possible; all uncertified transfer savings are retained.

| Subset | Dispatch/persistent chooser | Planning | Wall | Setup+wall | Dispatch/LRU wall |
|---|---:|---:|---:|---:|---:|
| All |0.929816|0.912093|0.943180|0.947468|1.004573|
| Certified |0.294630|0.398416|0.760120|0.735620|1.041797|
| Uncertified |1.066386|1.014786|1.006338|1.006155|0.818661|

All-cell dispatch/persistent chooser ratio range 0.218417-1.210627, wall 0.637505-1.190176. Certified chooser ratio range 0.218417-0.336370, wall 0.637505-0.936113. Uncertified dispatch incurs envelope check overhead; median chooser ratio 1.066386 and median wall ratio 1.006338. It is faster than optimized LRU in 12/18 uncertified cells. Negative timing outcomes are retained.

| Regime | Budget KiB | Certified | Dispatch/persistent chooser | Dispatch/persistent wall | Dispatch/LRU wall |
|---|---:|---|---:|---:|---:|
| Single |64|no|1.080946|1.081461|0.770452|
| Single |128|no|1.071477|0.917690|0.485032|
| Single |256|yes|0.323824|0.783882|0.895046|
| Single |384|yes|0.306575|0.929636|1.101762|
| Single |512|yes|0.288205|0.773935|1.036660|
| Mixed |64|no|1.057315|1.001034|0.790338|
| Mixed |128|no|1.068708|1.125410|1.142180|
| Mixed |256|no|0.998135|0.980288|0.887839|
| Mixed |384|no|1.064064|1.011641|1.200054|
| Mixed |512|yes|0.223008|0.670383|1.038570|

Sum of cell medians (ms, nested timers/independent medians need not add exactly):

| Arm | Setup | Gate (included in chooser) | Reference | Chooser | Commit (included) | Planning | Preflight | Execution | Wall | Setup+wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU |2.840|0.461|64.937|84.636|0|149.587|110.042|616.949|895.091|898.261|
| Persistent |19.883|0.458|67.467|191.437|4.315|260.162|100.228|447.178|827.236|849.694|
| Dispatch |18.454|1.537|65.873|149.285|3.199|215.182|102.741|466.077|805.127|826.290|

## Verification and custody

Local x86_64 Linux CPU, Python 3.13.5, GCC C11 shared-library build -O3 -Wall -Wextra -Werror -fPIC -shared passed. The full inherited native_transfer.py and both C source files were reconstructed and matched pinned SHA-256 and Git blob hashes. Local import adapters contain exact source excerpts of PersistentPlanner, RunningLRU, compiled_planner constants and deterministic helper, each compared to the remote excerpt SHA-1 and byte length: PersistentPlanner e2d19988201e360d7902aa86e94a16b844ec284c (5578 bytes); RunningLRU f44bba9ee188ec9807665cc14ffb9bb36cd2de57 (1346); constants efe44ed9b398c36b35882e2a04687dd0680fe82d (204); deterministic helper 455341c1bab0675cbb23cc1d6be88b78e6eed134 (91). The committed new code imports the original full repository modules. Local test scope is this exact reconstructed execution path, not a full checkout or all inherited tests.

Six new tests passed in 1.06 s after the final input-validation fix. Includes 729 exhaustive certified traces/2187 boundaries, exact cold-load/repeated/empty Plan parity, rejected undeclared or malformed schedule/KV without state mutation, uncertified native parity, partial-copy quarantine with 2 actual bytes copied, and declared generator bounds. Compileall and Python <=120-character line audit passed. Initial sweep completed but review identified a malformed None input corner case in identity lookup; moved tuple type check before lookup, checked KV type before subtraction, and extended negative cases. Both complete final shards then reran, preserving both deterministic row hashes from the initial sweep; no timing equality asserted. Initial single/mixed process times 5.09/13.40 s; final 5.04/13.24 s, peak RSS 98864/99752 KiB, exit 0. No new sanitizer run; inherited C remains unchanged. Local full checkout blocked by Git DNS (Could not resolve host: github.com), local Ruff unavailable (No module named ruff). Parent CIM-18 hosted CI [47946455482](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47946455482) passed 836 tests, 20 skips, Ruff passed. New hosted CI separate. Raw generated runs and compiled binaries remain outside Git under AGENTS.md.

| Final shard | Deterministic row SHA-256 | Full receipt SHA-256 |
|---|---|---|
| Single |7e172963f143cdc76db5c87f134d1faf7c3abe6357fccdad6c8f53f3bd97de17|82c9a13be948629a61514bbc9bf846a075f2db98d3cf84edbe9ef3fdc3e2ebfa|
| Mixed |0b796ea62cad2e731d9e923e5d64d85965c69a3fa35d965df03bbd1762010768|a63486752402680a125c866fe8eeab2671ac34889927b08c9c50eb83c043c450|

Combined deterministic digest 55505dbe452e9f911bdfdbfd66cf94416a35189f58946316d262eb8b120144e7, concatenate single then mixed rows, exclude timings and timing_repeats, compact sorted-key JSON. Full receipt hashes include host-specific timings and are custody records only.

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM19_SHA256SUMS"
python -m pytest -q tests/test_cim19_inventory_dispatch.py
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared "$D/persistent_placement.c" -o /tmp/cim19.so
for regime in single mixed; do
  python "$D/inventory_dispatch.py" --library /tmp/cim19.so --regime "$regime" --out "/tmp/cim19-$regime.json"
done
```

## Next gate

Move beyond synthetic CPU planning. First qualify a bounded, operator-authorized local accelerator transfer executor on synthetic payloads: immutable backing, explicit allocation/scratch cap, device completion fence, completed-copy ledger, preflight rejection and fail-stop semantics. Compare CPU and device Plan/byte parity before timing. Include copy-only and full verification timings, backend allocation/copy counters, cold/warm regimes, and disclose any unmeasured physical counters. Do not infer device energy from logical bytes, do not auto-download a checkpoint, and keep real inference unqualified until operator-pinned checkpoint, true KV allocation, quantized-kernel parity and hardware resource limits are available. No new model training. Verdict: CERTIFIED_DISPATCH_PLAN_PARITY_PASS; CERTIFIED_CHOOSER_GATE_PASS; GENERAL_CPU_LATENCY_ADVANTAGE_UNESTABLISHED; GPU_UNQUALIFIED.
