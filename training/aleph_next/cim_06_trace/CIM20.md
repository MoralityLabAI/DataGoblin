# CIM-20: fenced tensor transfers and verification accounting

2026-12-08. Parent [CIM-19](https://github.com/MoralityLabAI/DataGoblin/tree/814000fcdce36b700709aae3e514e6c78231efa1/training/aleph_next/cim_06_trace). Registration committed at 2a41966ade98c201b94cba37040af2c5c1c63d3a before execution. CPU tensor engineering qualification. No model checkpoint, model computation, real KV buffers, GPU, protected data, training or physical energy measurement.

## Decision

PASS the registered CPU payload, placement/byte parity and failure-behavior gate. Actual PyTorch CPU uint8 buffers were allocated, copied, read back and verified. CUDA is UNQUALIFIED: installed PyTorch 2.10.0+cpu, zero CUDA devices, MPS unavailable, no nvidia-smi/nvcc. No CUDA transfer, event timing, allocator peak or energy result. The source is an explicit opt-in WSL/Linux local CUDA harness for subsequent operator execution, not a GPU performance claim.

## Transfer interface and guarantees

TensorBackend subclasses the original CIM-14 CPUBackend, retaining its operation-list preflight and generation/capacity/receipt checks. Immutable bytes are copied into private host uint8 tensors; CUDA mode pins them. Resident tensors have actual device storage; bypass copies use a fixed-size device scratch buffer and verification uses a separate fixed-size host readback buffer. Copy chunks are at most scratch bytes, with distinct allocations and synchronous single-owner execution. Each submitted copy is charged against a shared allowance before submission. Count completed demand and readback bytes only after copy and fence return successfully. CPU copy is synchronous and fence is a no-op; CUDA uses nonblocking copy_ with pinned CPU memory and device-wide synchronize after each chunk. This conservative implementation provides no overlap and its CUDA path remains untested. Timing measures host-observed copy submission and fence calls, not GPU event durations.

The original weight bound applies to completed demand bytes at successful prediction boundaries. Verification readbacks are additional real buffer assignments: all mode verifies every request, including hits; loads mode verifies loads and bypasses but trusts immutability on subsequent hits. Both use full equality with private host payload, no checksum shortcuts. In all mode readback equals logical requested payload bytes independently of placement; in loads mode readback equals demand bytes. Combined copy counts omit host initialization copies, allocator zeroing, cache-line behavior, and physical memory traffic. No guarantee about arbitrary physical traffic or verification costs.

Preflight rejects stale/cancelled generation, malformed operation receipt, excess capacity and insufficient combined I/O allowance before mutation. A simulated failure after submitting a chunk but before recording its fence leaves that chunk as attempted/unconfirmed, poisons the backend, retains counters, and prevents further execution. Injection is a software completion-accounting test (CPU copy itself is synchronous); it is not a hardware DMA failure measurement. No rollback or asynchronous sharing. Actual CUDA fence/driver errors have untested cleanup semantics; discard a failed session/process and do not retry in place. Receipt files are written only after successful benchmark completion; failed runs may leave empty output files, and in-memory fault counters are tested locally rather than persisted as a failure journal.

This uses the original Python CIM-14 chooser and list reference in both timed arms, not the optimized C18/C19 planner. That choice isolates a matched executor comparison and independently audits the original operation sequence using the same immutable Plan on the bytearray executor. Integration with the persistent native controller is a later engineering step. CPUBackend and its source are unchanged.

## Workload

CIM-14 scaled three-bank geometry (388998 weight bytes total), synthetic deterministic repeating-byte payloads, logical KV reservations, 4096-byte device bypass scratch and 4096-byte host verification scratch. Public seeds 20001/20002, single/mixed regimes, budgets 64/128/256 KiB including device scratch, 12 cells. 384 prediction boundaries per policy per grid. For each cell and policy audit the full tensor operation plan against the original bytearray executor: execute the same Plan separately and compare final resident order, used bytes and cumulative demand bytes. Check the independent LRU shadow, zero-debt reference subset and capacity at every successful boundary. Then three rotated/reversed repetitions for each policy/verification arm, all deterministic ledgers equal audit; all repeated non-timing receipt fields match. 24 audited tensor replays (768 steps) and 144 timed tensor replays (4608 steps), total 168 tensor replays/5376 prediction steps; plus 24 bytearray audit replays, and separate microbenchmark. Both timed modes preserve the same plan/placement/byte ledger. Each cell has shared traces across policies and capacities; no independent population inference.

## Results

Per full 12-cell grid, completed copies (bytes; each arm has same deterministic count for all three repetitions):

| Arm | Demand | Readback | Combined | Demand submissions | Readback submissions | Resident allocations |
|---|---:|---:|---:|---:|---:|---:|
| LRU all |59378310|96134688|155512998|59493|95580|58098|
| Guard all |45664716|96134688|141799404|41465|95580|18194|
| LRU loads |59378310|59378310|118756620|59493|59493|58098|
| Guard loads |45664716|45664716|91329432|41465|41465|18194|

Demand saving 26.9788% mean per cell, 23.0953% aggregate, 10 wins/2 ties/0 losses. Combined mean per-cell saving 10.2013% all and 26.9788% loads; aggregate saving 8.8183% all and 23.0953% loads. No successful-boundary byte, capacity or payload violation. Maximum resident weight payload 254464 bytes. Counts exclude setup allocations (fixed scratch and private host backing). Total submitted across all audited and timed workloads, including verification: single 458791364, mixed 1360716400; microbenchmark 114081792; combined 1933589556 bytes across three separate processes. These counts do not represent actual DRAM or PCIe traffic.

| Regime | Budget KiB | Mean demand saving | LRU demand bytes (2 seeds) | Guard demand bytes | Full readback bytes per arm | Guard/LRU wall all | Guard/LRU wall loads |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single |64|26.9078%|9205420|6804560|9675436|0.831510|0.726705|
| Single |128|74.3702%|4953420|1176026|9675436|0.886769|0.672581|
| Single |256|0%|259332|259332|9675436|1.101766|1.239842|
| Mixed |64|10.3059%|22251956|20070242|22369460|0.926583|0.854345|
| Mixed |128|11.5539%|12727476|11250818|22369460|1.053620|1.055959|
| Mixed |256|38.7348%|9980706|6103738|22369460|0.984449|0.936685|

Median paired guard/LRU wall ratio all 0.954714 (range 0.830698-1.128342), loads 0.874877 (range 0.596785-1.287285); 8/12 cells faster in each mode. Median paired loads/all ratio for LRU 0.879871 (11/12 faster), guard 0.795696 (12/12 faster). The two full-residency single-bank cells and mixed 128 KiB cells regress in both modes. Timing uses medians of three within-cell runs, then paired ratios; no registered speed target or promotion. CPU-specific, no extrapolation to CUDA/CiM.

Sums of per-cell timing medians, ms (nested and independently measured medians need not add exactly):

| Arm | Setup | Planning | Preflight | Allocate | Demand copy | Demand fence | Readback copy | Readback fence | Equality verify | Execute | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU all |5.203|422.032|42.201|72.260|89.843|22.913|129.787|35.823|144.343|1287.893|1756.241|
| Guard all |5.076|551.462|34.719|25.887|60.488|15.610|131.321|35.170|141.622|1107.224|1694.553|
| LRU loads |5.106|410.544|37.796|73.138|89.992|22.229|79.185|21.924|89.591|1040.151|1491.940|
| Guard loads |5.247|541.851|31.873|25.468|61.752|15.728|54.694|15.120|64.958|754.207|1332.699|

Microbenchmark: one full-size load and readback, fixed scratch equal to payload, one warmup and five measured repeats per size, median microseconds. Allocation excludes setup/scratch and may be lazily backed by the OS; copy and equality separately timed.

| Payload | Allocate | Demand copy | Demand fence | Readback copy | Readback fence | Equality | Execute |
|---|---:|---:|---:|---:|---:|---:|---:|
|4 KiB|1.492|2.154|0.541|1.573|0.511|3.996|26.130|
|64 KiB|1.241|2.934|0.481|2.644|0.451|43.946|63.436|
|1 MiB|3.055|176.908|0.892|161.785|0.921|713.890|1127.016|
|8 MiB|4.567|2109.964|3.505|2229.395|3.465|5702.431|10077.813|

CPU fence is a no-op function call; the number is host instrumentation overhead, not device synchronization latency. Equality verification is a significant CPU cost. No measured memory bandwidth claim.

## Verification and reproduction

Linux x86_64 Python 3.13.5, torch 2.10.0+cpu, pytest 9.0.2. Exact inherited native_transfer.py reconstructed locally, Git blob 8aa338764a6a381a17d3b8126cdaea5d1631ac30 and SHA-256 match prior manifest. Six new targeted tests passed in 1.36 s: completed/attempted and hit/bypass accounting, stale/capacity/malformed/allowance rejections before mutation, simulated demand and readback uncertain completion and poison, resident payload corruption, 729 exhaustive three-request/capacity traces in both modes (4374 tensor boundaries plus bytearray parity), explicit CUDA authorization/unavailability. Compileall and <=120-character line audit passed. CLI negative checks exit 2 without authorization and exit 1 with explicit unavailable cuda:0; no receipt created in those checks. Streaming tool session unavailable; three blocking shards exited 0. Process time / peak RSS KiB: single 8.07 s /262164, mixed 19.63 s /265284, micro 2.64 s /300236. Repeated deterministic ledgers checked inside benchmark; no separate full sweep rerun. Local full checkout blocked by Git DNS; local Ruff unavailable (No module named ruff). Parent CIM-19 exact-head hosted CI [47954595450](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47954595450): 842 passed, 20 skipped, Ruff passed. Current hosted CI separate. The optional torch tests skip if torch is absent. Raw receipts and binaries stay outside Git.

| Shard | Deterministic SHA-256 | Full receipt SHA-256 |
|---|---|---|
| Single |eb1e9ca032befc6736453b33df0b1647af82d269cf2ec1b9fc41df7a90e797db|84b9c6089b0854981c60efb0306d69a8ce4fba519a6856938c4b13fa7d67b4b4|
| Mixed |c97400a443307795df9a2ef6c0d146c7f509b9273b19843d70c7b21d4c26fad6|d7ed527d745cbff1df53f8b21a5c926964406d9fe92aaef03fdf5da84f942ca1|
| Micro |timing only|19fa3c7ba5654e963905314a4e880878011b5a836dd18d57e6bb65e11e83035e|

Combined deterministic digest db0c21d1f18626176bbceb5b7a16c52c90cfee8174aa7c41fd1ad46b7075c8a7 (single then mixed rows, remove keys ending _ns within arms, compact sorted JSON). Timing hashes are custody records only.

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM20_SHA256SUMS"
python -m pytest -q tests/test_cim20_device_transfer.py
for regime in single mixed micro; do
  python "$D/device_transfer.py" --device cpu --max-io-mib 4096 --regime "$regime" --out "/tmp/cim20-cpu-$regime.json"
done
```

## Operator-authorized local CUDA handoff

Fresh WSL/Linux CUDA-enabled PyTorch process, no checkpoint downloads, no training. Verify intended CUDA device and free memory locally first; start with synthetic micro only. Example commands use 128 MiB PyTorch caching allocator cap, 256 MiB submitted-copy allowance, 60 CPU seconds and 120 wall seconds, outer timeout 125 seconds. Both caps and selection must be authorized by operator. The caching allocator fraction and memory_reserved check constrain only this PyTorch allocator, not CUDA context/driver memory, other processes, host pinned allocations, or total physical VRAM; the host process needs its own OS resource controls where required. Each completed receipt records allocator peaks and device name. This is a synthetic test path, with a deliberately synchronous device-wide fence, no asynchronous concurrency guarantee, no GPU kernel and no real KV. Treat any failure as stop/review; do not automatically increase resource limits. Run micro first, then single/mixed separately with explicit allowances sized for the registered traces (single submitted <512 MiB, mixed <1536 MiB). Use fresh output names; keep receipts outside Git until sanitized summary and manifest. No hardware experiment was run here.

```sh
timeout --kill-after=5s 125s python "$D/device_transfer.py" --device cuda:0 --allow-cuda \
  --cuda-allocator-mib 128 --max-io-mib 256 --cpu-seconds 60 --wall-seconds 120 \
  --regime micro --out /tmp/cim20-cuda-micro.json
```

Compare successful synthetic GPU receipts against CPU deterministic bytes and boundary ledgers before interpreting timing. If transfer parity passes, measure batched/pinned transfer granularity and CUDA event timings, qualify failure completion and allocation behavior, integrate the unchanged persistent planner, and only then consider real KV/quantized kernel parity and a separately authorized pinned checkpoint. Verdict: CPU_TENSOR_PAYLOAD_AND_ACCOUNTING_PASS; CUDA_HARNESS_UNRUN; NATIVE_INFERENCE_UNQUALIFIED.
