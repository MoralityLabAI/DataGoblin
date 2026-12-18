# CIM-08: joint resident weight and KV allocation

2026-12-07. Deterministic storage/traffic accounting, not a hardware benchmark or native quantized inference experiment. Builds on [CIM-07 at 66230cc2](https://github.com/MoralityLabAI/DataGoblin/tree/66230cc2ea82254c0ad5c3d7b7f7bb4b82c4db55/training/aleph_next/cim_06_trace).

## Model

The direct-A geometry has 999,352,320 physical parameters, tied input/output embeddings, 14 physical blocks, 24 logical visits. Weights use whole-tensor LRU residency, with oversize misses bypassing the resident pool. The idealized matrix formats are FP32 or packed INT4/INT8 with two-byte group-64 scales; norms stay FP32. No zero points, padding, alignment, extra format headers, dequantization buffers, or other metadata are modeled. Compact KV uses 4 heads x 128 dimensions x 2 tensors per visit, with hypothetical 16-bit or FP32 storage. Logical visits have separate KV.

Enumerate a fixed pin count 0..24, with identical per-visit KV costs. Static reserves final pinned capacity from the first prediction; grow reserves current capacity at prediction boundaries and evicts LRU weights if needed. Unpinned KV streams each compact prefix from external memory and writes each append externally. Pinned KV has no backing traffic. No migration, prefetch, cross-request reuse, adaptive pin selection, transient workspace, bandwidth contention, concurrency, or transfer/compute timing. This is a resident-pool capacity, not total device memory. The first prediction includes the prompt. Context denotes final processed prefix; prompt = context - 31 for 32 accepted predictions.

## Results

200 grid cells (four precision pairs, five contexts, five distinct rounded capacity choices per context/precision, two reservation modes); 5,000 candidate pin-count replays. Selection minimizes total external bytes with ties favoring more pins, using the known final horizon. Results are exact within this restricted policy family. At all 100 paired grid points the optimal byte count was identical for grow and static.

2,048-token context, 32 predictions, INT4 weights with scales and FP32 norms, 16-bit KV:

| Resident budget MiB | Best pinned visits | Best total external bytes | All-stream total | All-pin total |
|---:|---:|---:|---:|---:|
|507|0|3828621312|3828621312|17049059328|
|523|4|3279036416|3828621312|17049059328|
|539|8|2729451520|3828621312|17049059328|
|571|16|1630281728|3828621312|17049059328|
|603|24|531111936|3828621312|531111936|

At 571 MiB, the enumerated hybrid saves 10.46x external bytes versus reserving all KV (90.44% fewer bytes) and 2.35x versus streaming all KV. At 603 MiB, all weights and KV fit, so the only modeled external traffic is the compulsory cold weight load. This does not imply zero runtime traffic. The thresholds are ceil((unique weight bytes + full KV bytes)/2^20):

| Weight bits | KV bits | Weight bytes | KV bytes at context 2048 | Full-fit MiB |
|---:|---:|---:|---:|---:|
|4|16|531111936|100663296|603|
|4|32|531111936|201326592|699|
|8|16|1030758400|100663296|1080|
|32|32|3997409280|201326592|4005|

The precision layouts and capacity grid were chosen for this engineering experiment, not based on an observed accelerator or actual quantized checkpoint. No energy, throughput, task accuracy, native memory-bus, or silicon claim. The next experiment should replace the idealized byte model with real quantized kernel storage and transfer counters, then test online allocation under changing context and actual scratch requirements.

## Reproduction and verification

From repository root:

```sh
D=training/aleph_next/cim_06_trace
sha256sum -c "$D/CIM08_SHA256SUMS"
python -m pytest -q tests/test_cim08_residency.py
python "$D/residency.py" --out /tmp/cim08-no-fixture.json
# For byte-identical recorded receipt, use the CIM-07 direct-API miniature fixture
# trace with SHA-256 6459db5cf680d6f368fbfffd260bca8b9289287afd7dcb1b0f32f03bce582f3f.
python "$D/residency.py" --fixture "$CIM07_FIXTURE" --out /tmp/cim08-replay.json
sha256sum /tmp/cim08-replay.json
```

The trace is regenerated using the earlier pinned source and fixture settings; raw traces and generated runs are excluded from Git under AGENTS.md. A CLI trace with extra metadata can have a different input hash but the same validated ledger. Local Python 3.13.5 run: 491 accounting checks passed; the constructed miniature sequence exactly matched 1752 weight requests with 128 unique aliases and 384 KV events with independent read/write totals. Three new pytest tests passed. The 200-row receipt and independent repeat were byte-identical, SHA-256 1b4072903bfe0b203b88de3e4cbbf45e0f05d635bf99ed61feda77907b629397. CPU sweep wall time 4.75 s, peak RSS 98060 KiB (tool-host measurement, not model performance). Prior CIM-06/07 fixture tests rerun after formatting fixes: 23 passed in 6.39 s. Compileall passed. Full checkout and local Ruff unavailable (Git DNS and missing Ruff). Prior hosted run had 803 passes, 20 skips, and five Ruff findings in our files; changes address those exact findings, with prior commit-pinned manifests preserved. Latest hosted CI needs separate confirmation. No native checkpoint, no GPU, no protected data, no paid compute.

CIM08_SHA256SUMS is the current checkout manifest. Earlier SHA256SUMS and CIM07_SHA256SUMS remain historical records tied to their original pinned commits. Formatting-only edits to four older source files change their hashes; they do not modify the earlier numerical results. 
