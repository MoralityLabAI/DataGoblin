# CIM-06: native direct-A weight residency trace producer

2026-12-07. Engineering source/CPU fixture evidence only. Continuation of [CIM-05](https://github.com/MoralityLabAI/BPD/tree/fec14e4562b9cbb58944268b09b0f3e9a3bc02eb/research/workstreams/fusion-and-runtime/cim_05_constrained). The byte-level trace consumer is [CIM-02](https://github.com/MoralityLabAI/LoopedTransformers/tree/b02076e0f33f7923443d8d538d9084df7e59f579/research_gym/cim_02_trace_bridge), using the [CIM-01 core](https://github.com/MoralityLabAI/BPD/tree/ce263dcfe9dc42dae77f9490ed01d8b6c9fb2f2a/research/workstreams/fusion-and-runtime/cim_01_residency).

## Scope and exact source

Target the dense, weight-tied Aleph direct-A architecture documented in pre-trains/aleph-direct-a-10m-v2/README.md. Ten physical core blocks are visited twice; four shell/answer blocks once. Input embedding and readout share the same weight. This is a 999,352,320-parameter model, not a sparse MoE.

The CLI reads the four historical source blobs from the local Git object database at b078ab75274a2f95449b1daf99b80529049663e7 (PR 74) and checks their exact Git blob hashes before compiling only the named constructors and forward functions. The original runner and checkpoint remain unchanged. No checkpoint fetch, trainer launch, network service, paid compute or automatic weight download. The native loader requires an operator-provided local FP32 safetensors file, file SHA-256, CPU-time and address-space limits; strict state-dict loading. Use an outer wall-time limit and a local resource budget as well. Actual checkpoint key compatibility and full pinned checkout CLI remain unqualified.

The traced path calls the original functional block kernels (not generic module hooks). At every generated token it recomputes the full prefix, compares all logits against the original runner with remat=False and stops on any nonfinite or nonidentical result. The first prediction charges prefill; no persistent KV cache exists in this path. Each weight request is a whole contiguous immutable FP32 parameter storage granule. Embedding lookup charges the whole table, so this is logical residency accounting rather than actual gather traffic. Exact aliases use opaque IDs; pointers never leave the ledger. Reject partial storage, unaccounted parameters/buffers, BF16, training mode, wrong schedules, observed parameter replacement/version changes and invalid inputs. Version checks do not prove immutability against arbitrary memory modification. Activations are boundary output byte counts, not all intermediate reads/writes, allocator traffic, or bus measurements. No activation contents or token text serialized. The bridge clones storage IDs by pass group; this also splits the tied embedding/readout, not solely core weights. No MoE routing, quantization, speculation or incremental KV implementation here.

## Local results

Python 3.13.5, PyTorch 2.10.0+cpu, one thread, deterministic algorithms, seed 137, width 16, vocab 64, four query heads, one KV head, core FFN 70, prompt IDs [1,2,3,4], eight generated tokens. Actual pinned definitions were transferred as temporary excerpts: lengths and FNV-1a checksums agreed with the connector's source excerpts (schedule 173/73c6d9b4, Block constructor 709/503d5942, Aleph constructor 386/20f1a3dd, rotary 360/5be1579c, dense/norm/block_forward 1437/c7afa531, logits 1193/8f7ca7a9, sdpa_mask 684/3e791e08). This is an excerpt-based qualification, not a full checkout replay. No copied upstream source or generated run is committed.

Fixture: 56,336 unique parameters, 225,344 bytes, 128 storage IDs; 1,752 weight requests (3,125,760 logical bytes), 208 activation boundary events (111,360 bytes); 8/8 exact logit parity. No KV traffic in this recompute implementation. Node v22.16.0 ran the original hash-pinned CIM-02 bridge and CIM-01 core over the emitted trace. All cache capacities below use cold-start whole-granule LRU.

| Capacity bytes | Shared external bytes | Loop-cloned external bytes |
|---:|---:|---:|
| 0 | 3125760 | 3125760 |
| 65536 | 3097088 | 3125760 |
| 131072 | 3097088 | 3125760 |
| 262144 | 225344 | 3125760 |
| 524288 | 225344 | 390720 |
| 1048576 | 225344 | 390720 |

At 256 KiB the shared working set fits while the cloned footprint does not. These are hypothetical cache misses, not measured CPU or CiM bandwidth.

Full geometry tested on meta tensors (no numerical full-size forward, no allocation of real weights): 999,352,320 parameters; 3,997,409,280 unique FP32 weight bytes; 2,621,603,840 shared core bytes; 402,653,184 embedding bytes; 7,021,666,304 whole-granule logical weight bytes requested per full-prefix prediction. The existing loop-clone convention also yields 7,021,666,304 distinct address bytes. This is shape accounting, not quantized storage, KV/activation capacity, performance or energy.

Direct API fixture identity digest a27d8358155f8d3bfb4950f204719a441484435bfdbd1f2fab26831fb2f89032 (random parameters, not a trained checkpoint); output-token digest 0449e3aea4b6e53960b5b7ae31194050450d09f0dfa183dcf897b0d144f87588. Temporary direct-API fixture trace SHA-256 b0eb93e4230663f4444e83d9f81e4485e9011846ef54202349176dec55acf3a2; bridge receipt SHA-256 c3a33327611abcac2a6280af3f3b2bfa7ccee9c80649961df88bdf5c4a18221a. CLI adds source/fixture metadata, so its trace hash will differ; event totals should agree. Reproduce traces locally; do not commit generated runs or native weights.

## Test status and limitations

- Local pytest: 12 passed (2.36 s), including exact parity/replay identity, bounds, dtype, alias, mutation, extra parameter, wrong schedule, changed logits, full geometry meta.
- Local Python compileall passed. Standalone Node bridge execution passed. Source code hashes are in SHA256SUMS.
- Git checkout unavailable in this container: git ls-remote failed with Could not resolve host: github.com. Repository-wide pytest therefore not run. Ruff unavailable (executable not installed); no lint-pass claim. Full historical Git-blob loader and full native checkpoint load/forward not executed. Hosted CI not observed at publication.
- Unit: one randomly initialized model fixture. No independent trained model/task roots, no causal task endpoint, no sham floor or power claim; EvalMath strict causal preflight inapplicable to exact parity/finite accounting. All results are developmental. No native task accuracy or hardware energy evidence. No protected cohorts accessed. Verdict SOURCE_AND_MINIATURE_KERNEL_FIXTURE_ONLY.

## Local replay and native handoff

From the DataGoblin checkout with the historical commit available in its local Git objects:

```sh
D=training/aleph_next/cim_06_trace
(cd "$D" && sha256sum -c SHA256SUMS)
CIM06_SOURCE_REPO="$PWD" python -m pytest -q "$D/test_trace.py"
python "$D/run_cim06.py" --source-repo "$PWD" --fixture --steps 8 --out /tmp/cim06-fixture.json
# Set CORE and BRIDGE to the exact files from the commit-pinned CIM-01/CIM-02 links above.
node "$BRIDGE" "$CORE" /tmp/cim06-fixture.json 0 65536 131072 262144 524288 1048576
```

Native run: operator must provide verified local native/model.safetensors (not expanded Llama or GGUF). The historic 10M release reports SHA-256 2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8; use the actual approved checkpoint hash and confirm file format. Start with a single generated token on public synthetic input. Example caps are operator choices, not measured requirements; no paid accelerator.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 600 python "$D/run_cim06.py" \
  --source-repo "$PWD" --checkpoint "$LOCAL_NATIVE" --checkpoint-sha256 "$CHECKPOINT_SHA" \
  --address-space-gib 16 --cpu-seconds 540 --prompt-ids '[1,2,3,4]' \
  --steps 1 --out /tmp/cim06-native.json
```

Record the actual checkpoint hash, code hashes, exit status, peak RSS and exact command; replay the resulting event ledger with the CIM-02 bridge, initially across 0, 2, 4 and 8 GiB capacity. If strict load, parity, limits or replay fails, stop and preserve the failure. No confirmation or native performance claim until this passes. Follow with cold/warm and incremental KV implementation, matched accepted-token work and real hardware counters. Sparse expert traces require a different adapter; no MoE inference from this dense checkpoint.
