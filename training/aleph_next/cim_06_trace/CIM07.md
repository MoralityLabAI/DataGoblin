# CIM-07: incremental visit-local KV decoding

2026-12-07. Engineering qualification, one randomly initialized miniature Aleph fixture. Continuation of [CIM-06](https://github.com/MoralityLabAI/DataGoblin/tree/a59899d1a1dbb25c3f4a60bc72aa225dbda74209/training/aleph_next/cim_06_trace). Uses the original [CIM-01 cache simulator](https://github.com/MoralityLabAI/BPD/tree/ce263dcfe9dc42dae77f9490ed01d8b6c9fb2f2a/research/workstreams/fusion-and-runtime/cim_01_residency) and [CIM-02 replay bridge](https://github.com/MoralityLabAI/LoopedTransformers/tree/b02076e0f33f7923443d8d538d9084df7e59f579/research_gym/cim_02_trace_bridge).

## Design

Use the same pinned direct-A schedule (24 logical visits, 14 physical blocks) and original FP32 norm, rotary and dense functions. Implement causal attention on new query positions only, retaining compact K and V in preallocated tensors for each logical visit. Shared physical weights do not imply shared KV states: both visits of every recurrent block own distinct buffers. The first prediction includes prefill; subsequent predictions append one new context token. Attention reads the populated compact K/V prefix, expanding groups only for the temporary attention computation. Last-position readout only; no speculative decode or batching.

At each prediction the validation run also calls the original full-prefix runner. Reject nonfinite logits, absolute last-logit error above 2e-5 or any greedy token disagreement. The reference forward is outside the cached trace, so the work counters describe the cached algorithm, not total validation work. Ledger weight events are identical in identity, size and loop grouping to CIM-06; the KV events record append writes and one logical compact-prefix read per visit. This is an accounting convention; expanded temporary GQA tensors, copies, allocator effects, intermediate activations, cache hierarchy contention and actual bus transactions are not covered. Boundary outputs count tensor bytes, not measured memory transfers. The entire embedding table is charged per request. The existing CIM-02 consumer sums KV separately and simulates only the weight cache; it does not model shared capacity with KV or its physical traffic. The cloned-address comparison also splits tied embeddings across loop groups.

## Local CPU results

Python 3.13.5, PyTorch 2.10.0+cpu, deterministic algorithms, one thread, exact previously checked CIM-06 source excerpts, fixture seed 137 and 56,336 FP32 parameters. 5 prompt/decode cases on the same fixture (77 generated tokens total); not independent trained model or task roots. All token sequences matched. Worst absolute last-position logit error 1.1920928955078125e-6, below 2e-5.

| Prompt / output tokens | Reference block-token positions | Incremental positions | Reference attention pairs/head | Incremental pairs/head | Reserved KV bytes |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 24 | 24 | 24 | 24 | 768 |
| 4 / 8 | 1440 | 264 | 11808 | 1728 | 8448 |
| 8 / 4 | 912 | 264 | 8784 | 2256 | 8448 |
| 4 / 32 | 14976 | 840 | 357504 | 15264 | 26880 |
| 96 / 32 | 85632 | 3048 | 9613440 | 304512 | 97536 |

Pairs/head counts dense attention matrix entries including masked prefill entries, summed over 24 visits, not FLOPs or elapsed time. Reference projection work scales as sum of prefix lengths, whereas incremental projection work is prompt length plus output length minus one. The 96/32 case reaches the bounded input-plus-output cap of 128. No actual checkpoint was loaded.

The 4/8 case emitted 2344 events: 1752 weight requests (3125760 bytes), 208 boundary activation outputs (19648 bytes versus 111360 in full-prefix), 192 KV append writes (8448 bytes), 192 compact KV reads (46080 bytes). Weight-request sequence matches CIM-06 exactly. Node v22.16.0 replay passed; shared/cloned external weight bytes at capacities 0, 65536, 131072, 262144, 524288, 1048576 are respectively 3125760/3125760, 3097088/3125760, 3097088/3125760, 225344/3125760, 225344/390720, 225344/390720. KV total 54528 bytes stays outside those LRU counters.

Fixture parameter identity a27d8358155f8d3bfb4950f204719a441484435bfdbd1f2fab26831fb2f89032; 4/8 output token digest 0449e3aea4b6e53960b5b7ae31194050450d09f0dfa183dcf897b0d144f87588. Temporary direct-API trace SHA-256 6459db5cf680d6f368fbfffd260bca8b9289287afd7dcb1b0f32f03bce582f3f; replay SHA-256 5af44786de5888371d08f0c95455d5ad9263cc9a13d5a2b4b7659d5a7308ba0d. CLI adds provenance metadata, so byte hashes differ; discrete event totals should agree on replay. Raw runs remain local in accordance with AGENTS.md.

## Full-size geometry estimate

The existing 1B direct-A geometry has four KV heads, head dimension 128 and 24 logical visits. Compact FP32 KV capacity is 24 * 2 * 4 * 128 * 4 = 98304 bytes per context position (96 KiB). At 2048 positions this is 192 MiB. Ideal BF16 storage would halve this to 96 MiB, but BF16 decoding is not implemented or qualified here. The current CLI caps prompt+steps at 128; 2048 is shape accounting only. Weight sharing reduces unique weights, not the number of logical KV buffers. No inference about physical watts, quantized parity or throughput.

## Replay and verification

Local pytest: 23 passed in 6.15 seconds (12 prior CIM-06 tests and 11 new tests), including five token-parity cases, exact independent KV byte formulas, matched weight-request sequence, nonaliasing logical KV slots, out-of-order and overcapacity writes, invalid prompt lengths and modified reference rejection. Python compileall passed. Node replay passed. The source uses the exact CIM-06 test excerpt seam; full historical checkout loader remains unqualified because Git CLI DNS failed (`Could not resolve host: github.com`). Repository-wide pytest not run; Ruff unavailable. No hosted completion claimed. All native weights, generated traces and private data stay out of Git. No GPU or paid compute. No mechanism or quality evaluation claim; exact fixture accounting and numerical parity are the evidence tier. Verdict MINIATURE_INCREMENTAL_FIXTURE_PASS, NATIVE_UNRUN.

From a local DataGoblin checkout containing the pinned historical source Git objects:

```sh
D=training/aleph_next/cim_06_trace
(cd "$D" && sha256sum -c CIM07_SHA256SUMS)
CIM06_SOURCE_REPO="$PWD" python -m pytest -q "$D/test_trace.py" "$D/test_incremental.py"
python "$D/trace_incremental.py" --source-repo "$PWD" --fixture --steps 8 --out /tmp/cim07-fixture.json
# CORE and BRIDGE point to the pinned source files from CIM-01 and CIM-02.
node "$BRIDGE" "$CORE" /tmp/cim07-fixture.json 0 65536 131072 262144 524288 1048576
```

For native run, use the same local authorized FP32 native/model.safetensors and verified file hash as CIM-06. First run CIM-06 and CIM-07 with one token, then a short 8-token decode. This is a validation double execution, not a latency benchmark. Hard outer wall timeout and resource caps required; example values below are operator-selected limits, not measured RAM/time needs:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 600 python "$D/trace_incremental.py" \
  --source-repo "$PWD" --checkpoint "$LOCAL_NATIVE" --checkpoint-sha256 "$CHECKPOINT_SHA" \
  --address-space-gib 16 --cpu-seconds 540 --prompt-ids '[1,2,3,4]' \
  --steps 8 --out /tmp/cim07-native.json
```

Stop on any load, parity, resource or replay failure and retain the exact error. Report native file SHA, source hashes, output parity, caps, peak RAM, per-kind logical traffic and exit status; do not commit checkpoint or generated run. Once validated, isolate single-path inference timing from parity checks, profile true counters, and develop quantized paths and combined weight/KV admission. Do not extrapolate synthetic routing studies to the dense direct-A model.
