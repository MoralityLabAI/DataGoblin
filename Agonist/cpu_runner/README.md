# Aleph threaded CPU inference (CPU-LOOP-01)

An inference-only engine for native direct-A Aleph. This is a callable runtime, with a small benchmark harness. It makes no requests to Inky, loads no GPU weights, and launches no research or training campaign. The reference geometry comes from training/aleph_rlt_placement/gym.py and the native export receipt at pre-trains/aleph-direct-a-10m-v2/README.md.

## Run

Use a separate Python environment with PyTorch CPU >= 2.4 (tested 2.10.0+cpu) and safetensors. The experimental dynamic INT8 path requires a supported CPU quantization backend and the legacy torch.ao API; keep the tested version for reproduction.

From the repository root:

    python Agonist/cpu_runner/engine.py --selftest --threads 2
    python Agonist/cpu_runner/engine.py --fixture --threads 4 --batch 8 --prompt 64 --steps 32
    python Agonist/cpu_runner/engine.py --checkpoint C:\models\aleph\native\model.safetensors --sha256 2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8 --dtype fp32 --threads 4 --batch 1 --prompt 128 --steps 32 --cache-limit-mib 512

Replace the checkpoint path with the real location; the supplied hash identifies the 10M direct-A v2 export only. Use the appropriate independently recorded digest for later snapshots. The CLI uses synthetic token IDs and reports prefill and steady decode TPS (median of three trials after warmup). It is not a quality benchmark. Use the native FP32 safetensors file; the expanded Llama export and GGUF use different tensor layouts.

## Inference API

    from Agonist.cpu_runner.engine import AlephCPU, ThreadedRunner, configure_threads

    configure_threads(4)  # set once, before using the engine
    model = AlephCPU.load(native_path, native_sha256, dtype="fp32")
    with ThreadedRunner(model, max_batch=8, queue_size=32,
                        wait_ms=3, cache_limit_bytes=512 << 20) as runner:
        # Use token IDs from the checkpoint's own verified tokenizer.
        a = runner.submit(prompt_ids_a, 32, reasoning=2, answer=1)
        b = runner.submit(prompt_ids_b, 32, reasoning=2, answer=1)
        tokens_a, tokens_b = a.result(), b.result()

Alternatively, model.session(batch, capacity, reasoning, answer) provides logits via advance(ids): first submit a rectangular prompt tensor, then one token per row. The caller owns sampling, tokenization and EOS policy. generate_ids and the threaded queue implement bounded fixed-length greedy decoding.

## Design and limits

- Fourteen physical blocks; shared core passes and answer passes use the same weights. Default direct schedule has 24 logical visits. Other visit counts are experimental runtime schedules and may degrade quality.
- Each logical visit has its own preallocated GQA KV cache, even if several visits reference the same physical block. Depth and row order are fixed per session; changing them requires replay. Prefill uses causal attention and decode uses cached grouped attention.
- PyTorch native intra-op threads execute the matrix operations. A single bounded batching worker coalesces compatible requests by prompt length, visit schedule and output length, avoiding competing BLAS pools. This version uses lockstep microbatches, not token-level admission or arbitrary ragged batches. Requests with different schedules execute separately.
- FP32, BF16 storage for matrix weights, and experimental dynamic INT8 for block linear layers. INT8 keeps embedding/readout and KV in FP32. BF16 keeps norms in FP32. Quantized outputs are approximate; their cached-vs-full behavior and downstream quality need separate validation. Q4 and custom SIMD kernels are not implemented.
- At the full geometry, FP32 weights occupy about 3.72 GiB before caches and temporary allocations. At 2K context and 24 visits, each stream reserves 192 MiB FP32 KV or 96 MiB BF16 KV. The cache budget covers KV tensors only, not all process RAM or load-time quantization peaks. Use the existing RAM watchdog and an OS process cap. Thread count is process-wide; set affinity externally before launch. The loader verifies SHA-256 and state-dict shapes/keys and uses a meta skeleton with assignment to avoid an extra full initialized copy. It does not write weights.
- All tensors are allocated on CPU. There is no network service and no automatic call to the resident GPU. Host-level coexistence is unmeasured here. The supported starting context is 2048 for Aleph; Inky's independent 16K context is unaffected.

## Local evidence (2026-11-28)

Self-test: 999,352,320 parameters on a meta skeleton; FP32 cached vs full recompute maximum absolute logit error 7.63e-6 across 15 checks at three schedules; distinct caches, shared physical blocks, capacity limits, threaded generation and strict miniature safetensors round-trip passed. Random fixture, no actual pretrained weights available.

A separate random width-256 model (24 logical visits, two native threads, prompt length 16, 12 decode steps, median of three after warmup) produced:

| Precision | Batch | Aggregate decode TPS | Per-stream TPS |
|---|---:|---:|---:|
| FP32 | 1 | 127.6 | 127.6 |
| FP32 | 4 | 343.9 | 86.0 |
| FP32 | 8 | 551.6 | 69.0 |
| INT8 block linears | 8 | 501.8 | 62.7 |
| BF16 | 8 | 285.5 | 35.7 |

Environment: CPU-only PyTorch 2.10.0, AVX512 capability, five visible logical CPUs, four CPU-equivalent cgroup quota. These measurements are fixture engineering evidence, not 1B-model TPS, quantized parity or a claim about the 5080 host. The 4.32x FP32 aggregate increase comes from batching and does not establish a thread-scaling advantage.

## Host qualification (Neon)

Keep the resident Inky server and its lease unchanged. Verify the real native checkpoint and CPU/RAM headroom, then compare logits and token choices to the native direct-A reference on fixed prompts. Sweep 1/2/4/8 threads as topology allows, batch 1/2/4/8, context 128/512/1024/2048, and FP32/BF16/INT8 with matched inputs. Record warmed decode and prefill separately, peak working set, shared GPU memory, and Inky's simultaneous baseline/loaded TPS and latency. Use external affinity, RAM watchdog and bounded benchmark duration. Stop if memory pressure or Inky degradation exceeds operator limits. Report actual measured results before optimizing further; keep this branch inference-only.
