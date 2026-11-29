# CPU-LOOP-04: Temporal speculative decoding

**Scope:** existing 999,352,320-parameter native Aleph direct-A checkpoint,
unchanged tokenizer and cyclic schedule [0, 1..10, 1..10, 11, 12, 13].
Stacked on the CPU-LOOP-03 deployment branch. The existing server and
ordinary fused decoder remain unchanged. This is an experimental inference
engine optimization, with no training or model redesign.

## Implemented

- Native Rust causal suffix verifier: feed 1–32 known token IDs against an
  existing fixed-depth per-logical-visit KV cache; obtain logits at every
  suffix position. The same 24 logical visits execute in their original order.
- Native rollback: truncate token history, valid positions and causal length.
  Rejected cache bytes are inaccessible, and each reused position is
  overwritten before attention. No full KV clone or full-prefix replay.
- Causal prompt-lookup draft: copy a continuation from an earlier matching
  token suffix in the current committed history. No extra neural model.
- Greedy acceptance: retain only the contiguous prefix supported by the full
  target model. The first token in a round is already known; a rejection's
  target replacement becomes the first token of the next round.
- Shadow audit: rewind the block and re-evaluate one token at a time before
  commitment. This retains the ordinary tokenwise reference's cache states
  and exposes batched-vs-tokenwise numerical differences. It is not a speedup.
- Matched benchmark with randomized arm ordering, actual emitted token
  accounting, output hashes, causal lookup, a separate optional perfect-draft
  control, and host telemetry.

**Correctness boundary:** speculative verification is causally equivalent to
the target architecture. Different GEMV/GEMM shapes can still produce
different floating-point rounding and activation quantization. Fast mode's
greedy identity is an empirical promotion gate, not a proof for all inputs.
The shadow path gives an ordinary tokenwise arithmetic control. Sampling,
EOS-aware service integration, shared/adaptive KV, and continuous ragged
batches are outside this first implementation.

## Why this can beat the DRAM wall

CPU-LOOP-03 measured 879 MB of logical weight reads per token at 43.10
single-stream TPS on the Ryzen AI 9 365. The measured independent-batch
throughput was 71.26 / 130.35 / 205.62 / 251.09 TPS at B=2/4/8/16.
A temporal suffix turns dependent positions into one causal layer-major
matrix workload when draft tokens are available.

Let k include the known token, p be conditional acceptance of each subsequent
guess (a simplifying stationary assumption), and V(k) be the measured time to
verify the k-position suffix. If drafting/coordination costs D(k), then

    E[committed rows] = sum(p**j for j in range(k))
    predicted TPS = E[committed rows] / (V(k) + D(k))

Break-even is E[committed rows] > baseline_TPS * (V(k) + D(k)).
Use the actual temporal verifier rather than independent B-row measurements
to estimate V(k). At k=8, the latter only suggests ~38.9 ms verification;
with 4 ms overhead and p=0.8, the illustrative prediction is ~97 TPS.
No real-checkpoint CPU-LOOP-04 measurements are claimed here.

## Run on the real checkpoint

From the repository root in the existing CPU runner environment:

    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_speculation.py -v

Use the already verified Q4 Prepacked16 .alephp and original tokenizer.
Replace the paths below with actual local paths. The default pinned source
is the 100M-token checkpoint; for another checkpoint specify its independent
source/tokenizer hashes and its own packed file.

    python -m Agonist.cpu_runner.bench_cpu_loop_04 \
      --tokenizer /path/to/tokenizer.json \
      --packed-cache /path/to/100m-q4.alephp \
      --dtype q4 --threads 10 --steps 64 --repeats 3 --blocks 2 4 8 16 \
      --oracle-control --out runs/cpu-loop-04/100m.json

On Windows, use a single command line or PowerShell backtick continuations.
For a first smoke run add --limit 2 --repeats 1 --steps 16.
Use --checkpoint /path/to/native/model.safetensors for a first pack.
The optional --shadow arm measures the tokenwise audit cost. Use a fresh
output path because receipts are never overwritten.

The default eight prompts cover repetitive structured outputs, code, prose,
mathematics and research. They are engineering fixtures, not a held-out
capability evaluation. Provide --prompts with JSONL objects containing id,
text and optional family for broader real workload testing. The perfect
draft arm uses future baseline tokens and measures a nondeployable
verification ceiling; keep it entirely separate from causal lookup.
Report speed only on arms with identical full generated token sequences.
A nonzero benchmark exit status flags any output divergence.

## Promotion and follow-up

1. Pass native fixture tests on scalar and automatic ISA dispatch across
   FP32/BF16/Q8/Q4. Verify the real 1B Q4 and Q8 checkpoints with a large
   independent panel, including multi-token rollback and long contexts.
2. Measure k=2/4/8/16/32 causal suffix verification, lookup acceptance and
   real end-to-end speed. Compare to ordinary native fused decoding.
3. Compare to llama.cpp with its own speculative decoding enabled, the same
   precision, actual context, accepted token budget and matched host load.
4. Add adaptive block-length selection using measured acceptance and
   verifier latency; fall back to ordinary decoding when guesses are rare.
5. Recurrence-native self-drafting, a separate experiment: compute the
   shared first reasoning pass once per proposed token, retain its activation
   frontier, and verify the second pass for the complete causal suffix.
   Keep the shallow and deep answer-tail caches distinct; roll back both
   histories on rejection. The existing NativeSharedPrompt is a source of
   reusable primitives, but its increasing-depth promotion cannot directly
   act as a reversible self-draft session. Shallow drafting costs a substantial
   fraction of full inference, so compare its total bytes/time with cheap
   lookup and a tiny external CPU draft before implementing a deployment path.
6. Only enable a service fast path after real checkpoint parity and measured
   gains. The original deployed decoder stays the default.

The engineering goal is 60–100 single-stream TPS on workloads with useful
draft acceptance. This is a target. A perfect-draft speed bound does not
establish that a practical draft attains it.
