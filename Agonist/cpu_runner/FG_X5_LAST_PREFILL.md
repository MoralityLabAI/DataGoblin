# FG-X5.11: last-readout native prefill

Stacked on #175. Keep exactly the existing <=32-token causal chunk
boundaries and all 24 logical block visits, including the answer-tail
blocks whose KV entries are needed during decode. Intermediate prompt
chunks skip final RMSNorm and the LM head entirely. The final chunk
computes these only on its last row, and taps only that row's recurrent
delta. No changes to target weights, KV semantics, speculative verifier
readouts, controller coefficients, or policy thresholds.

For P prompt tokens, the old tapped compact prefill evaluates P
vocabulary rows; the new one evaluates 1. At width 2048 and vocabulary
49152, the omitted dense-equivalent LM-head arithmetic is
(P-1)*2048*49152 multiply-accumulate terms. This is a head-only count,
not wall time or a claim about physical quantized-kernel operations.
The native full model still executes all recurrent block-token visits.
The prior compact decoder workspaces remain allocated. No KV or total
model-memory reduction is claimed.

The new entry point accepts only a fresh session, validates capacity,
schedule, basis and tokens, and rewinds on detected nonfinite output.
It checks final hidden residuals of each chunk and the retained
frontier/readout. Discarded logits are not evaluated; it cannot detect
nonfinite values exclusive to those omitted logits. As the last-row
LM-head kernel may use a different batch shape, empirical argmax parity
is required; do not infer universal bitwise identity.

Matched tests compare FP32/Q4, rank 0/4, scalar/auto ISA, lengths
1/31/32/33/65/96, and causal append after rollback. A randomized-order
microbenchmark uses a random-weight width-64 model with 49152-token
vocabulary to isolate head cost across prompt lengths 1/32/33/128/240.
The carry tournament retains both original compact and last-prefill
serial/supervised arms. All timing ratios are gated on parity. This
fixture is not native Aleph 1B latency evidence.

    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_fg_x5_last_prefill.py
    python -m Agonist.cpu_runner.bench_fg_x5_prefill --out runs/fg-x5/prefill.json
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --packed-rerank --compact-rerank --last-prefill --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/last-carry.json

Prior #173 result: packed supervised retained 98.35% acceptance, reduced
draft time by 30.69%, and improved end-to-end throughput by 4.48%
(1.2677x -> 1.3245x ordinary). Adaptive context remained fastest at
1.4438x. No deployment change.
