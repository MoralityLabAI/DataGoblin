# FG-X5 native CPU bridge

Stacked on CPU-LOOP-04 (#153). New Rust ABI returns the same full target
suffix logits and two core frontier features at each position without
rerunning any recurrent pass. At visit 10 save the shallow core residual;
at visit 20 save deep minus shallow. Exact 24-visit word only. The Rust
target cache and rollback stay unchanged. Python commits only the frontier
at the final accepted position; rejected rows are discarded. The existing
deployed engine and native suffix ABI remain unchanged.

A parallel four-offset head reuses the pinned FG-X5 fitting module from
PR #157. It is learned separately on the same quantized target and fit
roots. Native Rust executes the full target; the small head currently
executes in torch on CPU, not a Rust SIMD microkernel. Compare native
ordinary fused decoding, causal lookup, frontier serial, full/compact
and matched controls, fused/unfused head, BPD-style score/delta gating
and fitted Bellman policy. Randomize arm order and preserve all parity
failures. The initial fixture is engineering-only, not a trained model.

    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_fg_x5_native.py
    python -m Agonist.cpu_runner.fg_x5_native --dtype q4 --out runs/fg-x5/fixture-q4.json

Real checkpoint run using the existing verified packed model and the same
predeclared tokenized root panel as #157:

    python -m Agonist.cpu_runner.fg_x5_native --dtype q4 --packed-cache /path/100m-q4.alephp --sha256 CHECKPOINT_SHA --prompts panel.jsonl --threads 10 --steps 32 --repeats 3 --out runs/fg-x5/100m-q4.json

Use --checkpoint for first packing. Same-precision ordinary greedy parity
is an empirical gate; block arithmetic may differ in low bits. Full native
CPU performance, Q8 transfer, head SIMD packing, broader root bootstrap,
sampling and service deployment are pending. No GPU or paid API calls.
