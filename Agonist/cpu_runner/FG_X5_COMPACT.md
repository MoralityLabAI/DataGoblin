# FG-X5.10: compact native greedy return

Stacked on FG-X5.9 (#173). The previously verified delayed-cue benchmark
(#169, 6d0c4e218a0b986f88569f174e538d692458dfcd) showed tapped serial at
0.797x ordinary throughput. This experiment targets the output reduction
and Python processing overhead separately from learned candidate scoring.

The new Rust ABI calls the existing exact 24-visit suffix/frontier path,
then reduces every finite logit row to its first argmax and every delta
row to the fixed fitted rank coordinates. Caller-owned workspaces are
allocated once per session. The native target still computes full logits
and full frontier and writes scratch buffers. There is no reduction of LM
head FLOPs or a proven reduction in model/working-set memory. Python
consumes only the compact outputs instead of running tensor-wide finite
and argmax reductions. The rank-zero control also captures the full
frontier to hold the tapped verifier constant.

At native Aleph geometry (49,152 vocabulary, width 2,048) the logical
controller output per row changes from 212,992 bytes (FP32 logits plus
two width-sized FP32 frontiers) to 40 bytes (one i64 ID and four f64
coordinates). This is a 5,324.8x logical output-size reduction, not a
bandwidth or end-to-end speedup claim. The old scratch footprint remains.
The native reduction's own scan/projection time is included.

The new ABI validates finite logits/frontiers and preserves the first
argmax on ties. On nonfinite post-execution output it rewinds the native
session before returning failure. The controller retains only the final
accepted projected frontier and rolls back rejected positions. Projection
uses sequential f64 accumulation and may differ from NumPy BLAS in low
bits; test tolerances and actual greedy parity are separate.

New matched arms: compact serial, compact context and compact supervised.
They reuse the same frozen packed coefficients, candidate bank, threshold,
and calibration tariff as the original tapped controls. The test compares
FP32/Q4, scalar/auto ISA, rank 0/4, multi-token blocks and rollback. The
complete carried-cue fixture measures native wall time and output parity.
No service or model changes. No real-checkpoint latency evidence yet.

    cargo test --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml compact_argmax_ties_and_nonfinite
    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_fg_x5_compact.py
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --packed-rerank --compact-rerank --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/compact.json
