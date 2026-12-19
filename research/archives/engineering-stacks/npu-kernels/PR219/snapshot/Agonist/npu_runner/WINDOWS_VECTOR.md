# DG-NPU-VEC-01: exact SIMD packed-dot kernel

## Confirmed baseline

Operator reports both full trained projections at e127919 on Windows XDNA2 (PCI 1022:17F0, driver 32.0.203.314) committed exact: gate/up 17,920 FP32 outputs and down 2,048; each 589,824 unchanged logit bytes through 3 tokens. Hosted run 46597862475 succeeded, artifact 15462811649 (1,155,823 bytes), and all seven workflows passed. Source checkpoint digest 1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991. Physical results are operator-reported; actual allocated partition width and firmware remain unverified. Gate/up setup 48.7691 ms and one native total 33.8908 ms. Down setup 20.0265 ms; five calls sum 20.3097 ms, warm calls 2-5 average 2.799625 ms. CPU reference is scalar and always computed; no accelerated whole-model claim.

## SIMD candidate

The old kernel loops over rows and nibble pairs in scalar code. The new kernel keeps the same packed byte order and 512 raw int32 group sums per tile. A 16-byte input quarter is cast to 32 unsigned nibbles, widened to signed 16-bit lanes (0..15), and multiplied by a broadcast interleaved eight-element activation vector. Four 32-lane accumulators cover the sixteen rows. Each lane accumulates eight products with magnitude <= 15*128*8=15360. Each group output is the sum of eight lanes, magnitude <=122880, with exact int32 arithmetic. Three adjacent-pair reductions restore the original row order. No quantizer or floating-point changes.

A host-only lane emulation passed 80/80 independent random/extreme test cases (40,960 group dots) under both optimized GCC and UBSan, per build. The actual vector path is always built unless DG_HOST_TEST is explicitly defined; no AIE scalar fallback. AIE API calls were checked against the pinned upstream headers and matvec examples, but AIE compilation and hardware execution remain pending. No latency or throughput estimate for the new vector code. CI compiles three unfolded four-column stream variants in a scratch source tree, reusing the exact previous Windows runtime, HRX repeat executable, CPU reference DLL, native CPU shadow DLL, and Python verification tools. Only the device kernel and matching graph artifacts are replaced; the original package is untouched. Receipts bind the changed source and compiled hashes.

## Minimal local A/B

Download the successful dg-windows-q4-vector artifact. Use native Windows Python. Run the existing windows_repeat.py for 8, then 32 and 280 rounds, with --allow-device-execution --accept-unverified-partition and fresh output paths. Compare warm medians with the saved scalar results (1.1359, 2.5391, 17.9656 ms same-weight total). Require zero mismatches at every size. Use the previous scalar package as a fresh matched control if performance matters, alternating scalar/vector and recording medians. No local compilation or model downloads.

If all repeat tests pass, run windows_full.py on the same trusted local Aleph checkpoint for gate_up and down, following WINDOWS_FULL.md with fresh receipt paths. Require status 2 and unchanged logits. CPU reference remains enabled, and trained weights stay private. Stop on failure. No automatic fallback. Larger performance work will require moving the scale reduction and more of the MLP to the device, after establishing numerical policy and hardware evidence.
