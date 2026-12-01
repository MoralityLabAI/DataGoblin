# DG-NPU-WIN-03: full trained projection verification with a persistent context

## Operator-reported qualification

At eef6bab, all six CI workflows passed. The repeated-dispatch artifact 15460619131 (run 46595905943) and executable digest 16cadfd18b9f231db9f215cc585bcd0934a610c657146a7d498a785f48257319 match the hosted receipt. Hydrogen reported exact parity across all 18 native repeated dispatches, 3,932,160 raw dots. Same-weight warm total medians for 8/32/280 rounds: 1.1359/2.5391/17.9656 ms; weight-switch medians 1.3251/2.6563/19.1379 ms. Trained down slice at physical 1, logical 11, position 1, 32x8960, source digest 1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991, capture digest c6b8d5240afe442339495e5802da2e1f6b823a0e1e1a2152e71f4c023228f0bf: all 32 FP32 outputs bitwise matched, 5 cold subprocess calls, 71.424 ms dispatch/wait sum. Prior gate/up slice also passed. Operator receipts, not independently witnessed silicon execution; partition width and firmware remain unverified.

## Next gate

One complete trained projection, selected inside the original native Rust runner. Verified mode computes the CPU reference, invokes the full candidate using the original packed weights, activation bytes and scales, and commits only bitwise-identical FP32 values. Compare three native token logit vectors against a separate CPU session, including the following token. Ordinary fixed schedule, physical block 1, logical visit 11, position 1. Only dense trusted existing Aleph1B Q4P16 cache, no model downloads or repack.

A Windows C ABI DLL loads one HRX executable/stream and reuses the three mapped buffers. Gate/up uses one 280-round call; down uses five 32-round calls with weight replacement. All dispatches synchronized; range-checked output and host reconstruction; Rust performs full bitwise projection check. A separate disposable child process bounds the experiment (240s external timeout, not guaranteed device cancellation); stop on failure. The CPU reference always runs. This is a qualification mode, not a CPU-skipping engine, timing speedup claim or proof of on-tile weight residency. Never run two experiments concurrently. Do not upload trained weights or activations.

Download successful dg-windows-q4-full artifact. Use same local checkpoint and recorded source SHA as previous run. Example native Windows commands:

```powershell
python windows_full.py --checkpoint <trusted-existing.alephp> --source-sha256 <recorded-source-sha> --op gate_up --out gate-full-cpu.json --allow-local-weights --offline-check
python windows_full.py --checkpoint <trusted-existing.alephp> --source-sha256 <recorded-source-sha> --op gate_up --out gate-full-live.json --allow-local-weights --allow-device-execution --accept-unverified-partition
```

After success repeat for down with fresh receipt names. Scalar first; optionally AVX512 after successful scalar tests. Report exact commit status 2, row/column count, calls, unchanged logit bytes, setup and dispatch stage timings. CI builds the DLL and the pinned capture+shadow CPU DLL, verifies full native synthetic projection path and ABI load without NPU. New Windows CI is pending; no local compile or new hardware result yet.
