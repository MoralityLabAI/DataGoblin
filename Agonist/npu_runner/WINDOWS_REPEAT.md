# DG-NPU-WIN-02: trained projection receipt and repeated dispatch

## Observed hardware result (operator reported)

Windows operator artifact 15363226472 from successful run 46390245761 at fa057dca contains the matching native executable, CPU DLLs and unfolded four-column stream. All seven supplied package/graph hashes match the hosted manifest (three graph, three executable/DLL, pinned HRX archive). On Ryzen AI 9 365, 1022:17F0, driver 32.0.203.314, operator reported 16,384 exact raw dot sums for synthetic eight-round stream (18,251,000 ns dispatch/wait), and 32 exact reconstructed FP32 outputs for a trained gate/up slice (8,454,600 ns dispatch/wait). Source checkpoint digest 1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991, packed cache aleph-100m-q4-p16.alephp, physical block 1, logical visit 11, position 1, first output row 0, K=2048, scalar policy; capture digest 8c0f4fb16d4eb455e7af94d7f664c2a27ad22afe12916210555f3ad9eea83962. Payload remains private. All five workflows green at fa057dca. Raw live receipts and hardware telemetry were not independently accessed. Actual allocated partition width and firmware remain unverified.

## New benchmark

Six sequential requests, one executable, one stream and three mapped buffers. Weight IDs 0/0/0/1/1/0; five distinct activations followed by the first activation again. Independent CPU-stream reference supplies every expected raw word. The native runner checks the entire output per dispatch, poisons it before use, refreshes host weight buffer only when ID changes, and aborts on any parity error. Measures setup, preparation, dispatch/wait, invalidate/readback, verification and complete native per-case time. Python measures entire child wall time and CPU reference time separately. This is host-visible buffer reuse, not proven compute-tile SRAM residency. The CPU oracle is the existing portable stream path, not the optimized Rust SIMD baseline. Synthetic fixtures only. No speedup claim.

Hosted Windows CI builds the new executable against the same pinned HRX runtime and copies the prior successful package, adds the repeat binary and digest, and runs offline packet checks for all three stream lengths. No hardware in CI. No new compiler or checkpoint download required. Original package stays unchanged. Live benchmark remains operator work.

After successful CI, download dg-windows-q4-repeat and use native Windows Python:

```powershell
python windows_repeat.py --out repeat-offline8.json --offline-check
python windows_repeat.py --out repeat-live8.json --allow-device-execution --accept-unverified-partition
```

If the eight-round sequence passes, run the same live command with --rounds 32, then --rounds 280 and fresh receipt names. Stop at first failure. Compare warm same-weight versus weight-switch measurements; timings exclude Python fixture generation from native totals. Timeout does not guarantee device cancellation. Keep actual trained capture private. Run the existing bounded down-projection capture/replay from WINDOWS_STREAM.md separately if desired. Full trained projection and CPU-skipping model inference remain outstanding.
