# XDNA-LOOP-02/03: single-tile fused recurrence

Qualification target: 64x64 row-major i8 weights, 64 signed i16 state values transported as i32, and up to 64 recurrent passes. The tile kernel uses signed i32 dot products; their absolute sum is bounded by 64*128*32768 = 2^28. Division truncates toward zero and the residual is saturated to i16. The two working vectors occupy 512 bytes. No persistent cross-dispatch weight residency, model exit-quality, or NPU timing claim.

The IRON 1.4.5 graph holds one weights FIFO element for the entire kernel invocation. It sends 4096 weight bytes and two padded 512-byte packets per invocation (5120 logical bytes), excluding descriptors, padding introduced below the graph, cache behavior, and runtime overhead. With depth k, an intentionally naive host-dispatched baseline sends k times this payload and submits k calls. Fused submits once. This is a graph-boundary accounting model, not measured DRAM traffic; optimized host reuse may reduce the difference.

## CPU qualification (no downloads)

```sh
make -f tile.mk test-tile
make -f tile.mk clean-tile
c++ -std=c++17 -O2 -shared -fPIC tile64.cc -o /tmp/dg_tile64.so
python iron_tile64.py --cpu-lib /tmp/dg_tile64.so --repeats 1
```

The C++ test compares 64 deterministic cases across 12 policies with the independent original C oracle. The Python harness uses a separate arbitrary-precision implementation and checks 44 cases, then checks equal final results for host-dispatched and fused fixed-depth runs. CPU timings are explicitly labelled CPU.

## Hardware gate (operator only)

On Linux with an installed matching amdxdna driver and IRON/MLIR-AIE 1.4.5 toolchain, first run the native firmware probe from XDNA-LOOP-01. Record chip, firmware, driver, compiler/runtime revisions and power policy. The graph and hardware runner are candidates; they have not been lowered, linked, or run on an NPU in this environment. No automated hardware jobs.

```sh
timeout 300s python iron_tile64.py --run-npu --toolchain-id '<installed revisions>' --repeats 3 > tile64-receipt.json
```

The script requests NPU tensors and requires exactly one sysfs amdxdna accelerator. It aborts on mismatches or missing dependencies; it does not deliberately fall back to CPU. Verify actual device execution via runtime logs/counters in the receipt. Wall times include allocation, synchronization, Python and submission overhead; qualification calls precede timing. Preserve failures and do not interpret timings as kernel cycles. Measure real DMA bytes and compare a resident-weight host baseline before promoting performance claims. An external timeout does not guarantee cancellation of a stuck device submission; use the supported driver recovery procedure if needed.

Reference API: [IRON 1.4.5 section 3](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-3/) and [kernel API](https://xilinx.github.io/mlir-aie/1.4.5/api/iron/).
