# DG-NPU-HOST-01: eliminate Python's projection data path

## Prior operator qualification

Vector kernel a369cff, artifact 15474620503 from successful run 46623141779 (all eight workflows green). Operator reported 3,932,160 exact raw dots across the repeated stream variants; warm dispatch speedups 1.99x, 4.45x, 8.94x for 8/32/280 rounds. Complete trained gate/up and down both committed exact, 19,968 FP32 projection outputs total, 589,824 unchanged logit bytes per three-token session. Native call totals 15.0461 ms gate/up and 13.6548 ms down, versus 33.8908 and 20.3097 ms for scalar AIE. Operator results, not independently observed hardware execution. The source checkpoint and device are unchanged.

## New bridge

Native C++ receives the original version-1 Rust request and dispatch function pointer. It validates ABI, bounded shape, scales, activation padding and exact call count; directly uses the packed weight pointer for contiguous full-K packets; constructs other packets and reduces group dots in native code. No Python lists of weights, activation bytes, scales or dots. FP32 scalar and explicit FMA ordering is preserved, including finite binary16 subnormals and signed zero. All packets must pass bounds/padding checks before copying a complete candidate into the Rust private buffer. Rust still performs the original exact CPU comparison and checks downstream logits. No CPU-skipping inference or speed claim. The DLL does not replace the existing HRX host, graph or CPU runner. Live dispatch calls the existing persistent runtime function directly; offline uses a separate explicit CPU symbol. Failures poison the disposable child context. Only metadata crosses Python.

Local GCC optimized and UBSan builds passed 40,996 exact output checks per build (4 shapes, including both complete trained geometries with synthetic weights, scalar/FMA) against a separately compiled equivalent per-tile reference, and 7 rejection tests, including final-call corruption and final-call backend error without output mutation. Windows CI re-runs against the actual prior package reference DLL and checks the pinned Rust full callback on synthetic recurrent sessions. New Windows build, integration and hardware timings pending.

## Operator

After successful dg-windows-q4-native-host artifact publication, use native Windows Python, same trusted packed Aleph cache and recorded source SHA. Run both operations separately, first offline then live. Use the existing WINDOWS_FULL.md commands with the extra flag --native-host and fresh receipt paths. No local compilation or weight downloads.

Record the usual full projection status 2 and unchanged logit bytes. Additional fields: projection.callback_wall_ns, projection.native_stages (packet_ns, prepare_ns, dispatch_wait_ns, readback_ns, total_ns, reduce_ns), setup and session wall times. Compare against the existing vector package with the same checkpoint, operation and ISA. CPU GEMV reference remains enabled; the comparison measures removal of host conversion overhead, not full model speed. Stop on failure; preserve metadata only.
