# XDNA-LOOP-11: six-target compilation and native HRX dispatch candidate

## Observed evidence

At commit 81995d558be32ac25887cdf439baf1907d96e466, all five workflows passed. Run [46346433171](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46346433171) produced six successful compiler builds and structural audits (two kernels each on npu1, npu2 and npu2_4col). The downloaded [archive](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46346433171/artifacts/15344377341) matches published SHA-256 e843b58c6fb668b8988fd8cb81ad67fc06b4fe408740a19534227f3931ba4540 (437087 bytes). Independent rerun of the existing audit passed all six, including the compact four-column NPU2 layouts. No device dispatch was performed.

## Direct native backend

The pinned IRON source provides an official HRX C ABI for its IREE amdxdna HAL: [HRX runtime guide](https://github.com/Xilinx/mlir-aie/blob/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/programming_guide/hrx_runtime.md). This is XRT-free, not direct undocumented firmware command injection. The standalone C++17 host calls libhrx directly (no Python inference or XRT), maps three host-visible device buffers, explicitly flushes and invalidates, dispatches the compiled graph, and checks every output byte against independent Python integer-oracle fixtures. The wrapper checks source/artifact hashes and requires an unfolded DDR-patch ABI. HRX adds aperture offsets itself: prior folded artifacts must never be substituted. The release asset is pinned to upstream's 6867cba build, verified against both upstream release configuration and GitHub asset SHA-256 c273a92ab69c3280d6bdbf4f6e4c6317fde821d4dcc53b45e82a1dacb7d4a2de.

The new hosted workflow builds against actual release headers and links libhrx, records dynamic dependencies, builds all six explicit unfolded variants and performs offline packet/fixture checks. Offline mode does not invoke any HRX device function. No CI device run. Native build and new compiler receipts are pending. Transitive host dependencies remain only partially pinned.

## Operator execution

Use only trusted local artifacts from the matching source revision. Obtain the matching HRX artifact bundle and native binary after the hosted checks pass. Install the same libhrx release locally and make its library directory discoverable. On a Linux amdxdna device, inspect and probe firmware first. Choose the target matching the exact chip/partition width; the native wrapper checks the known PCI generation, not physical column width. Explicitly verify the column width with the installed platform tools before running. No environment override is used by the native CLI to select a different generation.

```sh
python bringup.py inspect
ID='mlir-aie=1.4.5;llvm-aie=22.0.0.2026102001+4f5df13d;hrx=86ca39d361d3b24bebfd2f699131fabb8fa47fc4;libhrx=6867cba;unfolded'
python hrx_qualify.py --bundle /trusted/artifacts/npu2-tile64 --runner /trusted/artifacts/hrx-native \
  --target npu2 --design tile64 --toolchain-id "$ID" --out /tmp/hrx-device-64 --allow-device-execution
```

Use an explicit matching target and design for session256 only after the small graph passes. Each fixture launches one process with at most five repeated identical requests; the mapped host buffers are reused within that process, not guaranteed to remain resident on compute tiles. Dispatch/wait timing excludes allocation, input transfer and comparison. Each child is capped by a host subprocess timeout; this does not establish hardware cancellation. Failure stops the suite, saves partial receipts, and must be investigated before any retry. Native executable is a low-level trusted-input test utility; use the wrapper for manifest validation and device preflight. No claims of silicon parity, performance, device traces or persistent NPU weights before real hardware evidence.
