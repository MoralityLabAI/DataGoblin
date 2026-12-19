# XDNA-LOOP-01: native Ryzen AI runtime pilot

Status: CPU integer oracle and native read-only probe source. No NPU kernel has been compiled or executed. No checkpoint integration or throughput claim.

## Run

```sh
make test
make native-probe CPPFLAGS='-I/path/to/installed/uapi/include'
./probe-native /dev/accel/accel0
```

The native build requires a matching host Linux UAPI header (`drm/amdxdna_accel.h` by default; override `DG_XDNA_UAPI_HEADER` via CPPFLAGS for other installations). Select the actual accelerator node. The probe checks the opened device's sysfs driver identity and issues the firmware version GET_INFO query only. It does not configure contexts, submit commands, change power modes or load firmware. The default build exits 77 for an unavailable native backend. Use supported user permissions, never root as a workaround.

The integer oracle defines x_next = clamp_i16(x + trunc(W*x/256)) with signed row-major int8 weights, signed int16 activations and int64 accumulation. It provides an explicit step callback, caller-owned state/workspace, a 64-pass cap and optional max-delta exit after a minimum depth. An error preserves the last successful state. This is a synthetic recurrence for bit-exact kernel validation; it is not Baby Goblin's transformer block or a validated model exit criterion.

## Qualification gates

| Stage | Evidence required |
|---|---|
| 01 | CPU tests; host UAPI build; actual firmware query receipt |
| 02 | Compile one IRON/MLIR-AIE matrix-vector kernel; bit-exact integer oracle comparison (including rounding and saturation) |
| 03 | Reuse weight tiles, fuse several passes, compare host-dispatched vs fused loops on identical inputs |
| 04 | Device-side bounded exit with exact trace parity; retain a hard watchdog and report completed passes |
| 05 | Compare native and XRT submissions for the same compiled kernel, including allocations, synchronization and errors |
| 06 | Inspect actual checkpoint layout and quantization; verify logits and task accuracy under explicit resource caps before model runs |
| 07 | Compare CPU, iGPU and NPU on equal quality, power, cold/warm latency and memory traffic |

Report chip/PCI ID, driver, firmware, compiler revision, dtype, dimensions, clock/power policy, host wall time, transfer time, device time and all failure cases. Count CPU fallback separately. Start with fixed depth 1/2/3/4/8 and matched adaptive runs. Do not claim device-resident weights unless measured. No firmware modifications or undocumented command injection.

References: [Linux UAPI](https://codebrowser.dev/linux/linux/include/uapi/drm/amdxdna_accel.h.html), [AMD XDNA driver](https://github.com/amd/xdna-driver), [IRON](https://github.com/amd/IRON), [MLIR-AIE](https://github.com/Xilinx/mlir-aie). Pin exact upstream revisions in the first hardware receipt.
