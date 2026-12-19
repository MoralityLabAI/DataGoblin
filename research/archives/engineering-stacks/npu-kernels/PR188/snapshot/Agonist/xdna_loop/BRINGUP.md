# XDNA-LOOP-07: offline compiler and hardware qualification gates

Status: CPU parity and receipt machinery tested. No AIE package, aiecc, XRT tools or amdxdna device on the development host; MLIR emission failed explicitly with ModuleNotFoundError. The IRON 1.4.5 graph API was checked against public documentation, not executed. Use an operator-managed matching installation; no dependency downloads or device access are automatic.

The session256 graph now joins four 64-word dot vectors in a memory tile into one 256-word vector before coordinator acquisition. This reduces the coordinator's logical incoming FIFO count from five to two (batch input plus joined dots); the two outgoing FIFOs are unchanged. It is a routing candidate, not proof of physical placement, DMA channel feasibility or liveness. CPU tests exercise the new contiguous-vector ABI through the original four-shard coordinator arithmetic. GCC optimized and Clang ASan/UBSan each passed 128 sessions / 512 jobs (448 valid, 64 invalid, 114,688 state coordinates).

## Operator sequence

On a Linux Ryzen AI host with a compatible kernel/firmware, installed IRON 1.4.5 and XRT, use an ordinary user with device permissions. Check the actual device generation; npu1 is XDNA (Phoenix/Hawk Point), npu2 is XDNA2 (Strix/Krackan Point). The script also accepts the explicit four-column NPU2 target npu2_4col. The hardware run gate still requires an exact runtime target-name match. Keep all receipts and compiler logs outside the repository. Record installed revisions and actual firmware separately using the previous native probe. Use a fresh output directory for each build; the supplied toolchain ID is operator metadata, not cryptographic toolchain attestation.

```sh
python bringup.py inspect
make native-probe
./probe-native /dev/accel/accel0
# Choose target based on actual chip. Replace placeholder with installed revisions.
TARGET=npu2
ID='<exact installed IRON/Peano/XRT revisions>'
python bringup.py emit --design tile64 --target "$TARGET" --toolchain-id "$ID" --out /tmp/xdna-emit64
python bringup.py compile --design tile64 --target "$TARGET" --toolchain-id "$ID" --out /tmp/xdna-64
# Only after reviewing compiler artifacts and device availability:
timeout 300s python bringup.py run --design tile64 --target "$TARGET" --toolchain-id "$ID" --out /tmp/xdna-64 --allow-device-execution
python bringup.py compile --design session256 --target "$TARGET" --toolchain-id "$ID" --out /tmp/xdna-256
timeout 300s python bringup.py run --design session256 --target "$TARGET" --toolchain-id "$ID" --out /tmp/xdna-256 --allow-device-execution
```

Emit calls `as_mlir()` with an explicit target; compile adds `.compile()` and records SHA-256 of MLIR, xclbin and instructions. Both operate without dispatch. Run requires a matching successful compile receipt, source and artifact hashes, explicit opt-in, exactly one sysfs amdxdna device and matching runtime-reported target. It invokes the prebuilt pair through `NPUKernel` and checks independent Python oracle parity. No deliberate CPU fallback. Run receipts report oracle parity, not independent device execution attestation; preserve actual driver/runtime trace, firmware, compiler placement and DMA evidence before promoting a hardware claim. Use local trusted artifact directories; hash checks are consistency checks, not authentication against an adversary with write access. A timeout does not guarantee driver cancellation; stop and investigate before retrying. A receipt left `started` indicates incomplete execution, not success.

## Offline tests

`python -m unittest -v test_bringup` checks empty discovery, simulated sysfs identity, bundle/target/source/toolchain tampering, failed-stage receipts, execution opt-in and no-device rejection. These tests do not require IRON. The next hardware gate is actual compile and routing of tile64, then session256; persistent device transport remains a separate unqualified design.

References: [compilation stages](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/compilation_stages/), [ObjectFifo join and device resources](https://xilinx.github.io/mlir-aie/1.4.5/api/iron/), [device selection](https://xilinx.github.io/mlir-aie/1.4.5/api/hostruntime/).
