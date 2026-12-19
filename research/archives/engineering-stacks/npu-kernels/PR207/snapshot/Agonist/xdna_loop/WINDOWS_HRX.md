# Native Windows HRX smoke (XDNA2 Strix Point)

## Observed local hardware receipt

Ryzen AI 9 365, PCI vendor/device 1022:17F0, Windows NPU status OK, AMD driver 32.0.203.314. WSL2 exposes no /dev/accel or sysfs amdxdna node; the Linux runner correctly refused execution. Neither tile64 nor session256 executed. Firmware and available partition width remain unknown. Do not install Linux runtimes or attempt PCI passthrough for this test.

The same upstream HRX pin 6867cba992b9022fb8544e18f434f2a25b54ec17 publishes a native Windows x64 package (491516 bytes), SHA-256 39a42eb606a0a3e00bf6762261e7bd5d2eac986ab48b7e49581cf1b40a4f164f. Its [Windows backend](https://github.com/jtuyls/hrx/blob/6867cba992b9022fb8544e18f434f2a25b54ec17/runtime/src/iree/hal/drivers/amdxdna/native_windows_mcdm.cc) implements the MCDM host path; [the IRON release pins this exact Windows archive](https://github.com/Xilinx/mlir-aie/blob/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/utils/hrx-release.env). Driver/runtime compatibility requires an actual test.

## Hosted package

The Windows workflow compiles the existing public HRX C-ABI runner with MSVC against the pinned package. It reuses the exact unfolded XCLBIN/transaction pairs from Linux compiler run 46348903972, artifact 15345875764, source commit 133e9945e4156323d15786dd902efd30ca09d311. The source and artifact hashes are rechecked; the original artifact expires Dec 14, 2026. The workflow runs only offline packet checks, never dispatches on the CI host. Package includes runner, original pinned runtime archive, Python standard-library-only harness and two XDNA2 target variants for each of two graphs. Native executable checks explicit HRX_GPU_DRIVER=amdxdna and requires exactly one enumerated HRX accelerator before loading a graph. Windows PnP check separately requires one present, healthy 1022:17F0 device. No automatic target substitution or CPU fallback.

## Operator procedure

Download and extract the successful xdna-windows-operator artifact. Use native Windows x64 Python (not WSL). No local compiler, XRT, Python AIE packages or driver install needed for the first attempt.

```powershell
python windows_qualify.py --inspect
python windows_qualify.py --target npu2_4col --design tile64 --out .\offline64 --offline-check
```

Firmware/partition width are not reported by this PnP query. The initial four-column candidate is a conservative smaller-partition choice, not a verified runtime partition allocation. Only with explicit operator acceptance of this unresolved width and after the read-only checks succeed:

```powershell
python windows_qualify.py --target npu2_4col --design tile64 --out .\live64 --allow-device-execution --accept-unverified-partition
```

After success, run the same command with session256 and a fresh output path. Default tests one nontrivial synthetic random-weight fixture and one dispatch per process. Use --all-cases only after the smoke succeeds. Preserve native.json and stdout/stderr, Task Manager NPU telemetry or other independent runtime evidence when available. A timeout is not guaranteed to cancel device work; stop on failure, do not retry with the full-array variant automatically. Avoid driver changes. No weights from Baby Goblin involved. Existing Linux and DG-NPU branches remain unchanged. Windows hosted compile and offline checks are pending; there is no Windows execution or performance claim.
