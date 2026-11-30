# DG-NPU-03: architecture contract and projection shadow bridge

## Source of truth

Pinned actual CPU runner: `cbaf5ea83b5c0b156bcb5b1cd53b65763ff2c382`, `Agonist/cpu_runner/engine.py` and `native_kernels/src/{model,quant,kernels_p16}.rs`. The dense NativeBlock owns qkv, o, gate_up and down LinearOps. The default 1B Aleph uses width 2048, 16 query and four KV heads, 14 physical blocks (core 1..10, FF 8960; shell FF 8192) and 24 logical visits: block 0, core 1..10 twice, 11, 12, 13. The three-block variant instead loops all three blocks. QKV concatenation is q/kp/v; gate_up concatenation is gate/up. The native implementation permits a separate block-major schedule. KV caches default to logical visits and may explicitly be shared by physical block. Fixed, monotonic, masked and replay adaptive policies belong to the existing session code. The bridge never reorders visits, changes depth or touches KV validity. Do not substitute physical-block keys for logical cache keys.

## Changes

- `loop_contract.py` produces a physical-weight/visit-cache map and per-projection geometry and dispatch accounting. Optional checkpoint inspection checks native FP32 safetensors metadata (names, shapes, extents), without loading payloads. This is not a checkpoint content digest or a real-model run.
- `projection_bridge.py` accepts packed P16 weights, original native signed qx, sx, bx and little-endian f16 scale bytes. Streams raw group dots and incrementally reconstructs f32 in original group order with scalar or FMA accumulation. Returns a new output only after packet checks. It is a batch-one dense projection **shadow** API, not yet a replacement for Rust LinearOp.forward.
- Explicit HRX Python host-runtime adapter loads only matching source/artifact hashes, target, rounds and unfolded ABI; checks AMD sysfs identity and runtime target; requires device opt-in; no CPU fallback. Fresh buffers per packet, context poisoned on dispatch errors. Physical runtime execution is untested. The compact target must exactly match the runtime's reported name; no implicit partition override. Use trusted local receipts, external process timeout and device inspection after a failure.

## Measured and compiled evidence

DG-NPU-02 hosted run [46352166964](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46352166964) at f0858c6 succeeded in both projection jobs: 6 single-tile and 18 streaming compiler variants. Earlier pinned Rust scalar and VNNI parity: 36 cases each, 1560 exact FP32 results. Repository pytest 699 passed / 14 skipped; three workflows failed on I001 twice and B023 once. This commit fixes those three reported issues. New full CI pending.

New local optimized GCC and GCC UBSan tests each passed five unit tests and 1318 bitwise projection output comparisons across partial row tiles, partial K groups, multiple K chunks, both accumulation policies, checkpoint metadata and artifact/device gates. Reference path is the previously qualified CPU per-tile kernel and accumulator; this is not an independent real-weight or full-model parity test. Five changed source hashes match local files. Native AIE toolchain and hardware remain unavailable locally.

## Architecture cost model

Default byte-minimizing fixed-variant planner (ties prefer fewer calls), per token across 24 visits, excluding LM head: 336 calls, 803209216 logical packed-weight input bytes including padding, 776994816 useful packed bytes; 449314816 bytes unique block weights before scales. Head adds 24 calls and 50331648 packed bytes. The minimum-submit alternative for core QKV uses one 280-round stream but pads 3145728 useful bytes to 18350080, so it is not the default. These are logical payloads, not measured external DRAM or runtime latency. Full 1B weight arena cannot be assumed to fit in compute-tile SRAM. Weight reuse at the host/device-buffer level does not prove tile residency.

```sh
cd Agonist/npu_runner
python loop_contract.py --architecture aleph1b
python loop_contract.py --architecture baby3 --width 512 --heads 8 --kv 2 --ff 1536 --reasoning 8 --answer 0
python loop_contract.py --architecture aleph1b --checkpoint /local/native/model.safetensors
c++ -std=c++17 -O2 -ffp-contract=off -shared -fPIC q4p16_dot.cc q4p16_host.cc stream_cpu.cc -o /tmp/dg_bridge.so
DG_Q4P16_LIB=/tmp/dg_bridge.so python -m unittest -v test_bridge
```

Next capture a native real-weight projection and its actual quantized activation/scales; compare full projected f32 output against CPU with the corresponding scalar/FMA policy. Then integrate the dense LinearOp boundary with transactional failure handling, retain attention, KV and adaptive schedule on CPU, and verify visit-level logits before any performance claims. No real checkpoint execution, full model offload, in-place Rust backend or speedup claim. The existing Hydrogen hardware-test branch #188 remains untouched.
