# XDNA-LOOP-04: four-shard finite resident-weight session

Status: CPU numerical/schedule qualification; IRON 1.4.5 candidate graph, not lowered or executed on NPU. This is an isolated synthetic recurrence, not Baby Goblin inference. Weight residency is within one graph invocation containing four independent jobs, not across runtime submissions.

## Layout and protocol

Four 64-row workers each receive one 16 KiB packed INT8 shard of a 256x256 dense matrix. Each worker holds its FIFO element for all 32 scheduled rounds (4 jobs x 8 rounds). Weight packing interleaves eight output rows across every input column; the inner eight independent accumulators admit SIMD without horizontal reductions. The largest magnitude dot is 256*128*32768 = 2^30, so signed 32-bit arithmetic is sufficient; division truncates toward zero. CPU Clang -O3 -march=native generated vector multiply/add instructions; AIE SIMD has not been demonstrated.

The fifth worker holds the input and output batch, broadcasts one 272-word state packet, then gathers four 64-word dot vectors. It applies the residual, clamps to i16, updates max delta and exits a job logically after its bounded policy permits. A round after convergence, depth cap or invalid input still sends and receives tokens, but the row workers skip all MACs. Every worker processes the same fixed 32-round count before releasing its weight buffer. This avoids dynamic token counts, but deadlock-free placement/routing and physical timing still require compilation and device evidence. Each worker requires one 16 KiB weight element, state and result FIFO buffers, and code/stack; actual compiler memory reports control feasibility. Coordinator state is separate. No persistent context across graph invocations.

## Local qualification

```sh
make -f session.mk test-session
make -f session.mk clean-session
c++ -O2 -std=c++17 -shared -fPIC row256.cc session256.cc session256_cpu.cc -o /tmp/dg_session256.so
python iron_session256.py --cpu-lib /tmp/dg_session256.so
```

Optimized GCC and Clang ASan/UBSan: 128 sessions, 512 jobs, 448 valid / 64 invalid, 114,688 state coordinates, 1,728 active / 4,096 scheduled rounds. All valid output state, depth, residual and convergence fields match the independent C reference; invalid outputs and padding are checked. The separate Python arbitrary-precision oracle checked five sessions (20 jobs, five invalid), including extremal weights/states. CPU simulation invokes row shards sequentially and is not an NPU performance proxy.

## Traffic model per four-job session

| Accounting | Logical bytes |
|---|---:|
| Batch with one weight upload | 74,240 |
| Reload matrix per job | 270,848 |
| Reload per fixed-depth round | 2,166,784 |
| Sum of internal consumer payloads (32 rounds) | 172,032 |

These are exact packet sizes, excluding descriptor/cache/padding overhead; internal consumer bytes count broadcast once per recipient, not physical link traffic. The naive reload baselines are hypothetical. A weight-resident runtime may approach or outperform this design. Early exit saves arithmetic but not FIFO rounds in this finite protocol.

## Hardware gate

Run the previous native firmware probe and record the actual Ryzen AI device, toolchain and firmware. On a matching installed Linux IRON toolchain with supported permissions and sufficient tiles, use:

```sh
timeout 300s python iron_session256.py --run-npu --toolchain-id '<exact installed revisions>' > session256-receipt.json
```

The candidate graph requests the NPU explicitly and checks results against the Python oracle. Verify actual device execution, link/route feasibility, bounded termination, real DMA traffic, SIMD lowering and physical timing from compiler/runtime logs. Do not assume the timeout cancels a stuck device command. No hardware job is automatically launched by CI. The next iteration should compare the fixed token protocol against safe dynamic termination and an optimized host-managed resident-weight baseline.

References: [IRON multicore](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-2/section-2e/), [IRON API](https://xilinx.github.io/mlir-aie/1.4.5/api/iron/), [AMD tile memory](https://docs.amd.com/r/2026.1-English/ug1603-ai-engine-ml-kernel-graph/AI-Engine-Data-Memory).
