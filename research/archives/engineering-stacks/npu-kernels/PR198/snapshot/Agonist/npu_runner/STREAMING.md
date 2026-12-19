# DG-NPU-02: streaming packed projection

## Evidence from DG-NPU-01

Hosted [run 46350870612](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46350870612) at b27b81e passed the original packed-layout tests under optimized and UBSan builds, 36 scalar and 36 AVX-512 VNNI comparisons against the pinned CPU runner (1,560 bitwise FP32 outputs), and six AIE/XCLBIN builds (three targets, both DDR patch ABIs). Full repository pytest passed 699 tests with 14 skips; three workflows failed because of a single SIM108 lint error in test_q4p16.py, corrected in this stage.

## Graph

Four workers acquire one broadcast 2048-byte activation vector, then process fixed counts of 16-row packed weight tiles. Split and join FIFOs reside at the memory-tile boundary; input/output stream elements are 64 KiB and 8 KiB respectively. Each worker's double-buffered weight and dot slots use 32 KiB + 4 KiB, with another 2 KiB activation buffer. Exact placement, resource allocation and DMA schedule are compiler gates, not assumed. Every output tile contains 512 raw i32 group sums in original group order. The existing host scale/zero-point reduction remains unchanged.

| Variant | Rows per submit | Weight input bytes | Dot output bytes | Intended role |
| --- | ---: | ---: | ---: | --- |
| 8 rounds | 512 | 524288 | 65536 | bounded first hardware smoke |
| 32 rounds | 2048 | 2097152 | 262144 | down projection chunk |
| 280 rounds | 17920 | 18350080 | 2293760 | full fused gate/up projection |

Host packet construction is K-chunk-major and row-batch-major, with no repacking for full K=2048 contiguous batches. Last K groups are padded with zero activations. Unused row slots use raw zero nibbles and their outputs are rejected if nonzero. Reassembly preserves original tile-major, group-major ordering; full packet length and integer bounds are validated. Padded output rows within the last upstream tile are preserved for later reduction and slicing.

For the 1B core MLP, gate/up requires 1120 single-tile calls or 35 pilot stream calls; the largest candidate represents one submission. Down (2048 x 8960) requires 640 single-tile calls or five 32-round submissions, with the final K chunk padded. These are schedule counts; not latency or throughput measurements. The largest buffers and actual shim DMA descriptor limits must be qualified before physical execution. Raw sums still consume host bandwidth and require CPU reconstruction. No claims about acceleration, cross-submission residency, model logits or real-checkpoint fidelity.

## Local qualification

Optimized GCC and GCC UBSan each passed five synthetic full-shape or edge-shape comparisons against the previously qualified individual-tile C kernel: 894,000 group dots per run, four malformed-output rejections, full gate/up and down geometry, and exact expected submission counts. Prior 48 integer cases and 1,280 floating accumulation comparisons also passed after the lint fix. These are CPU comparisons; the four-worker schedule is emulated serially.

```sh
cd Agonist/npu_runner
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off -shared -fPIC \
  q4p16_dot.cc q4p16_host.cc stream_cpu.cc -o /tmp/dgstream.so
DG_Q4P16_LIB=/tmp/dgstream.so python test_stream.py
```

CI extends the original compiler matrix with 18 streaming builds (3 targets, 3 fixed stream lengths, 2 DDR ABIs). Preserve compiler artifacts and failures; a successful compile is not a hardware result. Next qualify a native HRX stream runner with independent output fixtures, start from 8 rounds on actual silicon, and measure the larger transfers before integrating the real CPU engine. The hardware smoke-test branch #188 remains untouched.
