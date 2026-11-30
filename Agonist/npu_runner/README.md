# DG-NPU-01: architecture-faithful Q4P16 projection slice

This isolated pilot targets the native DataGoblin/Aleph CPU runner at commit `cbaf5ea83b5c0b156bcb5b1cd53b65763ff2c382`, especially `Agonist/cpu_runner/native_kernels/src/{quant,kernels_p16,model}.rs`. The 1B configuration has hidden width 2048, core FF width 8960, 14 physical blocks and default 24 visits. The packed Q4P16 layout is group-64, 16 output rows, 8 chunks of 8 K values per group, 4 bytes per row/chunk, low/high nibbles biased by +8. Native f16 weight scales and the existing activation quantizer are unchanged.

The AIE candidate consumes one 16384-byte packed tile and 2048 signed activation bytes and returns 512 group-major signed i32 raw nibble dot sums (2048 bytes). Max absolute raw group sum <= 64*15*128. A 16-row tile at K=8960 uses five invocations; the last has 12 valid groups and neutral padding. Host reduction takes the original decoded f16 scales, sx and bx, preserving group order. Scalar policy uses separate float operations, while fused policy uses two explicit fmas per group as in the CPU VNNI kernel. No replacement of activation quantization, layernorm, attention, KV cache, model scheduling or SwiGLU.

## Local evidence

Optimized GCC and GCC UBSan builds each passed 48 integer cases over 6 input widths (43776 group results), three malformed input rejections, and 1280 independently reconstructed float output values. Local source hashes were checked against the uploaded Git blobs. These are synthetic numeric fixtures using the actual packed format, not model checkpoint output evidence. Rust and AIE toolchains are unavailable locally; hosted CI will directly compare against the original pinned Rust packer, activation quantizer and scalar GEMV (36 cases), plus native VNNI when available, and attempt 3 folded / 3 unfolded AIE builds. No hardware run.

```sh
cd Agonist/npu_runner
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off -shared -fPIC \
  q4p16_dot.cc q4p16_host.cc -o /tmp/dg_q4p16.so
DG_Q4P16_LIB=/tmp/dg_q4p16.so python test_q4p16.py
DG_Q4P16_LIB=/tmp/dg_q4p16.so python test_accumulate.py
```

## Next gate

After Hydrogen qualifies the native runtime, compile and execute this projection kernel via the HRX host with the appropriate 16384/2048/2048 byte buffer ABI. Validate full group output packets and then the reconstructed f32 projections using small real checkpoint slices, captured native qx/sx/bx and original f16 scales. Only then attempt batched streaming of output row tiles across multiple AIE cores and a Rust LinearOp backend. A naive full gate/up projection would require 1120 individual 16-row tile calls at K=2048; full MLP offload requires batching and a measured bandwidth/dispatch plan. No whole-layer, real-weight, latency, numerical parity on silicon or speedup claim. Avoid replacing the existing CPU path until end-to-end logits and task parity pass.

This stacked change leaves PR #188's pinned hardware-test commit and existing artifact source hashes intact.
