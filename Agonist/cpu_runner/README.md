# Aleph / Baby Goblin Threaded CPU Inference Engine (CPU-LOOP-01, 02 & 03)

A reusable, zero-GPU, CPU-native Rust SIMD runtime for weight-tied looped Transformers — optimized and qualified for the real **1B (999,352,320-param) 100M-token DataGoblin / Aleph checkpoint** (`14` physical blocks, `24` logical visits `[0, 1..10, 1..10, 11, 12, 13]`) and the **3-layer deeply-looped Baby Goblin** architecture (`P = 3` physical blocks).

- **[`CPU_LOOP_03_REPORT.md`](CPU_LOOP_03_REPORT.md)** — **43.1 tok/s single-stream Q4 & 251.1 tok/s batched (B=16)** on the real 1B 100M checkpoint (`1.15 GB` RSS, beating CPU-only `llama.cpp` across `Q4_0`, `Q8_0`, and `BF16`), `Prepacked16` 64B-aligned AVX-512 VNNI/BF16 kernels, zero-alloc GQA-4 attention, guided work-stealing, `auto_cpu_config`, and persistent `.alephp` packed checkpoints (`3.8s` SHA-256 verified cold-load).
- **[`CPU_LOOP_02_REPORT.md`](CPU_LOOP_02_REPORT.md)** — Real 100M vs 10M qualification (`256` prompts + `64×8`-tok decode across FP32/BF16/Q8/Q4), Stage B adaptive-KV & cyclic-vs-block-major semantic repairs, OS hardware telemetry audit, trained recurrent depth map (`R=1..4`), and SVD vs core-pruning compression retention.
- **[`CPU_LOOP_01_REPORT.md`](CPU_LOOP_01_REPORT.md)** — Baby Goblin 3-layer CPU architecture performance map, L1/L2/L3/DRAM roof curves, matched-FLOPs vs conventional comparisons, and initial SIMD/threading design.

## Native Rust SIMD Backend

`Agonist/cpu_runner/native_kernels/` is a **zero-dependency** Rust crate compiled to a shared library (`aleph_cpu_kernels.{dll,so,dylib}`) with runtime CPUID dispatch:

- **ISA tiers:** `AVX-512F + AVX-512 VNNI (vpdpbusd) + AVX-512 BF16 (vdpbf16ps) + F16C`, `AVX2 + FMA`, and portable `Scalar` fallback.
- **Weight formats & layouts:** `fp32`, `bf16` (`2.0 B/wt`), `q8` (`1.125 B/wt`), `q4` (`0.53125 B/wt` with `f16` scales in `prepacked16`), with `prepacked16` (64B-aligned 16-row K4-interleaved SOA tiles + `8×16` register-blocked batched GEMM, default), `prepacked4`, and `row_major`.
- **Threading & hybrid-CPU scheduling:** Lock-free guided self-scheduling persistent worker pool, `auto_cpu_config()` topology selector, OS-default / group bitmasks (`ccx0_group`, `physical_group`) / 1-bit pinning, and `ccx_split` dual-pool execution.
- **Looped Transformer & persistence features:** Fused QKV & Gate+Up GEMMs, AVX-512 fast `SiLU*Up`/RMSNorm/activation quantization, zero-alloc 4-way GQA grouped SIMD attention, persistent `.alephp` packed checkpoints with pure-Rust SHA-256 payload & source binding, explicit adaptive-KV semantics (`fixed`, `monotonic`, `masked`, `replay`), separate `cyclic` vs `block_major` architecture identities, phase-level decode profiling (`profile_decode`), and zero-mmap streaming `safetensors` loading.

## Build & Run

Build the native SIMD library (requires Rust toolchain, ~7s, zero external crates):

```bash
cd Agonist/cpu_runner/native_kernels && cargo build --release
# or via Python helper:
python -c "from Agonist.cpu_runner.native_backend import build_native_library; print(build_native_library())"
```

Run self-tests, Baby Goblin 3-layer CLI, full benchmark suite, and regression tests:

```bash
python Agonist/cpu_runner/engine.py --selftest --threads 4
python -m pytest Agonist/cpu_runner/test_cpu_runner.py -v

# 3-layer deeply-looped Baby Goblin (width=512, R=8 -> 24 logical visits)
python Agonist/cpu_runner/engine.py --baby-goblin-3l --width 512 --reasoning 8 --dtype q4 --backend native --threads 4 --affinity p_cores_only --batch 1 --prompt 32 --steps 24
python Agonist/cpu_runner/engine.py --baby-goblin-3l --width 512 --reasoning 8 --dtype bf16 --backend native --exec-mode ccx_split --batch 32 --prompt 32 --steps 24

# Full 11-axis Baby Goblin 3-layer qualification sweep & charts
python Agonist/cpu_runner/bench_baby_goblin.py --out Agonist/cpu_runner/baby_goblin_3l_receipt.json
python Agonist/cpu_runner/generate_charts.py

# Real native 1B Baby Goblin / Aleph checkpoint qualification (zero-mmap streaming)
python Agonist/cpu_runner/qualify_real_checkpoint.py --checkpoint <path/to/native/model.safetensors> --token-checks <path/to/token_checks.json>
```

## Python Inference API

```python
from Agonist.cpu_runner.engine import AlephCPU, Config, ThreadedRunner, configure_threads

# 3-layer deeply-looped Baby Goblin
cfg = Config.baby_goblin_3l(width=512, heads=8, kv=2, core_ff=1536, vocab=49152)
model = AlephCPU(cfg).prepare(
    "q4",
    backend="native",
    threads=4,
    affinity="p_cores_only",
    kv_dtype="bf16",
)
sess = model.session(batch=1, capacity=2048, reasoning=8, answer=0)
logits = sess.advance(prompt_ids)
tokens, executed_visits = sess.decode_loop(logits.argmax(-1), steps=64)

# Or existing PR #129 API (100% backwards-compatible)
configure_threads(4)
model = AlephCPU.load(native_path, native_sha256, dtype="bf16", backend="native")
with ThreadedRunner(model, max_batch=8, queue_size=32, wait_ms=3) as runner:
    fut = runner.submit(prompt_ids, 32, reasoning=2, answer=1)
    out = fut.result()
```

## Headline Measurements (AMD Ryzen AI 9 365, Zen 5 AVX-512)

| Configuration (BabyGoblin-3L-512, 24 logical visits) | Backend | Batch | Aggregate Decode TPS | Per-Stream TPS |
|---|---|---:|---:|---:|
| PyTorch FP32 (`4T`) | `torch` | 1 / 8 | 32.1 / 165.4 | 32.1 / 20.7 |
| PyTorch BF16 (`4T`) | `torch` | 1 / 8 | 36.8 / 205.6 | 36.8 / 25.7 |
| Native `Q4_0` (`4T` CCX0-local, `5.1 MB` L3-resident) | `native` | 1 | **357.2** | **357.2** |
| Native `Q4_0` (`10T_CCX_Split`, `B=32`) | `native` | 32 | **437.7** | 13.7 |
| Native `BF16` (`vdpbf16ps`, `4T_P`, `B=64`) | `native` | 64 | **903.8** | 14.1 |
| Matched-FLOPs `Q4` Looped `3L×8` (`5.1 MB`) vs Unrolled `24L×1` (`40.8 MB`) | `native` | 1 | **142.8 vs 73.0** (**1.96×**) | **142.8 vs 73.0** |
| Real 1B Baby Goblin (`native/model.safetensors`, `Q4_0` & `Q8_0`) | `native` | 1 | **4/4 exact top-1** vs FP32 | <1.0 GB peak RAM |
