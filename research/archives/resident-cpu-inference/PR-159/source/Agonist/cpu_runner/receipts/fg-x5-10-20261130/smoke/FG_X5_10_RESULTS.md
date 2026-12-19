# FG-X5.10 real-checkpoint qualification

Preset: smoke; native threads: 2.
Source commit: 1e5df4d77ab7800d513352326fcdeacf090416f7.
CPU-only; fixed 24-visit K=2 target; Q4 P16. Same-ISA greedy parity required.
Fixture, oracle and kernel microbenchmarks are separate from real model speed.

## Operations

| Stage | Status | Reason / log |
|---|---|---|
| build | complete | runs\fg-x5-10-real-smoke\build.log |
| kernel | complete | runs\fg-x5-10-real-smoke\kernel\worker.log |
| 100m | complete | runs\fg-x5-10-real-smoke\100m\worker.log |
| latest | complete | runs\fg-x5-10-real-smoke\latest\worker.log |

## Kernel projections

Synthetic weights. Throughput does not establish full-model acceleration.

| N x K | Batch | ISA | us/call | Effective weight GB/s |
|---|---:|---|---:|---:|
| 2048 x 2048 | 1 | avx2 | 81.40 | 27.37 |
| 2048 x 2048 | 1 | scalar | 454.60 | 4.90 |
| 2048 x 2048 | 1 | avx512 | 36.55 | 60.96 |
| 2048 x 2048 | 1 | auto | 32.50 | 68.56 |
| 2048 x 2048 | 2 | auto | 38.05 | 58.56 |
| 2048 x 2048 | 2 | avx2 | 136.95 | 16.27 |
| 2048 x 2048 | 2 | scalar | 914.45 | 2.44 |
| 2048 x 2048 | 2 | avx512 | 36.35 | 61.30 |
| 2048 x 2048 | 3 | avx2 | 91.70 | 24.30 |
| 2048 x 2048 | 3 | scalar | 1387.10 | 1.61 |
| 2048 x 2048 | 3 | avx512 | 39.70 | 56.13 |
| 2048 x 2048 | 3 | auto | 37.00 | 60.22 |
| 2048 x 2048 | 4 | avx512 | 40.65 | 54.81 |
| 2048 x 2048 | 4 | avx2 | 144.55 | 15.41 |
| 2048 x 2048 | 4 | scalar | 1848.55 | 1.21 |
| 2048 x 2048 | 4 | auto | 50.75 | 43.91 |
| 2048 x 2048 | 8 | scalar | 3687.55 | 0.60 |
| 2048 x 2048 | 8 | avx2 | 236.45 | 9.42 |
| 2048 x 2048 | 8 | avx512 | 70.40 | 31.65 |
| 2048 x 2048 | 8 | auto | 82.65 | 26.96 |
| 2048 x 2048 | 9 | avx512 | 84.10 | 26.49 |
| 2048 x 2048 | 9 | avx2 | 298.30 | 7.47 |
| 2048 x 2048 | 9 | scalar | 4083.00 | 0.55 |
| 2048 x 2048 | 9 | auto | 81.25 | 27.42 |
| 2048 x 2048 | 17 | avx2 | 558.45 | 3.99 |
| 2048 x 2048 | 17 | scalar | 8127.00 | 0.27 |
| 2048 x 2048 | 17 | avx512 | 144.10 | 15.46 |
| 2048 x 2048 | 17 | auto | 147.40 | 15.12 |
| 2048 x 2048 | 32 | avx512 | 262.40 | 8.49 |
| 2048 x 2048 | 32 | auto | 260.85 | 8.54 |
| 2048 x 2048 | 32 | scalar | 18795.75 | 0.12 |
| 2048 x 2048 | 32 | avx2 | 843.00 | 2.64 |
| 2048 x 8960 | 1 | auto | 86.30 | 112.96 |
| 2048 x 8960 | 1 | avx2 | 248.00 | 39.31 |
| 2048 x 8960 | 1 | avx512 | 84.50 | 115.37 |
| 2048 x 8960 | 1 | scalar | 1994.90 | 4.89 |
| 2048 x 8960 | 2 | scalar | 4176.75 | 2.33 |
| 2048 x 8960 | 2 | avx2 | 320.70 | 30.40 |
| 2048 x 8960 | 2 | auto | 121.65 | 80.14 |
| 2048 x 8960 | 2 | avx512 | 140.10 | 69.58 |
| 2048 x 8960 | 3 | auto | 171.55 | 56.83 |
| 2048 x 8960 | 3 | scalar | 7387.15 | 1.32 |
| 2048 x 8960 | 3 | avx2 | 397.55 | 24.52 |
| 2048 x 8960 | 3 | avx512 | 181.15 | 53.81 |
| 2048 x 8960 | 4 | avx2 | 497.55 | 19.59 |
| 2048 x 8960 | 4 | auto | 184.50 | 52.84 |
| 2048 x 8960 | 4 | scalar | 8747.55 | 1.11 |
| 2048 x 8960 | 4 | avx512 | 172.95 | 56.37 |
| 2048 x 8960 | 8 | avx2 | 1007.80 | 9.67 |
| 2048 x 8960 | 8 | avx512 | 339.00 | 28.76 |
| 2048 x 8960 | 8 | scalar | 17880.30 | 0.55 |
| 2048 x 8960 | 8 | auto | 536.85 | 18.16 |
| 2048 x 8960 | 9 | avx2 | 2325.15 | 4.19 |
| 2048 x 8960 | 9 | auto | 672.60 | 14.49 |
| 2048 x 8960 | 9 | avx512 | 1022.20 | 9.54 |
| 2048 x 8960 | 9 | scalar | 45341.75 | 0.22 |
| 2048 x 8960 | 17 | avx2 | 3801.60 | 2.56 |
| 2048 x 8960 | 17 | avx512 | 1101.80 | 8.85 |
| 2048 x 8960 | 17 | auto | 998.65 | 9.76 |
| 2048 x 8960 | 17 | scalar | 94587.45 | 0.10 |
| 2048 x 8960 | 32 | scalar | 122078.55 | 0.08 |
| 2048 x 8960 | 32 | auto | 2428.95 | 4.01 |
| 2048 x 8960 | 32 | avx2 | 5932.95 | 1.64 |
| 2048 x 8960 | 32 | avx512 | 1734.70 | 5.62 |
| 8960 x 2048 | 1 | avx2 | 429.70 | 22.69 |
| 8960 x 2048 | 1 | auto | 226.25 | 43.09 |
| 8960 x 2048 | 1 | scalar | 3472.70 | 2.81 |
| 8960 x 2048 | 1 | avx512 | 201.00 | 48.50 |
| 8960 x 2048 | 2 | avx2 | 639.75 | 15.24 |
| 8960 x 2048 | 2 | avx512 | 319.10 | 30.55 |
| 8960 x 2048 | 2 | auto | 163.60 | 59.59 |
| 8960 x 2048 | 2 | scalar | 6543.95 | 1.49 |
| 8960 x 2048 | 3 | scalar | 9812.45 | 0.99 |
| 8960 x 2048 | 3 | avx512 | 527.75 | 18.47 |
| 8960 x 2048 | 3 | auto | 469.95 | 20.74 |
| 8960 x 2048 | 3 | avx2 | 702.35 | 13.88 |
| 8960 x 2048 | 4 | auto | 314.45 | 31.00 |
| 8960 x 2048 | 4 | avx512 | 273.65 | 35.62 |
| 8960 x 2048 | 4 | scalar | 15715.75 | 0.62 |
| 8960 x 2048 | 4 | avx2 | 840.90 | 11.59 |
| 8960 x 2048 | 8 | auto | 832.75 | 11.71 |
| 8960 x 2048 | 8 | avx512 | 894.05 | 10.90 |
| 8960 x 2048 | 8 | avx2 | 2294.90 | 4.25 |
| 8960 x 2048 | 8 | scalar | 26786.35 | 0.36 |
| 8960 x 2048 | 9 | avx512 | 691.55 | 14.10 |
| 8960 x 2048 | 9 | auto | 734.25 | 13.28 |
| 8960 x 2048 | 9 | scalar | 42137.00 | 0.23 |
| 8960 x 2048 | 9 | avx2 | 2550.10 | 3.82 |
| 8960 x 2048 | 17 | avx512 | 1362.30 | 7.16 |
| 8960 x 2048 | 17 | scalar | 77485.60 | 0.13 |
| 8960 x 2048 | 17 | avx2 | 4207.90 | 2.32 |
| 8960 x 2048 | 17 | auto | 1088.10 | 8.96 |
| 8960 x 2048 | 32 | scalar | 129011.90 | 0.08 |
| 8960 x 2048 | 32 | auto | 2040.20 | 4.78 |
| 8960 x 2048 | 32 | avx2 | 5512.80 | 1.77 |
| 8960 x 2048 | 32 | avx512 | 1988.10 | 4.90 |
| 49152 x 2048 | 1 | avx512 | 1594.00 | 33.55 |
| 49152 x 2048 | 1 | avx2 | 3291.35 | 16.25 |
| 49152 x 2048 | 1 | auto | 1689.50 | 31.65 |
| 49152 x 2048 | 1 | scalar | 26557.15 | 2.01 |
| 49152 x 2048 | 2 | auto | 1395.40 | 38.32 |
| 49152 x 2048 | 2 | avx2 | 3568.10 | 14.99 |
| 49152 x 2048 | 2 | avx512 | 1478.20 | 36.18 |
| 49152 x 2048 | 2 | scalar | 58951.25 | 0.91 |
| 49152 x 2048 | 3 | scalar | 66231.90 | 0.81 |
| 49152 x 2048 | 3 | auto | 2515.10 | 21.26 |
| 49152 x 2048 | 3 | avx2 | 3451.20 | 15.50 |
| 49152 x 2048 | 3 | avx512 | 2086.40 | 25.63 |
| 49152 x 2048 | 4 | auto | 2147.25 | 24.91 |
| 49152 x 2048 | 4 | avx512 | 2641.75 | 20.24 |
| 49152 x 2048 | 4 | avx2 | 5104.15 | 10.48 |
| 49152 x 2048 | 4 | scalar | 85764.65 | 0.62 |
| 49152 x 2048 | 8 | auto | 3554.55 | 15.04 |
| 49152 x 2048 | 8 | avx512 | 4326.25 | 12.36 |
| 49152 x 2048 | 8 | avx2 | 7899.50 | 6.77 |
| 49152 x 2048 | 8 | scalar | 173916.90 | 0.31 |
| 49152 x 2048 | 9 | auto | 3445.05 | 15.52 |
| 49152 x 2048 | 9 | avx2 | 10111.15 | 5.29 |
| 49152 x 2048 | 9 | scalar | 197908.55 | 0.27 |
| 49152 x 2048 | 9 | avx512 | 3922.60 | 13.63 |
| 49152 x 2048 | 17 | avx2 | 15990.40 | 3.34 |
| 49152 x 2048 | 17 | scalar | 327885.85 | 0.16 |
| 49152 x 2048 | 17 | avx512 | 5353.05 | 9.99 |
| 49152 x 2048 | 17 | auto | 5776.05 | 9.26 |
| 49152 x 2048 | 32 | scalar | 853415.05 | 0.06 |
| 49152 x 2048 | 32 | avx512 | 10053.10 | 5.32 |
| 49152 x 2048 | 32 | avx2 | 41001.65 | 1.30 |
| 49152 x 2048 | 32 | auto | 9374.55 | 5.70 |

Synthetic memory-read bandwidth: 8 MiB: 28.82 GB/s, 64 MiB: 24.96 GB/s, 256 MiB: 31.72 GB/s.

## 100m

Identity: `1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991`.
Primary ISA: auto; source bytes rehashed: True.
Packed identity: `666c9dd6e0884e6075624263212a93b5ded1faf41d1fa7cde554ef5888e54baa`.
Panel SHA: `612efb822db3eb574a7a6e90ac94bae0e29e10d12820f7cb59ef930afa9a0db7`.
Fit/calibration teacher collection and head fitting: 16.13 s. Neural block: none.

### Native serial profiling (instrumented)

| Phase | Share of decode |
|---|---:|
| gate_up | 51.04% |
| down_proj | 25.09% |
| qkv | 9.54% |
| o_proj | 6.40% |
| lm_head | 5.60% |
| attn | 0.98% |
| silu_mul | 0.52% |
| rope_kv | 0.29% |
| sched_other | 0.24% |
| rmsnorm | 0.17% |
| residual | 0.11% |
| embed | 0.00% |
Quantization and barrier waits are overlapping subsets, not additional phases.

### Instrumented verifier phases

| Block | Rejected | Fused | KV scan ms | Core ms | Readout ms | Argmax ms | Rollback ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 2 | False | False | 0.002 | 19.832 | 1.243 | 0.086 | 0.001 |
| 2 | False | True | 0.004 | 29.225 | 1.630 | 0.000 | 0.001 |
| 2 | True | False | 0.004 | 24.214 | 1.382 | 0.104 | 0.002 |
| 2 | True | True | 0.003 | 26.620 | 1.825 | 0.000 | 0.002 |
| 5 | False | False | 0.003 | 47.740 | 3.171 | 0.212 | 0.001 |
| 5 | False | True | 0.003 | 63.901 | 4.285 | 0.000 | 0.003 |
| 5 | True | False | 0.002 | 53.169 | 3.267 | 0.220 | 0.002 |
| 5 | True | True | 0.007 | 65.254 | 2.394 | 0.000 | 0.001 |
| 9 | False | False | 0.003 | 106.191 | 6.114 | 0.398 | 0.001 |
| 9 | False | True | 0.002 | 75.762 | 3.790 | 0.000 | 0.001 |
| 9 | True | False | 0.003 | 80.188 | 3.913 | 0.487 | 0.003 |
| 9 | True | True | 0.002 | 73.543 | 3.644 | 0.000 | 0.002 |
| 17 | False | False | 0.002 | 111.914 | 7.049 | 0.768 | 0.001 |
| 17 | False | True | 0.003 | 123.006 | 7.160 | 0.000 | 0.001 |
| 17 | True | False | 0.002 | 112.969 | 7.592 | 0.972 | 0.003 |
| 17 | True | True | 0.003 | 111.722 | 6.793 | 0.000 | 0.003 |
| 32 | False | False | 0.003 | 177.605 | 11.331 | 1.243 | 0.001 |
| 32 | False | True | 0.002 | 208.223 | 12.289 | 0.000 | 0.001 |
| 32 | True | False | 0.003 | 188.211 | 15.192 | 1.398 | 0.002 |
| 32 | True | True | 0.002 | 215.524 | 12.039 | 0.000 | 0.002 |
Instrumented control includes scratch allocation; these are diagnostic phase times.

### Same-ISA qualification

| ISA | Serial decode TPS | Same-ISA parity | Match to auto |
|---|---:|---|---|
| scalar | 3.59 | True | True |
| avx2 | 25.10 | True | True |
| avx512 | 33.68 | True | True |
| auto | 44.90 | True | True |

### 16 output tokens

Calibration-selected route: {'short': 'compact_adaptive', 'medium': 'ordinary'}.

| Arm | Parity / planned | Request TPS | Speedup | Lower 95% | Acceptance |
|---|---:|---:|---:|---:|---:|
| ordinary | 7/7 | 26.214 | 1.000 | 1.000 | - |
| compact_lookup | 7/7 | 24.897 | 0.950 | 0.728 | 0.458 |
| lookup_full | 7/7 | 26.042 | 0.993 | 0.821 | 0.458 |
| compact_adaptive | 7/7 | 29.068 | 1.109 | 0.847 | 0.705 |
| adaptive_full | 7/7 | 29.618 | 1.130 | 0.885 | 0.705 |
| token_table | 7/7 | 21.894 | 0.835 | 0.743 | 0.168 |
| token_only | 7/7 | 21.508 | 0.820 | 0.678 | 0.074 |
| compiled_local | 7/7 | 35.189 | 1.342 | 1.069 | 0.689 |
| compiled_online | 7/7 | 33.991 | 1.297 | 1.043 | 0.689 |
| host_gate | 7/7 | 30.433 | 1.161 | 0.985 | 0.636 |
| neural_known | 7/7 | 19.089 | 0.728 | 0.594 | 0.073 |
| fused_adaptive | 7/7 | 34.557 | 1.318 | 1.062 | 0.705 |
| fused_lookup | 7/7 | 28.568 | 1.090 | 0.957 | 0.458 |
| fused_compiled_local | 7/7 | 31.051 | 1.185 | 0.987 | 0.689 |
| neural_full | 7/7 | 19.663 | 0.750 | 0.623 | 0.084 |
| neural_blind | 7/7 | 20.736 | 0.791 | 0.673 | 0.060 |
| neural_pca | 7/7 | 18.446 | 0.704 | 0.601 | 0.047 |
| neural_logit | 7/7 | 26.690 | 1.018 | 0.855 | 0.190 |
| neural_bpd | 7/7 | 22.901 | 0.874 | 0.740 | 0.236 |
| neural_shuffled_gate | 7/7 | 23.050 | 0.879 | 0.749 | 0.195 |
| neural_rlt | 7/7 | 22.585 | 0.862 | 0.782 | 0.167 |
| lookup_b3 | 7/7 | 28.379 | 1.083 | 0.902 | 0.667 |
| oracle_b3 | 7/7 | 47.085 | 1.796 | 1.598 | 1.000 |
| oracle_b9 | 7/7 | 58.911 | 2.247 | 1.861 | 1.000 |
Pareto candidates (diagnostic, held set): compiled_local, fused_adaptive.
Fused verifier accounting parity: {'fused_adaptive': True, 'fused_lookup': True, 'fused_compiled_local': True}.
Keep ordinary fused decoding as the default; the conservative host gate did not pass.
Geometry proxy vs logit-only: speedup 0.874 vs 1.018. This is not a causal BPD intervention.

## latest

Identity: `921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a`.
Primary ISA: auto; source bytes rehashed: True.
Packed identity: `99d05a3f569dacdea86ca1277914ef7808110ca39ddfedaec9d8516953e9124c`.
Panel SHA: `612efb822db3eb574a7a6e90ac94bae0e29e10d12820f7cb59ef930afa9a0db7`.
Fit/calibration teacher collection and head fitting: 19.58 s. Neural block: none.

### Native serial profiling (instrumented)

| Phase | Share of decode |
|---|---:|
| gate_up | 52.38% |
| down_proj | 23.53% |
| qkv | 9.90% |
| o_proj | 6.71% |
| lm_head | 5.53% |
| attn | 0.85% |
| silu_mul | 0.42% |
| rope_kv | 0.23% |
| sched_other | 0.18% |
| rmsnorm | 0.15% |
| residual | 0.11% |
| embed | 0.00% |
Quantization and barrier waits are overlapping subsets, not additional phases.

### Instrumented verifier phases

| Block | Rejected | Fused | KV scan ms | Core ms | Readout ms | Argmax ms | Rollback ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 2 | False | False | 0.010 | 87.624 | 4.381 | 0.135 | 0.001 |
| 2 | False | True | 0.008 | 110.468 | 5.531 | 0.000 | 0.002 |
| 2 | True | False | 0.003 | 64.003 | 3.175 | 0.078 | 0.002 |
| 2 | True | True | 0.003 | 184.738 | 6.722 | 0.000 | 0.006 |
| 5 | False | False | 0.003 | 69.261 | 6.008 | 0.276 | 0.001 |
| 5 | False | True | 0.003 | 66.399 | 4.026 | 0.000 | 0.001 |
| 5 | True | False | 0.003 | 76.356 | 3.748 | 0.211 | 0.002 |
| 5 | True | True | 0.003 | 70.625 | 3.457 | 0.000 | 0.002 |
| 9 | False | False | 0.002 | 80.228 | 4.673 | 0.486 | 0.003 |
| 9 | False | True | 0.002 | 77.195 | 4.677 | 0.000 | 0.001 |
| 9 | True | False | 0.003 | 68.048 | 3.934 | 0.382 | 0.002 |
| 9 | True | True | 0.002 | 160.133 | 7.375 | 0.000 | 0.002 |
| 17 | False | False | 0.002 | 116.910 | 6.394 | 0.774 | 0.001 |
| 17 | False | True | 0.008 | 256.409 | 17.157 | 0.000 | 0.003 |
| 17 | True | False | 0.003 | 111.605 | 8.441 | 0.803 | 0.002 |
| 17 | True | True | 0.003 | 114.500 | 6.733 | 0.000 | 0.002 |
| 32 | False | False | 0.002 | 179.691 | 11.982 | 1.378 | 0.001 |
| 32 | False | True | 0.003 | 173.603 | 11.422 | 0.000 | 0.001 |
| 32 | True | False | 0.003 | 184.759 | 12.869 | 1.252 | 0.003 |
| 32 | True | True | 0.003 | 174.455 | 11.293 | 0.000 | 0.002 |
Instrumented control includes scratch allocation; these are diagnostic phase times.

### Same-ISA qualification

| ISA | Serial decode TPS | Same-ISA parity | Match to auto |
|---|---:|---|---|
| scalar | 3.66 | True | True |
| avx2 | 19.32 | True | False |
| avx512 | 17.91 | True | True |
| auto | 28.14 | True | True |

### 16 output tokens

Calibration-selected route: {'short': 'compact_lookup', 'medium': 'ordinary'}.

| Arm | Parity / planned | Request TPS | Speedup | Lower 95% | Acceptance |
|---|---:|---:|---:|---:|---:|
| ordinary | 7/7 | 22.314 | 1.000 | 1.000 | - |
| compact_lookup | 7/7 | 22.931 | 1.028 | 0.931 | 0.300 |
| lookup_full | 7/7 | 23.645 | 1.060 | 0.938 | 0.300 |
| compact_adaptive | 7/7 | 25.286 | 1.133 | 1.059 | 0.385 |
| adaptive_full | 7/7 | 25.110 | 1.125 | 1.032 | 0.385 |
| token_table | 7/7 | 19.426 | 0.871 | 0.794 | 0.047 |
| token_only | 7/7 | 18.195 | 0.815 | 0.738 | 0.039 |
| compiled_local | 7/7 | 23.036 | 1.032 | 0.863 | 0.385 |
| compiled_online | 7/7 | 25.482 | 1.142 | 1.043 | 0.385 |
| host_gate | 7/7 | 23.439 | 1.050 | 0.945 | 0.727 |
| neural_known | 7/7 | 16.638 | 0.746 | 0.666 | 0.050 |
| fused_adaptive | 7/7 | 23.716 | 1.063 | 0.943 | 0.385 |
| fused_lookup | 7/7 | 22.224 | 0.996 | 0.863 | 0.300 |
| fused_compiled_local | 7/7 | 23.854 | 1.069 | 0.956 | 0.385 |
| neural_full | 7/7 | 18.457 | 0.827 | 0.717 | 0.059 |
| neural_blind | 7/7 | 17.126 | 0.767 | 0.700 | 0.018 |
| neural_pca | 7/7 | 17.635 | 0.790 | 0.703 | 0.063 |
| neural_logit | 7/7 | 22.883 | 1.026 | 0.931 | 0.162 |
| neural_bpd | 7/7 | 20.588 | 0.923 | 0.753 | 0.171 |
| neural_shuffled_gate | 7/7 | 21.786 | 0.976 | 0.887 | 0.118 |
| neural_rlt | 7/7 | 21.228 | 0.951 | 0.837 | 0.263 |
| lookup_b3 | 7/7 | 23.597 | 1.058 | 0.946 | 0.550 |
| oracle_b3 | 7/7 | 45.971 | 2.060 | 1.993 | 1.000 |
| oracle_b9 | 7/7 | 48.971 | 2.195 | 1.745 | 1.000 |
Pareto candidates (diagnostic, held set): compiled_online, host_gate, lookup_b3.
Fused verifier accounting parity: {'fused_adaptive': True, 'fused_lookup': True, 'fused_compiled_local': True}.
Keep ordinary fused decoding as the default; the conservative host gate did not pass.
Geometry proxy vs logit-only: speedup 0.923 vs 1.026. This is not a causal BPD intervention.

## Scope

Real checkpoint identity was loaded in at least one worker.
The workload measures greedy engineering performance, not factual or mathematical accuracy. Perfect-draft arms use future reference IDs and are ineligible for deployment.
No model training, production service changes or sampled decoding qualification is implied by real checkpoint runs. Missing and failed cells remain visible in raw receipts.
Fresh host measurements are required before changing default dispatch.
