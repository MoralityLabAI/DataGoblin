# FG-X5.10 real-checkpoint qualification

Preset: standard; native threads: 2.
Source commit: 1e5df4d77ab7800d513352326fcdeacf090416f7.
CPU-only; fixed 24-visit K=2 target; Q4 P16. Same-ISA greedy parity required.
Fixture, oracle and kernel microbenchmarks are separate from real model speed.

## Operations

| Stage | Status | Reason / log |
|---|---|---|
| build | complete | runs\fg-x5-10-real-standard-400m\build.log |
| kernel | complete | runs\fg-x5-10-real-standard-400m\kernel\worker.log |
| latest | complete | runs\fg-x5-10-real-standard-400m\latest\worker.log |

## Kernel projections

Synthetic weights. Throughput does not establish full-model acceleration.

| N x K | Batch | ISA | us/call | Effective weight GB/s |
|---|---:|---|---:|---:|
| 2048 x 2048 | 1 | avx2 | 50.57 | 44.07 |
| 2048 x 2048 | 1 | scalar | 435.87 | 5.11 |
| 2048 x 2048 | 1 | avx512 | 13.07 | 170.53 |
| 2048 x 2048 | 1 | auto | 13.97 | 159.54 |
| 2048 x 2048 | 2 | auto | 19.63 | 113.49 |
| 2048 x 2048 | 2 | avx2 | 65.13 | 34.21 |
| 2048 x 2048 | 2 | scalar | 904.50 | 2.46 |
| 2048 x 2048 | 2 | avx512 | 20.57 | 108.34 |
| 2048 x 2048 | 3 | avx2 | 86.27 | 25.83 |
| 2048 x 2048 | 3 | scalar | 1372.30 | 1.62 |
| 2048 x 2048 | 3 | avx512 | 43.57 | 51.15 |
| 2048 x 2048 | 3 | auto | 42.83 | 52.02 |
| 2048 x 2048 | 4 | avx512 | 39.00 | 57.13 |
| 2048 x 2048 | 4 | avx2 | 121.17 | 18.39 |
| 2048 x 2048 | 4 | scalar | 1917.67 | 1.16 |
| 2048 x 2048 | 4 | auto | 45.80 | 48.65 |
| 2048 x 2048 | 8 | scalar | 4016.90 | 0.55 |
| 2048 x 2048 | 8 | avx2 | 233.50 | 9.54 |
| 2048 x 2048 | 8 | avx512 | 70.83 | 31.46 |
| 2048 x 2048 | 8 | auto | 78.03 | 28.55 |
| 2048 x 2048 | 9 | avx512 | 87.83 | 25.37 |
| 2048 x 2048 | 9 | avx2 | 288.10 | 7.73 |
| 2048 x 2048 | 9 | scalar | 4485.27 | 0.50 |
| 2048 x 2048 | 9 | auto | 83.77 | 26.60 |
| 2048 x 2048 | 17 | avx2 | 492.37 | 4.53 |
| 2048 x 2048 | 17 | scalar | 8880.20 | 0.25 |
| 2048 x 2048 | 17 | avx512 | 146.07 | 15.25 |
| 2048 x 2048 | 17 | auto | 149.50 | 14.90 |
| 2048 x 2048 | 32 | avx512 | 252.23 | 8.83 |
| 2048 x 2048 | 32 | auto | 271.33 | 8.21 |
| 2048 x 2048 | 32 | scalar | 16949.30 | 0.13 |
| 2048 x 2048 | 32 | avx2 | 898.83 | 2.48 |
| 2048 x 8960 | 1 | auto | 126.30 | 77.19 |
| 2048 x 8960 | 1 | avx2 | 249.30 | 39.10 |
| 2048 x 8960 | 1 | avx512 | 76.37 | 127.65 |
| 2048 x 8960 | 1 | scalar | 2263.07 | 4.31 |
| 2048 x 8960 | 2 | scalar | 4633.77 | 2.10 |
| 2048 x 8960 | 2 | avx2 | 329.10 | 29.62 |
| 2048 x 8960 | 2 | auto | 226.00 | 43.13 |
| 2048 x 8960 | 2 | avx512 | 99.30 | 98.17 |
| 2048 x 8960 | 3 | auto | 185.07 | 52.68 |
| 2048 x 8960 | 3 | scalar | 10172.77 | 0.96 |
| 2048 x 8960 | 3 | avx2 | 432.77 | 22.53 |
| 2048 x 8960 | 3 | avx512 | 206.67 | 47.17 |
| 2048 x 8960 | 4 | avx2 | 662.97 | 14.70 |
| 2048 x 8960 | 4 | auto | 228.57 | 42.65 |
| 2048 x 8960 | 4 | scalar | 15444.10 | 0.63 |
| 2048 x 8960 | 4 | avx512 | 199.70 | 48.82 |
| 2048 x 8960 | 8 | avx2 | 1091.67 | 8.93 |
| 2048 x 8960 | 8 | avx512 | 331.60 | 29.40 |
| 2048 x 8960 | 8 | scalar | 34548.40 | 0.28 |
| 2048 x 8960 | 8 | auto | 625.87 | 15.58 |
| 2048 x 8960 | 9 | avx2 | 2626.23 | 3.71 |
| 2048 x 8960 | 9 | auto | 907.63 | 10.74 |
| 2048 x 8960 | 9 | avx512 | 1021.90 | 9.54 |
| 2048 x 8960 | 9 | scalar | 35676.73 | 0.27 |
| 2048 x 8960 | 17 | avx2 | 3930.53 | 2.48 |
| 2048 x 8960 | 17 | avx512 | 1229.33 | 7.93 |
| 2048 x 8960 | 17 | auto | 1297.03 | 7.52 |
| 2048 x 8960 | 17 | scalar | 72683.80 | 0.13 |
| 2048 x 8960 | 32 | scalar | 131950.13 | 0.07 |
| 2048 x 8960 | 32 | auto | 3367.43 | 2.89 |
| 2048 x 8960 | 32 | avx2 | 7421.23 | 1.31 |
| 2048 x 8960 | 32 | avx512 | 1893.07 | 5.15 |
| 8960 x 2048 | 1 | avx2 | 467.30 | 20.86 |
| 8960 x 2048 | 1 | auto | 341.80 | 28.52 |
| 8960 x 2048 | 1 | scalar | 3367.90 | 2.89 |
| 8960 x 2048 | 1 | avx512 | 315.47 | 30.90 |
| 8960 x 2048 | 2 | avx2 | 584.33 | 16.68 |
| 8960 x 2048 | 2 | avx512 | 313.80 | 31.07 |
| 8960 x 2048 | 2 | auto | 946.23 | 10.30 |
| 8960 x 2048 | 2 | scalar | 12202.87 | 0.80 |
| 8960 x 2048 | 3 | scalar | 13768.73 | 0.71 |
| 8960 x 2048 | 3 | avx512 | 566.63 | 17.20 |
| 8960 x 2048 | 3 | auto | 383.47 | 25.42 |
| 8960 x 2048 | 3 | avx2 | 538.87 | 18.09 |
| 8960 x 2048 | 4 | auto | 432.03 | 22.56 |
| 8960 x 2048 | 4 | avx512 | 358.80 | 27.17 |
| 8960 x 2048 | 4 | scalar | 18550.03 | 0.53 |
| 8960 x 2048 | 4 | avx2 | 1273.07 | 7.66 |
| 8960 x 2048 | 8 | auto | 743.57 | 13.11 |
| 8960 x 2048 | 8 | avx512 | 1077.23 | 9.05 |
| 8960 x 2048 | 8 | avx2 | 2112.03 | 4.62 |
| 8960 x 2048 | 8 | scalar | 28612.27 | 0.34 |
| 8960 x 2048 | 9 | avx512 | 1286.90 | 7.58 |
| 8960 x 2048 | 9 | auto | 900.50 | 10.83 |
| 8960 x 2048 | 9 | scalar | 41645.40 | 0.23 |
| 8960 x 2048 | 9 | avx2 | 2363.60 | 4.12 |
| 8960 x 2048 | 17 | avx512 | 1718.77 | 5.67 |
| 8960 x 2048 | 17 | scalar | 66225.27 | 0.15 |
| 8960 x 2048 | 17 | avx2 | 4246.77 | 2.30 |
| 8960 x 2048 | 17 | auto | 1290.33 | 7.56 |
| 8960 x 2048 | 32 | scalar | 125481.40 | 0.08 |
| 8960 x 2048 | 32 | auto | 2147.17 | 4.54 |
| 8960 x 2048 | 32 | avx2 | 5927.37 | 1.64 |
| 8960 x 2048 | 32 | avx512 | 1943.17 | 5.02 |
| 49152 x 2048 | 1 | avx512 | 2828.20 | 18.91 |
| 49152 x 2048 | 1 | avx2 | 4287.17 | 12.47 |
| 49152 x 2048 | 1 | auto | 4710.17 | 11.35 |
| 49152 x 2048 | 1 | scalar | 29534.40 | 1.81 |
| 49152 x 2048 | 2 | auto | 3018.00 | 17.72 |
| 49152 x 2048 | 2 | avx2 | 5881.93 | 9.09 |
| 49152 x 2048 | 2 | avx512 | 3226.50 | 16.57 |
| 49152 x 2048 | 2 | scalar | 48399.10 | 1.10 |
| 49152 x 2048 | 3 | scalar | 79267.40 | 0.67 |
| 49152 x 2048 | 3 | auto | 3136.17 | 17.05 |
| 49152 x 2048 | 3 | avx2 | 4823.67 | 11.09 |
| 49152 x 2048 | 3 | avx512 | 2370.20 | 22.56 |
| 49152 x 2048 | 4 | auto | 2684.83 | 19.92 |
| 49152 x 2048 | 4 | avx512 | 2879.10 | 18.57 |
| 49152 x 2048 | 4 | avx2 | 6826.83 | 7.83 |
| 49152 x 2048 | 4 | scalar | 94441.30 | 0.57 |
| 49152 x 2048 | 8 | auto | 3158.10 | 16.93 |
| 49152 x 2048 | 8 | avx512 | 4111.17 | 13.01 |
| 49152 x 2048 | 8 | avx2 | 11060.43 | 4.84 |
| 49152 x 2048 | 8 | scalar | 163043.13 | 0.33 |
| 49152 x 2048 | 9 | auto | 6607.60 | 8.09 |
| 49152 x 2048 | 9 | avx2 | 13403.10 | 3.99 |
| 49152 x 2048 | 9 | scalar | 184306.83 | 0.29 |
| 49152 x 2048 | 9 | avx512 | 3809.30 | 14.04 |
| 49152 x 2048 | 17 | avx2 | 20390.77 | 2.62 |
| 49152 x 2048 | 17 | scalar | 363617.60 | 0.15 |
| 49152 x 2048 | 17 | avx512 | 5874.00 | 9.10 |
| 49152 x 2048 | 17 | auto | 7723.37 | 6.92 |
| 49152 x 2048 | 32 | scalar | 641006.03 | 0.08 |
| 49152 x 2048 | 32 | avx512 | 10784.50 | 4.96 |
| 49152 x 2048 | 32 | avx2 | 32916.57 | 1.62 |
| 49152 x 2048 | 32 | auto | 9287.87 | 5.76 |

Synthetic memory-read bandwidth: 8 MiB: 40.66 GB/s, 64 MiB: 33.81 GB/s, 256 MiB: 31.17 GB/s.

## latest

Identity: `921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a`.
Primary ISA: auto; source bytes rehashed: True.
Packed identity: `99d05a3f569dacdea86ca1277914ef7808110ca39ddfedaec9d8516953e9124c`.
Panel SHA: `42edfd5d1ddb56042902d052d337b42ec2feb356f98ac8ad78799aad26343451`.
Fit/calibration teacher collection and head fitting: 164.71 s. Neural block: none.

### Native serial profiling (instrumented)

| Phase | Share of decode |
|---|---:|
| gate_up | 51.22% |
| down_proj | 24.47% |
| qkv | 9.28% |
| lm_head | 6.93% |
| o_proj | 6.16% |
| attn | 0.82% |
| silu_mul | 0.44% |
| rope_kv | 0.23% |
| sched_other | 0.20% |
| rmsnorm | 0.15% |
| residual | 0.09% |
| embed | 0.01% |
Quantization and barrier waits are overlapping subsets, not additional phases.

### Instrumented verifier phases

| Block | Rejected | Fused | KV scan ms | Core ms | Readout ms | Argmax ms | Rollback ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 2 | False | False | 0.003 | 28.580 | 1.641 | 0.113 | 0.001 |
| 2 | False | True | 0.002 | 24.742 | 1.634 | 0.000 | 0.001 |
| 2 | True | False | 0.002 | 29.704 | 2.329 | 0.074 | 0.001 |
| 2 | True | True | 0.003 | 29.479 | 1.788 | 0.000 | 0.002 |
| 5 | False | False | 0.003 | 60.129 | 2.868 | 0.195 | 0.001 |
| 5 | False | True | 0.003 | 53.565 | 2.656 | 0.000 | 0.001 |
| 5 | True | False | 0.003 | 56.108 | 2.837 | 0.246 | 0.002 |
| 5 | True | True | 0.003 | 54.159 | 3.706 | 0.000 | 0.002 |
| 9 | False | False | 0.002 | 84.338 | 5.169 | 0.372 | 0.001 |
| 9 | False | True | 0.003 | 78.073 | 5.197 | 0.000 | 0.001 |
| 9 | True | False | 0.003 | 73.652 | 5.608 | 0.398 | 0.002 |
| 9 | True | True | 0.002 | 71.767 | 3.793 | 0.000 | 0.002 |
| 17 | False | False | 0.003 | 116.164 | 6.150 | 0.623 | 0.001 |
| 17 | False | True | 0.003 | 113.980 | 6.872 | 0.000 | 0.001 |
| 17 | True | False | 0.002 | 121.085 | 7.135 | 0.812 | 0.002 |
| 17 | True | True | 0.003 | 125.252 | 6.315 | 0.000 | 0.002 |
| 32 | False | False | 0.003 | 193.594 | 15.999 | 1.239 | 0.001 |
| 32 | False | True | 0.003 | 179.112 | 11.212 | 0.000 | 0.001 |
| 32 | True | False | 0.002 | 183.482 | 11.468 | 1.170 | 0.002 |
| 32 | True | True | 0.002 | 183.006 | 12.171 | 0.000 | 0.002 |
Instrumented control includes scratch allocation; these are diagnostic phase times.

### Same-ISA qualification

| ISA | Serial decode TPS | Same-ISA parity | Match to auto |
|---|---:|---|---|
| scalar | 3.46 | True | True |
| avx2 | 21.06 | True | False |
| avx512 | 30.03 | True | True |
| auto | 29.19 | True | True |

### 32 output tokens

Calibration-selected route: {'short': 'compact_lookup', 'medium': 'compact_adaptive'}.

| Arm | Parity / planned | Request TPS | Speedup | Lower 95% | Acceptance |
|---|---:|---:|---:|---:|---:|
| ordinary | 28/28 | 20.580 | 1.000 | 1.000 | - |
| compact_lookup | 28/28 | 25.263 | 1.228 | 1.098 | 0.410 |
| lookup_full | 28/28 | 25.761 | 1.252 | 1.131 | 0.410 |
| compact_adaptive | 28/28 | 28.566 | 1.388 | 1.287 | 0.381 |
| adaptive_full | 28/28 | 27.264 | 1.325 | 1.251 | 0.381 |
| token_table | 28/28 | 17.177 | 0.835 | 0.745 | 0.055 |
| token_only | 28/28 | 17.911 | 0.870 | 0.808 | 0.055 |
| compiled_local | 28/28 | 27.038 | 1.314 | 1.220 | 0.417 |
| compiled_online | 28/28 | 28.163 | 1.368 | 1.249 | 0.416 |
| host_gate | 28/28 | 29.025 | 1.410 | 1.270 | 0.400 |
| neural_known | 28/28 | 17.247 | 0.838 | 0.761 | 0.062 |
| fused_adaptive | 28/28 | 30.297 | 1.472 | 1.367 | 0.381 |
| fused_lookup | 28/28 | 24.477 | 1.189 | 1.057 | 0.410 |
| fused_compiled_local | 28/28 | 28.703 | 1.395 | 1.291 | 0.417 |
| neural_full | 28/28 | 17.992 | 0.874 | 0.797 | 0.068 |
| neural_blind | 28/28 | 15.660 | 0.761 | 0.717 | 0.022 |
| neural_pca | 28/28 | 17.305 | 0.841 | 0.762 | 0.061 |
| neural_logit | 28/28 | 23.936 | 1.163 | 1.094 | 0.164 |
| neural_bpd | 28/28 | 24.377 | 1.184 | 1.080 | 0.166 |
| neural_shuffled_gate | 28/28 | 24.462 | 1.189 | 1.102 | 0.164 |
| neural_rlt | 28/28 | 23.788 | 1.156 | 1.093 | 0.181 |
| lookup_b2 | 28/28 | 24.853 | 1.208 | 1.101 | 0.773 |
| lookup_b3 | 28/28 | 24.928 | 1.211 | 1.099 | 0.732 |
| lookup_b5 | 28/28 | 24.338 | 1.183 | 1.046 | 0.556 |
| lookup_b17 | 28/28 | 25.044 | 1.217 | 1.077 | 0.338 |
| lookup_b32 | 28/28 | 23.879 | 1.160 | 1.058 | 0.326 |
| oracle_b2 | 28/28 | 39.501 | 1.919 | 1.797 | 1.000 |
| oracle_b3 | 28/28 | 44.106 | 2.143 | 1.999 | 1.000 |
| oracle_b5 | 28/28 | 53.940 | 2.621 | 2.450 | 1.000 |
| oracle_b9 | 28/28 | 68.431 | 3.325 | 3.199 | 1.000 |
| oracle_b17 | 28/28 | 76.210 | 3.703 | 3.418 | 1.000 |
| oracle_b32 | 28/28 | 80.958 | 3.934 | 3.709 | 1.000 |
Pareto candidates (diagnostic, held set): host_gate, fused_adaptive, fused_compiled_local, lookup_b2, lookup_b3.
Fused verifier accounting parity: {'fused_adaptive': True, 'fused_lookup': True, 'fused_compiled_local': True}.
Host-gate promotion criterion passed for this engineering panel only; service deployment still requires independent broader validation.
Geometry proxy vs logit-only: speedup 1.184 vs 1.163. This is not a causal BPD intervention.

### 64 output tokens

Calibration-selected route: {'short': 'compact_lookup', 'medium': 'compact_adaptive'}.

| Arm | Parity / planned | Request TPS | Speedup | Lower 95% | Acceptance |
|---|---:|---:|---:|---:|---:|
| ordinary | 28/28 | 13.042 | 1.000 | 1.000 | - |
| compact_lookup | 28/28 | 20.815 | 1.596 | 1.351 | 0.594 |
| lookup_full | 28/28 | 20.262 | 1.554 | 1.308 | 0.594 |
| compact_adaptive | 28/28 | 22.065 | 1.692 | 1.461 | 0.518 |
| adaptive_full | 28/28 | 21.830 | 1.674 | 1.436 | 0.518 |
| token_table | 28/28 | 10.154 | 0.779 | 0.711 | 0.040 |
| token_only | 28/28 | 10.689 | 0.820 | 0.760 | 0.041 |
| compiled_local | 28/28 | 21.940 | 1.682 | 1.449 | 0.536 |
| compiled_online | 28/28 | 21.703 | 1.664 | 1.455 | 0.536 |
| host_gate | 28/28 | 22.093 | 1.694 | 1.466 | 0.538 |
| neural_known | 28/28 | 9.745 | 0.747 | 0.692 | 0.046 |
| fused_adaptive | 28/28 | 22.431 | 1.720 | 1.493 | 0.518 |
| fused_lookup | 28/28 | 19.901 | 1.526 | 1.318 | 0.594 |
| fused_compiled_local | 28/28 | 22.401 | 1.718 | 1.490 | 0.536 |
| neural_full | 28/28 | 10.809 | 0.829 | 0.770 | 0.044 |
| neural_blind | 28/28 | 9.565 | 0.733 | 0.674 | 0.021 |
| neural_pca | 28/28 | 10.113 | 0.775 | 0.705 | 0.045 |
| neural_logit | 28/28 | 15.587 | 1.195 | 1.114 | 0.138 |
| neural_bpd | 28/28 | 15.012 | 1.151 | 1.067 | 0.138 |
| neural_shuffled_gate | 28/28 | 15.339 | 1.176 | 1.115 | 0.136 |
| neural_rlt | 28/28 | 15.292 | 1.173 | 1.079 | 0.128 |
| lookup_b2 | 28/28 | 17.641 | 1.353 | 1.172 | 0.874 |
| lookup_b3 | 28/28 | 19.628 | 1.505 | 1.322 | 0.836 |
| lookup_b5 | 28/28 | 20.461 | 1.569 | 1.363 | 0.735 |
| lookup_b17 | 28/28 | 21.423 | 1.643 | 1.390 | 0.480 |
| lookup_b32 | 28/28 | 19.831 | 1.521 | 1.279 | 0.436 |
| oracle_b2 | 28/28 | 26.485 | 2.031 | 1.853 | 1.000 |
| oracle_b3 | 28/28 | 31.720 | 2.432 | 2.229 | 1.000 |
| oracle_b5 | 28/28 | 44.593 | 3.419 | 3.123 | 1.000 |
| oracle_b9 | 28/28 | 50.993 | 3.910 | 3.584 | 1.000 |
| oracle_b17 | 28/28 | 68.532 | 5.255 | 4.663 | 1.000 |
| oracle_b32 | 28/28 | 78.606 | 6.027 | 5.242 | 1.000 |
Pareto candidates (diagnostic, held set): compact_lookup, host_gate, fused_adaptive, fused_compiled_local, lookup_b2, lookup_b3, lookup_b5.
Fused verifier accounting parity: {'fused_adaptive': True, 'fused_lookup': True, 'fused_compiled_local': True}.
Host-gate promotion criterion passed for this engineering panel only; service deployment still requires independent broader validation.
Geometry proxy vs logit-only: speedup 1.151 vs 1.195. This is not a causal BPD intervention.

## Scope

Real checkpoint identity was loaded in at least one worker.
The workload measures greedy engineering performance, not factual or mathematical accuracy. Perfect-draft arms use future reference IDs and are ineligible for deployment.
No model training, production service changes or sampled decoding qualification is implied by real checkpoint runs. Missing and failed cells remain visible in raw receipts.
Fresh host measurements are required before changing default dispatch.
