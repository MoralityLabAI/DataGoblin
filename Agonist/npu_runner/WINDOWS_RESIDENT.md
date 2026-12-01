# NPU-RESIDENT-01..10: Persistent Multi-Op Windows AMD NPU2 Runtime

## Hardware & Runtime Baseline
- **Device**: AMD Ryzen AI 9 365 (Zen 5 AVX-512 VNNI + 20 logical CPUs), NPU2 `PCI\VEN_1022&DEV_17F0`, Windows MCDM driver `32.0.203.314`, target `npu2_4col`.
- **HRX Runtime**: `hrx-amdxdna-2026.09.02-amdxdna-hal-native-rel-6867cba-windows-x86_64` (`hrx.dll` / `hrx.lib`).
- **Observed HRX Capabilities on Windows (`1022:17F0`)**:
  - Multi-executable residency: `npu2_4col-stream-{8, 32, 280}` load simultaneously in one `hrx_device_t` + `hrx_stream_t` (`setup_total_ns ~ 42.6 ms`).
  - Sub-offset buffer bindings (`hrx_buffer_ref_t.offset != 0`), async queued stream dispatch (`hrx_stream_dispatch` x N before `hrx_stream_synchronize`), `hrx_event_t`, and `hrx_graph_exec_t` (`hrx_graph_exec_launch`) are supported.
  - Persistent host-visible device-visible weight arena: verified up to `480 MiB` (`503,316,480` bytes), holding all 14 physical blocks' `gate_up + down` (`395.31 MB`) or all 4 dense ops (`qkv + o + gate_up + down`, `483.39 MB`).
  - `HRX_MEMORY_TYPE_DEVICE_LOCAL` is **unsupported** (`HRX_STATUS_INVALID_ARGUMENT` status `3`) and `hrx_device_memory_info` returns `HRX_STATUS_UNAVAILABLE` (`14`).

## Stage Coverage (NPU-RESIDENT-01 .. NH-10)
1. **Stage 1 (`NPU-RESIDENT-01`)**: [regression_native_host.py](regression_native_host.py) and [test_regression_native_host.py](test_regression_native_host.py) freeze the `0355ce04` (`dg-windows-q4-native-host`, run `46627977687`, artifact `15478130333`) manifests, ABI checks, and `gate_up`/`down` parity gates (`status_code == 2`, `589,824` unchanged logit bytes).
2. **Stages 2–4 (Persistent Multi-Op & Joint Schedule)**: [win_resident.cc](win_resident.cc) (`dg-win-resident.dll`) + [resident_projection.rs](resident_projection.rs) (`aleph_cpu_resident.dll`) keep executables, buffers, cached weights, and dispatch descriptors alive across tokens, layers, and loops. Joint `gate_up + down` (`144` commits / 3 tokens) and 4-op `qkv + o + gate_up + down` (`288` commits / 3 tokens) achieved `0` bitwise mismatches (`589,824` unchanged logit bytes) on `aleph-100m-q4-p16.alephp`.
3. **Stage 3 (Cold Init vs Warm Token Sweep)**: Cold HRX setup `42.61 ms`, model load `4.55 s`. Warm generation sweep without process restart at `1, 8, 32, 128, 256` tokens (`N=128` -> `12,288` cache hits at `N=256`, `0` misses, `0` logit mismatches, steady `2.10–2.33 tok/s`, working set `1,709–1,713 MB`).
4. **Stage 5 (Qualification vs Production + Fault Injection)**: Qualification mode (`mode=0`) verifies every output bit against CPU reference (`status_code=2`). Production mode (`mode=1`) bypasses redundant CPU GEMV (`cpu_ref_ns=0`, `prod_commits=144`, `0` logit mismatches). Injected fault (`inject_fault_call=5`) triggers transactional CPU fallback (`fallbacks=1`, `0` logit mismatches).
5. **Stage 6 & 7 (Instrumentation & HRX Optimization Ablation, 8 tokens MLP prod)**:
   - `uncached_sync`: `1.671 tok/s` (`589.87 ms` p50, `5,469.37 MB` weight upload)
   - `weight_cache_sync`: `1.997 tok/s` (`496.69 ms` p50, `0.00 MB` weight upload)
   - `weight_cache_async_batch`: **`2.557 tok/s`** (`384.92 ms` p50, `1.53x` vs uncached)
   - `weight_cache_graph_exec`: `2.449 tok/s` (`407.56 ms` p50, lowest `sync_wait_ns = 729.45 ms` vs `1,603.69 ms`)
   - `weight_cache_double_buffer`: `2.169 tok/s` (`464.44 ms` p50)
6. **Stage 8 (Diverse Prompts & Recurrent Depths `R = 1, 2, 4, 8, 16`)**: All 4 distinct prompts and all 5 loop depths (`56` to `656` NPU production commits per run, up to `164` logical visits/token) passed with `0` logit mismatches.
7. **Stages 9 & 10 (5-Backend Comparison & Shape-Aware Policy, 32-token greedy decode)**:
   - `cpu_scalar_2t`: `2.473 tok/s` (`393.10 ms` p50, `177.5%` CPU)
   - `cpu_scalar_8t`: `6.083 tok/s` (`154.07 ms` p50, `660.3%` CPU)
   - `cpu_avx512_8t`: `14.674 tok/s` (`62.50 ms` p50, `628.5%` CPU)
   - `persistent_npu_mlp_scalar_host` (2T): `2.149 tok/s` (`459.22 ms` p50, `100.6%` CPU)
   - `persistent_npu_mlp_8t_scalar_host` (8T): `2.433 tok/s` (`409.91 ms` p50, `192.6%` CPU)
   - `persistent_npu_4op_scalar_host` (2T): `2.008 tok/s` (`489.45 ms` p50, `74.2%` CPU, active NPU utilization `23.1%–26.3%`)
   - `persistent_hybrid_policy_auto_avx512`: `14.792 tok/s` (`69.81 ms` p50, `0` mismatches vs AVX-512, `skips=3,072`)
   - **Energy telemetry**: Windows `\Power Meter(*)\Power` counter reports `0` (ACPI power meter unavailable on this host).
   - **Break-Even Finding**: On unified LPDDR5x (`device_local_ok=0`), `batch=1` Q4P16 GEMV is memory-bandwidth-bound. Eight Zen 5 AVX-512 VNNI cores (`0.07–0.42 ms/op` per Rust profile) outperform single-token 4-col NPU2 HRX dispatch (`wait_avg 0.47–1.95 ms/op`, plus host reduction/sync), so `POLICY_LATENCY_AUTO` routes `batch=1` to AVX-512 CPU when available while `POLICY_HYBRID_MLP` offloads large `gate_up` (`17920x2048`) and `down` (`2048x8960`) ops to NPU and keeps smaller `qkv`/`o` ops on CPU.

## Commands
```powershell
python test_regression_native_host.py
python test_windows_resident.py
python windows_resident.py --package <pkg> --out offline-abi.json --suite offline-abi
python windows_resident.py --package <pkg> --checkpoint <trusted.alephp> --out ladder.json --suite ladder --allow-device-execution --accept-unverified-partition
```
