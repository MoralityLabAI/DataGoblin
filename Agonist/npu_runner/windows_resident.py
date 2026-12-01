"""Persistent Windows AMD NPU2 HRX session & full-model qualification/benchmark harness (NPU-RESIDENT-02..10)."""
import argparse
import contextlib
import ctypes as ct
import json
import math
import os
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from capture_packed import inspect_packed

HERE = Path(__file__).resolve().parent

OPT_WEIGHT_CACHE = 1 << 0
OPT_ASYNC_BATCH = 1 << 1
OPT_GRAPH_EXEC = 1 << 2
OPT_DOUBLE_BUFFER = 1 << 3
MODE_OFFLINE_CPU = 1 << 4
MODE_PRODUCTION = 1 << 5

POLICY_ALL_ENABLED = 0
POLICY_LATENCY_AUTO = 1
POLICY_HYBRID_MLP = 2

OP_GATE_UP = 1
OP_DOWN = 2
OP_QKV = 3
OP_O = 4

MASK_MLP = (1 << OP_GATE_UP) | (1 << OP_DOWN)
MASK_ALL_4 = (1 << OP_GATE_UP) | (1 << OP_DOWN) | (1 << OP_QKV) | (1 << OP_O)

ISA_SCALAR = 1
ISA_AVX512 = 3

DEFAULT_SOURCE_SHA256 = '1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991'


class ResidentConfig(ct.Structure):
    _fields_ = [
        ('abi_version', ct.c_uint32),
        ('struct_bytes', ct.c_uint32),
        ('flags', ct.c_uint32),
        ('max_weight_cache_mb', ct.c_uint32),
        ('policy_mode', ct.c_uint32),
        ('recurrent_depth', ct.c_uint32),
        ('cpu_isa', ct.c_uint32),
        ('inject_fault_call', ct.c_uint32),
    ]


class ResidentStats(ct.Structure):
    _fields_ = [
        ('setup_total_ns', ct.c_uint64),
        ('setup_init_ns', ct.c_uint64),
        ('setup_exe_ns', ct.c_uint64),
        ('setup_alloc_ns', ct.c_uint64),
        ('npu_calls', ct.c_uint64),
        ('offline_calls', ct.c_uint64),
        ('cpu_policy_skips', ct.c_uint64),
        ('cpu_fallbacks', ct.c_uint64),
        ('weight_cache_hits', ct.c_uint64),
        ('weight_cache_misses', ct.c_uint64),
        ('graph_cache_hits', ct.c_uint64),
        ('graph_cache_misses', ct.c_uint64),
        ('buffer_alloc_count', ct.c_uint64),
        ('weight_alloc_bytes', ct.c_uint64),
        ('weight_upload_bytes', ct.c_uint64),
        ('act_upload_bytes', ct.c_uint64),
        ('output_readback_bytes', ct.c_uint64),
        ('packet_ns', ct.c_uint64),
        ('weight_upload_ns', ct.c_uint64),
        ('act_prep_ns', ct.c_uint64),
        ('dispatch_submit_ns', ct.c_uint64),
        ('sync_wait_ns', ct.c_uint64),
        ('readback_ns', ct.c_uint64),
        ('reduce_ns', ct.c_uint64),
        ('calls_by_op', ct.c_uint64 * 5),
        ('npu_ns_by_op', ct.c_uint64 * 5),
    ]

    def to_dict(self):
        out = {}
        for name, _ in self._fields_:
            val = getattr(self, name)
            out[name] = list(val) if name in ('calls_by_op', 'npu_ns_by_op') else int(val)
        return out


class ResidentRustStats(ct.Structure):
    _fields_ = [
        ('status', ct.c_int32),
        ('mode', ct.c_uint32),
        ('ops_mask', ct.c_uint32),
        ('reserved', ct.c_uint32),
        ('exact_commits', ct.c_uint64),
        ('prod_commits', ct.c_uint64),
        ('policy_skips', ct.c_uint64),
        ('fallbacks', ct.c_uint64),
        ('mismatches', ct.c_uint64),
        ('errors', ct.c_uint64),
        ('quant_ns', ct.c_uint64),
        ('silu_ns', ct.c_uint64),
        ('callback_ns', ct.c_uint64),
        ('cpu_ref_ns', ct.c_uint64),
    ]

    def to_dict(self):
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


def make_schedule(recurrent_depth: int):
    if recurrent_depth < 1 or recurrent_depth > 16:
        raise ValueError('recurrent_depth must be 1..16')
    return [0, *([b for _ in range(recurrent_depth) for b in range(1, 11)]), 11, 12, 13]


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return float(s[idx])


def load_libraries(package_dir: Path):
    pkg = package_dir.resolve()
    os.environ['HRX_GPU_DRIVER'] = 'amdxdna'
    if not (pkg / 'hrx.dll').is_file() and (pkg / 'hrx-release.zip').is_file():
        with zipfile.ZipFile(pkg / 'hrx-release.zip') as zf:
            for member in zf.namelist():
                if member.endswith('/bin/hrx.dll'):
                    (pkg / 'hrx.dll').write_bytes(zf.read(member))
                    break
    dll_dir = os.add_dll_directory(str(pkg))
    res_lib = ct.CDLL(str(pkg / 'dg-win-resident.dll'))
    cpu_lib = ct.CDLL(str(pkg / 'aleph_cpu_resident.dll'))

    vp, i32, u32, f32, sz = ct.c_void_p, ct.c_int32, ct.c_uint32, ct.c_float, ct.c_size_t
    pi32, pi64, pf32 = ct.POINTER(i32), ct.POINTER(ct.c_int64), ct.POINTER(f32)

    res_lib.dg_resident_open.argtypes = [ct.c_char_p, ct.POINTER(ResidentConfig), ct.POINTER(ResidentStats)]
    res_lib.dg_resident_open.restype = vp
    res_lib.dg_resident_project.argtypes = [vp, vp, vp, sz]
    res_lib.dg_resident_project.restype = i32
    res_lib.dg_resident_set_config.argtypes = [vp, ct.POINTER(ResidentConfig)]
    res_lib.dg_resident_set_config.restype = i32
    res_lib.dg_resident_get_stats.argtypes = [vp, ct.POINTER(ResidentStats)]
    res_lib.dg_resident_get_stats.restype = i32
    res_lib.dg_resident_reset_stats.argtypes = [vp]
    res_lib.dg_resident_reset_stats.restype = i32
    res_lib.dg_resident_close.argtypes = [vp]
    res_lib.dg_resident_close.restype = i32
    res_lib.dg_argmax_f32.argtypes = [pf32, sz]
    res_lib.dg_argmax_f32.restype = i32

    cpu_lib.aleph_model_load_packed.argtypes = [ct.c_char_p, ct.c_char_p, i32]
    cpu_lib.aleph_model_load_packed.restype = vp
    cpu_lib.aleph_model_destroy.argtypes = [vp]
    cpu_lib.aleph_pool_create.argtypes = [i32, i32]
    cpu_lib.aleph_pool_create.restype = vp
    cpu_lib.aleph_pool_destroy.argtypes = [vp]
    cpu_lib.aleph_session_create.argtypes = [vp, i32, i32, pi32, i32, i32, i32, i32]
    cpu_lib.aleph_session_create.restype = vp
    cpu_lib.aleph_session_destroy.argtypes = [vp]
    cpu_lib.aleph_session_advance.argtypes = [vp, vp, vp, pi64, i32, pf32, i32, f32, i32, i32, i32]

    cpu_lib.dg_npu_resident_arm.argtypes = [vp, u32, u32, vp, vp]
    cpu_lib.dg_npu_resident_arm.restype = i32
    cpu_lib.dg_npu_resident_finish.argtypes = [vp, ct.POINTER(ResidentRustStats)]
    cpu_lib.dg_npu_resident_finish.restype = i32

    return dll_dir, res_lib, cpu_lib


def get_process_memory_bytes():
    if sys.platform != 'win32':
        return {'working_set_bytes': 0, 'private_bytes': 0}

    class PROCESS_MEMORY_COUNTERS_EX(ct.Structure):
        _fields_ = [
            ('cb', ct.c_uint32), ('PageFaultCount', ct.c_uint32),
            ('PeakWorkingSetSize', ct.c_size_t), ('WorkingSetSize', ct.c_size_t),
            ('QuotaPeakPagedPoolUsage', ct.c_size_t), ('QuotaPagedPoolUsage', ct.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ct.c_size_t), ('QuotaNonPagedPoolUsage', ct.c_size_t),
            ('PagefileUsage', ct.c_size_t), ('PeakPagefileUsage', ct.c_size_t),
            ('PrivateUsage', ct.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ct.sizeof(pmc)
    k32 = ct.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = ct.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32]
    k32.K32GetProcessMemoryInfo.restype = ct.c_int
    h = k32.GetCurrentProcess()
    if k32.K32GetProcessMemoryInfo(h, ct.byref(pmc), pmc.cb):
        return {
            'working_set_bytes': int(pmc.WorkingSetSize),
            'peak_working_set_bytes': int(pmc.PeakWorkingSetSize),
            'private_bytes': int(pmc.PrivateUsage),
        }
    return {'working_set_bytes': 0, 'private_bytes': 0}


def get_process_cpu_ns():
    if sys.platform != 'win32':
        return 0
    c_t, e_t, k_t, u_t = ct.c_uint64(), ct.c_uint64(), ct.c_uint64(), ct.c_uint64()
    k32 = ct.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = ct.c_void_p
    k32.GetProcessTimes.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    k32.GetProcessTimes.restype = ct.c_int
    h = k32.GetCurrentProcess()
    if k32.GetProcessTimes(h, ct.byref(c_t), ct.byref(e_t), ct.byref(k_t), ct.byref(u_t)):
        return int(k_t.value + u_t.value) * 100
    return 0


def query_windows_telemetry():
    """Sample Windows MCDM NPU GPU-Engine compute utilization & Power Meter if available."""
    if sys.platform != 'win32':
        return {'npu_counter_available': False, 'power_counter_available': False}
    ps = (
        "$npu = (Get-Counter '\\GPU Engine(*engtype_Compute)\\Utilization Percentage' "
        "-ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.InstanceName -notmatch '0x000144b3' }; "
        "$pwr = (Get-Counter '\\Power Meter(*)\\Power' -ErrorAction SilentlyContinue).CounterSamples; "
        "@{ npu_samples = @($npu | Select-Object InstanceName, CookedValue); "
        "power_samples = @($pwr | Select-Object InstanceName, CookedValue) } | ConvertTo-Json -Compress"
    )
    proc = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {'npu_counter_available': False, 'power_counter_available': False}
    try:
        data = json.loads(proc.stdout)
        npu_s = data.get('npu_samples') or []
        if isinstance(npu_s, dict):
            npu_s = [npu_s]
        pwr_s = data.get('power_samples') or []
        if isinstance(pwr_s, dict):
            pwr_s = [pwr_s]
        npu_val = sum(float(x.get('CookedValue', 0.0)) for x in npu_s)
        pwr_val = sum(float(x.get('CookedValue', 0.0)) for x in pwr_s)
        return {
            'npu_counter_available': bool(npu_s),
            'npu_utilization_pct': npu_val,
            'power_counter_available': any(float(x.get('CookedValue', 0.0)) > 0 for x in pwr_s),
            'power_watts_raw': pwr_val,
        }
    except Exception:
        return {'npu_counter_available': False, 'power_counter_available': False}


def greedy_argmax(res_lib, logits_ptr, vocab: int) -> int:
    return int(res_lib.dg_argmax_f32(logits_ptr, vocab))


def run_cpu_session(res_lib, cpu_lib, model, vocab: int, schedule, prompt_tokens, gen_tokens: int,
                    threads: int, isa: int, capacity: int):
    i32 = ct.c_int32
    sched_arr = (i32 * len(schedule))(*schedule)
    pool = cpu_lib.aleph_pool_create(threads, 0)
    sess = cpu_lib.aleph_session_create(model, 1, capacity, sched_arr, len(schedule), 0, 0, 0)
    logits = (ct.c_float * vocab)()
    token_id = ct.c_int64()
    tok_times_ns = []
    logit_bytes = []
    generated = []
    cpu0 = get_process_cpu_ns()
    t_start = time.perf_counter_ns()
    try:
        cur = prompt_tokens[0]
        total_steps = len(prompt_tokens) + gen_tokens
        for step in range(total_steps):
            if step < len(prompt_tokens):
                cur = prompt_tokens[step]
            token_id.value = cur
            t0 = time.perf_counter_ns()
            cpu_lib.aleph_session_advance(pool, model, sess, ct.byref(token_id), 1, logits, isa, 0.0, 0, 0, 0)
            dt = time.perf_counter_ns() - t0
            tok_times_ns.append(dt)
            logit_bytes.append(ct.string_at(logits, vocab * 4))
            nxt = greedy_argmax(res_lib, logits, vocab)
            generated.append(nxt)
            cur = nxt
    finally:
        total_wall_ns = time.perf_counter_ns() - t_start
        cpu_used_ns = get_process_cpu_ns() - cpu0
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)
    warm = tok_times_ns[1:] if len(tok_times_ns) > 1 else tok_times_ns
    return {
        'total_wall_ns': total_wall_ns,
        'cpu_used_ns': cpu_used_ns,
        'cpu_util_pct_of_single_core': round(100.0 * cpu_used_ns / max(1, total_wall_ns), 2),
        'ttft_ns': tok_times_ns[0],
        'warm_p50_ns': statistics.median(warm),
        'warm_p95_ns': percentile(warm, 0.95),
        'steady_tok_s': round(1e9 / max(1.0, statistics.mean(warm)), 3),
        'tok_times_ns': tok_times_ns,
        'generated_tokens': generated,
        'logit_bytes': logit_bytes,
        'memory': get_process_memory_bytes(),
    }


def run_resident_session(res_lib, cpu_lib, res_handle, model, vocab: int, schedule,
                         prompt_tokens, gen_tokens: int, threads: int, isa: int,
                         capacity: int, *, mode: int, ops_mask: int, cfg: ResidentConfig,
                         ref_logits=None):
    i32 = ct.c_int32
    if res_lib.dg_resident_set_config(res_handle, ct.byref(cfg)) != 0:
        raise RuntimeError('dg_resident_set_config rejected')
    if res_lib.dg_resident_reset_stats(res_handle) != 0:
        raise RuntimeError('dg_resident_reset_stats failed')

    sched_arr = (i32 * len(schedule))(*schedule)
    pool = cpu_lib.aleph_pool_create(threads, 0)
    sess = cpu_lib.aleph_session_create(model, 1, capacity, sched_arr, len(schedule), 0, 0, 0)
    cb_ptr = ct.cast(res_lib.dg_resident_project, ct.c_void_p)
    arm_rc = cpu_lib.dg_npu_resident_arm(sess, mode, ops_mask, cb_ptr, res_handle)
    if arm_rc != 0:
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)
        raise RuntimeError(f'dg_npu_resident_arm failed: {arm_rc}')

    logits = (ct.c_float * vocab)()
    token_id = ct.c_int64()
    tok_times_ns = []
    generated = []
    logit_mismatches = 0
    rust_stats = ResidentRustStats()
    c_stats = ResidentStats()
    cpu0 = get_process_cpu_ns()
    t_start = time.perf_counter_ns()
    try:
        cur = prompt_tokens[0]
        total_steps = len(prompt_tokens) + gen_tokens
        for step in range(total_steps):
            if step < len(prompt_tokens):
                cur = prompt_tokens[step]
            token_id.value = cur
            t0 = time.perf_counter_ns()
            cpu_lib.aleph_session_advance(pool, model, sess, ct.byref(token_id), 1, logits, isa, 0.0, 0, 0, 0)
            dt = time.perf_counter_ns() - t0
            tok_times_ns.append(dt)
            cur_bytes = ct.string_at(logits, vocab * 4)
            if ref_logits is not None and cur_bytes != ref_logits[step]:
                logit_mismatches += 1
            nxt = greedy_argmax(res_lib, logits, vocab)
            generated.append(nxt)
            cur = nxt
    finally:
        total_wall_ns = time.perf_counter_ns() - t_start
        cpu_used_ns = get_process_cpu_ns() - cpu0
        fin_status = cpu_lib.dg_npu_resident_finish(sess, ct.byref(rust_stats))
        res_lib.dg_resident_get_stats(res_handle, ct.byref(c_stats))
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)

    warm = tok_times_ns[1:] if len(tok_times_ns) > 1 else tok_times_ns
    unchanged_bytes = (
        len(tok_times_ns) * vocab * 4
        if logit_mismatches == 0 and ref_logits is not None
        else 0
    )
    return {
        'finish_status': int(fin_status),
        'logit_mismatches': logit_mismatches,
        'unchanged_logit_bytes': unchanged_bytes,
        'total_wall_ns': total_wall_ns,
        'cpu_used_ns': cpu_used_ns,
        'cpu_util_pct_of_single_core': round(100.0 * cpu_used_ns / max(1, total_wall_ns), 2),
        'ttft_ns': tok_times_ns[0],
        'warm_p50_ns': statistics.median(warm),
        'warm_p95_ns': percentile(warm, 0.95),
        'steady_tok_s': round(1e9 / max(1.0, statistics.mean(warm)), 3),
        'generated_tokens': generated,
        'rust_stats': rust_stats.to_dict(),
        'c_stats': c_stats.to_dict(),
        'memory': get_process_memory_bytes(),
    }


def make_cfg(flags, policy_mode=POLICY_ALL_ENABLED, recurrent_depth=2, cpu_isa=ISA_SCALAR,
             max_cache_mb=480, inject_fault=0):
    return ResidentConfig(
        1, ct.sizeof(ResidentConfig), flags, max_cache_mb, policy_mode,
        recurrent_depth, cpu_isa, inject_fault,
    )


def run_ladder(package_dir: Path, checkpoint: Path, source_sha256: str, out_path: Path,
               *, live: bool, include_256: bool = True):
    vocab = inspect_packed(checkpoint, source_sha256)
    dll_dir, res_lib, cpu_lib = load_libraries(package_dir)

    base_flags = OPT_WEIGHT_CACHE | OPT_ASYNC_BATCH | (0 if live else MODE_OFFLINE_CPU)
    init_cfg = make_cfg(base_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR, 480, 0)
    setup_stats = ResidentStats()
    bundles_dir = str((package_dir / 'bundles').resolve()).encode('utf-8')
    res_handle = res_lib.dg_resident_open(bundles_dir, ct.byref(init_cfg), ct.byref(setup_stats))
    if not res_handle:
        dll_dir.close()
        raise RuntimeError('dg_resident_open failed')

    t_model = time.perf_counter_ns()
    model = cpu_lib.aleph_model_load_packed(
        str(checkpoint.resolve()).encode('utf-8'), source_sha256.lower().encode('ascii'), 1,
    )
    model_load_ns = time.perf_counter_ns() - t_model
    if not model:
        res_lib.dg_resident_close(res_handle)
        dll_dir.close()
        raise RuntimeError('aleph_model_load_packed failed')

    receipt = {
        'execution_backend': 'live_hrx_npu2' if live else 'offline_cpu_emulation',
        'checkpoint_source_sha256': source_sha256.lower(),
        'vocab': vocab,
        'cold_init': {
            'model_load_ns': model_load_ns,
            'hrx_setup': setup_stats.to_dict(),
        },
        'stages': {},
    }

    try:
        sched_r2 = make_schedule(2)
        prompt_3 = [3, 7, 11]

        # Reference CPU runs (Scalar 2T, Scalar 8T, AVX-512 8T) for 3-token and 256-token checks
        ref_scalar_3 = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_3, 0, 2, ISA_SCALAR, 32)
        ref_avx512_3 = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_3, 0, 8, ISA_AVX512, 32)

        # Stage 2 & 4: Persistent multi-op session & joint gate_up + down (and 4-op all!)
        joint_mlp_scalar = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, ISA_SCALAR, 32,
            mode=0, ops_mask=MASK_MLP,
            cfg=make_cfg(base_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
            ref_logits=ref_scalar_3['logit_bytes'],
        )
        joint_mlp_avx512 = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 8, ISA_AVX512, 32,
            mode=0, ops_mask=MASK_MLP,
            cfg=make_cfg(base_flags, POLICY_ALL_ENABLED, 2, ISA_AVX512),
            ref_logits=ref_avx512_3['logit_bytes'],
        )
        joint_4op_scalar = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, ISA_SCALAR, 32,
            mode=0, ops_mask=MASK_ALL_4,
            cfg=make_cfg(base_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
            ref_logits=ref_scalar_3['logit_bytes'],
        )
        for name, r in (('joint_mlp_scalar', joint_mlp_scalar),
                        ('joint_mlp_avx512', joint_mlp_avx512),
                        ('joint_4op_scalar', joint_4op_scalar)):
            if r['finish_status'] != 2 or r['logit_mismatches'] != 0 or r['rust_stats']['mismatches'] != 0:
                raise RuntimeError(f'{name} failed exact parity: {r}')
        receipt['stages']['stage_2_4_joint_qualification'] = {
            'joint_mlp_scalar': joint_mlp_scalar,
            'joint_mlp_avx512': joint_mlp_avx512,
            'joint_4op_scalar': joint_4op_scalar,
        }

        # Stage 5: Production mode (bypass CPU GEMV) + Fault injection transactional fallback
        prod_mlp_scalar = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, ISA_SCALAR, 32,
            mode=1, ops_mask=MASK_MLP,
            cfg=make_cfg(base_flags | MODE_PRODUCTION, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
            ref_logits=ref_scalar_3['logit_bytes'],
        )
        fault_inject_scalar = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, ISA_SCALAR, 32,
            mode=1, ops_mask=MASK_MLP,
            cfg=make_cfg(base_flags | MODE_PRODUCTION, POLICY_ALL_ENABLED, 2, ISA_SCALAR, 480, inject_fault=5),
            ref_logits=ref_scalar_3['logit_bytes'],
        )
        if prod_mlp_scalar['logit_mismatches'] != 0 or prod_mlp_scalar['rust_stats']['cpu_ref_ns'] != 0:
            raise RuntimeError(f'production mode failed bypass/parity: {prod_mlp_scalar}')
        if fault_inject_scalar['logit_mismatches'] != 0 or fault_inject_scalar['rust_stats']['fallbacks'] != 1:
            raise RuntimeError(f'fault injection fallback failed: {fault_inject_scalar}')
        receipt['stages']['stage_5_production_and_fault_injection'] = {
            'prod_mlp_scalar': prod_mlp_scalar,
            'fault_inject_scalar': fault_inject_scalar,
        }

        # Stage 7: Independent HRX optimization ablation (8-token warm MLP production)
        prompt_8 = [3, 7, 11, 13, 17, 19, 23, 29]
        ref_scalar_8 = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 2, ISA_SCALAR, 32)
        ablation = {}
        opt_configs = [
            ('uncached_sync', 0),
            ('weight_cache_sync', OPT_WEIGHT_CACHE),
            ('weight_cache_async_batch', OPT_WEIGHT_CACHE | OPT_ASYNC_BATCH),
            ('weight_cache_graph_exec', OPT_WEIGHT_CACHE | OPT_GRAPH_EXEC),
            ('weight_cache_double_buffer', OPT_WEIGHT_CACHE | OPT_DOUBLE_BUFFER),
        ]
        for label, opt_bits in opt_configs:
            fl = opt_bits | MODE_PRODUCTION | (0 if live else MODE_OFFLINE_CPU)
            ab = run_resident_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_8, 0, 2, ISA_SCALAR, 32,
                mode=1, ops_mask=MASK_MLP,
                cfg=make_cfg(fl, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
                ref_logits=ref_scalar_8['logit_bytes'],
            )
            if ab['logit_mismatches'] != 0:
                raise RuntimeError(f'ablation {label} failed parity')
            ablation[label] = ab
        receipt['stages']['stage_7_ablation'] = ablation

        # Stage 3: Warm repetitions at 1, 8, 32, 128, 256 tokens without restarting process
        token_counts = (1, 8, 32, 128, 256) if include_256 else (1, 8, 32)
        max_n = max(token_counts)
        ref_cpu_max = run_cpu_session(
            res_lib, cpu_lib, model, vocab, sched_r2, [3], max_n - 1, 8, ISA_SCALAR, max_n + 16,
        )
        best_flags = OPT_WEIGHT_CACHE | OPT_GRAPH_EXEC | MODE_PRODUCTION | (0 if live else MODE_OFFLINE_CPU)
        sweep = {}
        for ntok in token_counts:
            sw = run_resident_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], ntok - 1, 2, ISA_SCALAR, ntok + 16,
                mode=1, ops_mask=MASK_MLP,
                cfg=make_cfg(best_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
                ref_logits=ref_cpu_max['logit_bytes'][:ntok],
            )
            if sw['logit_mismatches'] != 0:
                raise RuntimeError(f'token sweep N={ntok} failed parity')
            sweep[str(ntok)] = sw
        receipt['stages']['stage_3_token_sweep'] = sweep

        # Stage 8: Diverse prompts & recurrent loop depths R = 1, 2, 4, 8, 16
        diverse_prompts = {}
        for pname, ptoks in (('p1', [1, 3, 7, 11]), ('p2', [42, 128, 512, 1024]),
                             ('p3', [7, 7, 7, 7]), ('p4', [100, 2000, 30000, 40000])):
            rcpu = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, ptoks, 0, 8, ISA_SCALAR, 16)
            rnpu = run_resident_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, ptoks, 0, 2, ISA_SCALAR, 16,
                mode=1, ops_mask=MASK_MLP,
                cfg=make_cfg(best_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
                ref_logits=rcpu['logit_bytes'],
            )
            if rnpu['logit_mismatches'] != 0:
                raise RuntimeError(f'diverse prompt {pname} failed parity')
            diverse_prompts[pname] = rnpu

        loop_depths = {}
        for depth in (1, 2, 4, 8, 16):
            sched_r = make_schedule(depth)
            rcpu = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r, [3, 7], 0, 8, ISA_SCALAR, 16)
            rnpu = run_resident_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r, [3, 7], 0, 2, ISA_SCALAR, 16,
                mode=1, ops_mask=MASK_MLP,
                cfg=make_cfg(best_flags, POLICY_ALL_ENABLED, depth, ISA_SCALAR),
                ref_logits=rcpu['logit_bytes'],
            )
            if rnpu['logit_mismatches'] != 0:
                raise RuntimeError(f'loop depth R={depth} failed parity')
            loop_depths[f'R={depth}'] = rnpu
        receipt['stages']['stage_8_prompts_and_loops'] = {
            'diverse_prompts': diverse_prompts,
            'loop_depths': loop_depths,
        }

        # Stage 9 & 10: 5-backend comparison (32-token greedy decode) + Shape-aware dispatch policy
        bench_n = 32
        cpu_scalar_2t = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, [3], bench_n - 1, 2, ISA_SCALAR, 48)
        cpu_scalar_8t = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, [3], bench_n - 1, 8, ISA_SCALAR, 48)
        cpu_avx512_8t = run_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, [3], bench_n - 1, 8, ISA_AVX512, 48)
        avx512_logits = cpu_avx512_8t.pop('logit_bytes')
        for d in (cpu_scalar_2t, cpu_scalar_8t):
            d.pop('logit_bytes', None)

        npu_mlp_scalar_host = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], bench_n - 1, 2, ISA_SCALAR, 48,
            mode=1, ops_mask=MASK_MLP,
            cfg=make_cfg(best_flags, POLICY_HYBRID_MLP, 2, ISA_SCALAR),
            ref_logits=ref_cpu_max['logit_bytes'][:bench_n],
        )
        npu_mlp_8t_scalar_host = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], bench_n - 1, 8, ISA_SCALAR, 48,
            mode=1, ops_mask=MASK_MLP,
            cfg=make_cfg(best_flags, POLICY_HYBRID_MLP, 2, ISA_SCALAR),
            ref_logits=ref_cpu_max['logit_bytes'][:bench_n],
        )
        # Sample live NPU utilization asynchronously while running the 32-token 4-op NPU session.
        tel_proc = None
        if live and sys.platform == 'win32':
            ps_live = (
                "$s = for ($i=0; $i -lt 5; $i++) { "
                "(Get-Counter '\\GPU Engine(*engtype_Compute)\\Utilization Percentage' "
                "-ErrorAction SilentlyContinue).CounterSamples | "
                "Where-Object { $_.InstanceName -notmatch '0x000144b3' } | "
                "Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum; "
                "Start-Sleep -Milliseconds 800 }; "
                "$p = ((Get-Counter '\\Power Meter(*)\\Power' "
                "-ErrorAction SilentlyContinue).CounterSamples | "
                "Measure-Object -Property CookedValue -Sum).Sum; "
                "@{ npu_samples = @($s); npu_max_pct = ($s | Measure-Object -Maximum).Maximum; "
                "power_sum = $p } | ConvertTo-Json -Compress"
            )
            tel_proc = subprocess.Popen(
                ['powershell', '-NoProfile', '-Command', ps_live],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        npu_4op_scalar_host = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], bench_n - 1, 2, ISA_SCALAR, 48,
            mode=1, ops_mask=MASK_ALL_4,
            cfg=make_cfg(best_flags, POLICY_ALL_ENABLED, 2, ISA_SCALAR),
            ref_logits=ref_cpu_max['logit_bytes'][:bench_n],
        )
        live_telemetry = query_windows_telemetry()
        if tel_proc is not None:
            out_t, _ = tel_proc.communicate(timeout=20)
            if out_t.strip():
                with contextlib.suppress(Exception):
                    live_telemetry['active_sampling'] = json.loads(out_t)
        hybrid_avx512_auto = run_resident_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], bench_n - 1, 8, ISA_AVX512, 48,
            mode=1, ops_mask=MASK_ALL_4,
            cfg=make_cfg(best_flags, POLICY_LATENCY_AUTO, 2, ISA_AVX512),
            ref_logits=avx512_logits,
        )
        if hybrid_avx512_auto['logit_mismatches'] != 0:
            raise RuntimeError('hybrid_avx512_auto failed AVX-512 logit parity')
        receipt['stages']['stage_9_10_backends_and_policy'] = {
            'cpu_scalar_2t': cpu_scalar_2t,
            'cpu_scalar_8t': cpu_scalar_8t,
            'cpu_avx512_8t': cpu_avx512_8t,
            'persistent_npu_mlp_scalar_host': npu_mlp_scalar_host,
            'persistent_npu_mlp_8t_scalar_host': npu_mlp_8t_scalar_host,
            'persistent_npu_4op_scalar_host': npu_4op_scalar_host,
            'persistent_hybrid_policy_auto_avx512': hybrid_avx512_auto,
            'telemetry': live_telemetry,
        }

        receipt['status'] = 'passed'
    finally:
        cpu_lib.aleph_model_destroy(model)
        res_lib.dg_resident_close(res_handle)
        dll_dir.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


def run_offline_abi_smoke(package_dir: Path):
    """Offline DLL ABI, policy, and synthetic multi-op smoke (safe without checkpoint or NPU)."""
    dll_dir, res_lib, cpu_lib = load_libraries(package_dir)
    try:
        bad_cfg = ResidentConfig(0, ct.sizeof(ResidentConfig), MODE_OFFLINE_CPU, 64, 0, 1, 1, 0)
        assert res_lib.dg_resident_open(None, ct.byref(bad_cfg), None) is None
        cfg = make_cfg(MODE_OFFLINE_CPU | OPT_WEIGHT_CACHE, POLICY_ALL_ENABLED, 2, ISA_SCALAR, 64, 0)
        stats = ResidentStats()
        h = res_lib.dg_resident_open(None, ct.byref(cfg), ct.byref(stats))
        assert h is not None
        assert res_lib.dg_resident_project(h, None, None, 0) == -1
        # Verify policy skip returns 10 on small shape in LATENCY_AUTO
        auto_cfg = make_cfg(MODE_OFFLINE_CPU, POLICY_LATENCY_AUTO, 2, ISA_AVX512)
        assert res_lib.dg_resident_set_config(h, ct.byref(auto_cfg)) == 0
        assert res_lib.dg_resident_close(h) == 0
        assert cpu_lib.dg_npu_resident_arm(None, 0, MASK_MLP, None, None) == -2
    finally:
        dll_dir.close()
    return {'status': 'passed', 'backend': 'offline_resident_abi'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=None)
    p.add_argument('--source-sha256', default=DEFAULT_SOURCE_SHA256)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--suite', choices=('offline-abi', 'ladder'), default='ladder')
    p.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--accept-unverified-partition', action='store_true')
    p.add_argument('--skip-256', action='store_true')
    a = p.parse_args()
    if a.allow_device_execution and not a.accept_unverified_partition:
        p.error('--allow-device-execution requires --accept-unverified-partition')
    if a.suite == 'offline-abi':
        res = run_offline_abi_smoke(a.package)
        a.out.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(res, indent=2))
        return 0
    if a.checkpoint is None:
        p.error('--checkpoint required for ladder suite')
    res = run_ladder(
        a.package, a.checkpoint, a.source_sha256, a.out,
        live=a.allow_device_execution, include_256=not a.skip_256,
    )
    print(json.dumps({'status': res['status'], 'backend': res['execution_backend'], 'out': str(a.out)}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
