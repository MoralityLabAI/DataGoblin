"""Shared ctypes ABI structures, flags, and loaders for NH-03 persistent Windows NPU2 runtime."""
import ctypes as ct
import os
import sys
import zipfile
from pathlib import Path

from windows_resident import (
    DEFAULT_SOURCE_SHA256,
    ISA_AVX512,
    ISA_SCALAR,
    MASK_ALL_4,
    MASK_MLP,
    MODE_OFFLINE_CPU,
    MODE_PRODUCTION,
    OP_DOWN,
    OP_GATE_UP,
    OP_O,
    OP_QKV,
    OPT_ASYNC_BATCH,
    OPT_DOUBLE_BUFFER,
    OPT_GRAPH_EXEC,
    OPT_WEIGHT_CACHE,
    POLICY_ALL_ENABLED,
    POLICY_HYBRID_MLP,
    POLICY_LATENCY_AUTO,
    ResidentConfig,
    ResidentRustStats,
    ResidentStats,
    get_process_cpu_ns,
    get_process_memory_bytes,
    make_cfg,
    make_schedule,
    percentile,
    query_windows_telemetry,
)

# NH-03 extended ResidentFlags bits
OPT_FAST_REDUCE = 1 << 6
OPT_SKIP_OUT_POISON = 1 << 7
OPT_CHECK_WEIGHT_DIGEST = 1 << 8
OPT_UNIFIED_STREAM32 = 1 << 9
OPT_REJECT_STALE_ERROR = 1 << 10
OPT_STRICT_PACKET_COMPAT = 1 << 11

# NH-03 Rust arm modes
RUST_MODE_QUAL = 0
RUST_MODE_PROD = 1
RUST_MODE_SAMPLED = 2
RUST_MODE_CPU_PROFILE = 3

ALL_LAYERS_MASK = (1 << 64) - 1


def make_layer_mask(num_layers: int, total_physical_layers: int = 14) -> int:
    """Return bitmask enabling NPU offload on the first num_layers physical blocks (0..num_layers-1)."""
    if num_layers <= 0:
        return 0
    if num_layers >= total_physical_layers:
        return ALL_LAYERS_MASK
    return (1 << num_layers) - 1


class ResidentDetailedStats(ct.Structure):
    _fields_ = [
        ('abi_version', ct.c_uint32),
        ('struct_bytes', ct.c_uint32),
        ('setup_total_ns', ct.c_uint64),
        ('setup_init_ns', ct.c_uint64),
        ('setup_exe_ns', ct.c_uint64),
        ('setup_alloc_ns', ct.c_uint64),
        ('session_cache_hits', ct.c_uint64),
        ('session_cache_misses', ct.c_uint64),
        ('packet_build_ns', ct.c_uint64),
        ('scale_prep_ns', ct.c_uint64),
        ('digest_check_ns', ct.c_uint64),
        ('weight_upload_bytes', ct.c_uint64),
        ('buf_alloc_ns', ct.c_uint64),
        ('buf_flush_ns', ct.c_uint64),
        ('buf_invalidate_ns', ct.c_uint64),
        ('act_stage_ns', ct.c_uint64),
        ('out_poison_ns', ct.c_uint64),
        ('buffer_alloc_count', ct.c_uint64),
        ('buffer_reuse_count', ct.c_uint64),
        ('dispatch_submit_ns', ct.c_uint64),
        ('dispatch_wait_ns', ct.c_uint64),
        ('readback_ns', ct.c_uint64),
        ('reduce_ns', ct.c_uint64),
        ('weight_cache_hits', ct.c_uint64),
        ('weight_cache_misses', ct.c_uint64),
        ('weight_cache_evictions', ct.c_uint64),
        ('graph_cache_hits', ct.c_uint64),
        ('graph_cache_misses', ct.c_uint64),
        ('graph_cache_evictions', ct.c_uint64),
        ('cache_invalidations', ct.c_uint64),
        ('stale_weight_rejections', ct.c_uint64),
        ('incompatible_packet_rejections', ct.c_uint64),
        ('cache_resident_bytes', ct.c_uint64),
        ('cache_peak_bytes', ct.c_uint64),
        ('scale_cache_bytes', ct.c_uint64),
        ('max_cache_bytes', ct.c_uint64),
        ('op_calls', ct.c_uint64 * 5),
        ('op_chunks', ct.c_uint64 * 5),
        ('op_total_ns', ct.c_uint64 * 5),
        ('op_weight_prep_ns', ct.c_uint64 * 5),
        ('op_act_prep_ns', ct.c_uint64 * 5),
        ('op_dispatch_submit_ns', ct.c_uint64 * 5),
        ('op_dispatch_wait_ns', ct.c_uint64 * 5),
        ('op_readback_ns', ct.c_uint64 * 5),
        ('op_reduce_ns', ct.c_uint64 * 5),
        ('op_min_call_ns', ct.c_uint64 * 5),
        ('op_max_call_ns', ct.c_uint64 * 5),
        ('op_warm_calls', ct.c_uint64 * 5),
        ('op_warm_chunks', ct.c_uint64 * 5),
        ('op_warm_total_ns', ct.c_uint64 * 5),
        ('op_warm_dispatch_wait_ns', ct.c_uint64 * 5),
        ('op_warm_reduce_ns', ct.c_uint64 * 5),
        ('device_total_memory_bytes', ct.c_uint64),
        ('device_free_memory_bytes', ct.c_uint64),
        ('device_memory_info_status', ct.c_int32),
        ('device_total_memory_status', ct.c_int32),
        ('device_compute_units', ct.c_uint32),
        ('cpu_simd_level', ct.c_uint32),
    ]

    def to_dict(self):
        out = {}
        for name, _ in self._fields_:
            val = getattr(self, name)
            out[name] = list(val) if isinstance(val, ct.Array) else int(val)
        return out


class ResidentRustExtStats(ct.Structure):
    _fields_ = [
        ('abi_version', ct.c_uint32),
        ('struct_bytes', ct.c_uint32),
        ('sample_stride', ct.c_uint32),
        ('reserved', ct.c_uint32),
        ('layer_mask', ct.c_uint64),
        ('total_dense_ops', ct.c_uint64),
        ('total_ffn_ops', ct.c_uint64),
        ('npu_offloaded_ops', ct.c_uint64),
        ('sampled_checks', ct.c_uint64),
        ('sampled_mismatches', ct.c_uint64),
        ('oracle_verify_ns', ct.c_uint64),
        ('fallback_ns', ct.c_uint64),
        ('ffn_residual_ns', ct.c_uint64),
        ('ffn_total_ns', ct.c_uint64),
        ('op_total_ns', ct.c_uint64 * 5),
        ('op_cpu_ns', ct.c_uint64 * 5),
        ('op_calls', ct.c_uint64 * 5),
        ('op_npu_calls', ct.c_uint64 * 5),
    ]

    def to_dict(self):
        out = {}
        for name, _ in self._fields_:
            val = getattr(self, name)
            out[name] = list(val) if isinstance(val, ct.Array) else int(val)
        return out


def get_system_memory_bytes():
    if sys.platform != 'win32':
        return {'total_phys_bytes': 0, 'avail_phys_bytes': 0}

    class MEMORYSTATUSEX(ct.Structure):
        _fields_ = [
            ('dwLength', ct.c_uint32),
            ('dwMemoryLoad', ct.c_uint32),
            ('ullTotalPhys', ct.c_uint64),
            ('ullAvailPhys', ct.c_uint64),
            ('ullTotalPageFile', ct.c_uint64),
            ('ullAvailPageFile', ct.c_uint64),
            ('ullTotalVirtual', ct.c_uint64),
            ('ullAvailVirtual', ct.c_uint64),
            ('ullAvailExtendedVirtual', ct.c_uint64),
        ]

    ms = MEMORYSTATUSEX()
    ms.dwLength = ct.sizeof(ms)
    if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(ms)):
        return {
            'total_phys_bytes': int(ms.ullTotalPhys),
            'avail_phys_bytes': int(ms.ullAvailPhys),
            'memory_load_pct': int(ms.dwMemoryLoad),
        }
    return {'total_phys_bytes': 0, 'avail_phys_bytes': 0}


def load_nh03_libraries(package_dir: Path):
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

    vp, i32, u32, u64, f32, sz = ct.c_void_p, ct.c_int32, ct.c_uint32, ct.c_uint64, ct.c_float, ct.c_size_t
    pi32, pi64, pf32 = ct.POINTER(i32), ct.POINTER(ct.c_int64), ct.POINTER(f32)

    res_lib.dg_resident_open.argtypes = [ct.c_char_p, ct.POINTER(ResidentConfig), ct.POINTER(ResidentStats)]
    res_lib.dg_resident_open.restype = vp
    res_lib.dg_resident_project.argtypes = [vp, vp, vp, sz]
    res_lib.dg_resident_project.restype = i32
    res_lib.dg_resident_set_config.argtypes = [vp, ct.POINTER(ResidentConfig)]
    res_lib.dg_resident_set_config.restype = i32
    res_lib.dg_resident_get_stats.argtypes = [vp, ct.POINTER(ResidentStats)]
    res_lib.dg_resident_get_stats.restype = i32
    res_lib.dg_resident_get_detailed_stats.argtypes = [vp, ct.POINTER(ResidentDetailedStats)]
    res_lib.dg_resident_get_detailed_stats.restype = i32
    res_lib.dg_resident_invalidate_weights.argtypes = [vp, vp]
    res_lib.dg_resident_invalidate_weights.restype = i32
    res_lib.dg_resident_invalidate_all.argtypes = [vp]
    res_lib.dg_resident_invalidate_all.restype = i32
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
    cpu_lib.dg_npu_resident_arm_ex.argtypes = [vp, u32, u32, u64, u32, vp, vp]
    cpu_lib.dg_npu_resident_arm_ex.restype = i32
    cpu_lib.dg_npu_resident_finish.argtypes = [vp, ct.POINTER(ResidentRustStats)]
    cpu_lib.dg_npu_resident_finish.restype = i32
    cpu_lib.dg_npu_resident_finish_ex.argtypes = [vp, ct.POINTER(ResidentRustStats), ct.POINTER(ResidentRustExtStats)]
    cpu_lib.dg_npu_resident_finish_ex.restype = i32

    return dll_dir, res_lib, cpu_lib


__all__ = [
    'ALL_LAYERS_MASK',
    'DEFAULT_SOURCE_SHA256',
    'ISA_AVX512',
    'ISA_SCALAR',
    'MASK_ALL_4',
    'MASK_MLP',
    'MODE_OFFLINE_CPU',
    'MODE_PRODUCTION',
    'OPT_ASYNC_BATCH',
    'OPT_CHECK_WEIGHT_DIGEST',
    'OPT_DOUBLE_BUFFER',
    'OPT_FAST_REDUCE',
    'OPT_GRAPH_EXEC',
    'OPT_REJECT_STALE_ERROR',
    'OPT_SKIP_OUT_POISON',
    'OPT_STRICT_PACKET_COMPAT',
    'OPT_UNIFIED_STREAM32',
    'OPT_WEIGHT_CACHE',
    'OP_DOWN',
    'OP_GATE_UP',
    'OP_O',
    'OP_QKV',
    'POLICY_ALL_ENABLED',
    'POLICY_HYBRID_MLP',
    'POLICY_LATENCY_AUTO',
    'RUST_MODE_CPU_PROFILE',
    'RUST_MODE_PROD',
    'RUST_MODE_QUAL',
    'RUST_MODE_SAMPLED',
    'ResidentConfig',
    'ResidentDetailedStats',
    'ResidentRustExtStats',
    'ResidentRustStats',
    'ResidentStats',
    'get_process_cpu_ns',
    'get_process_memory_bytes',
    'get_system_memory_bytes',
    'load_nh03_libraries',
    'make_cfg',
    'make_layer_mask',
    'make_schedule',
    'percentile',
    'query_windows_telemetry',
]
