"""Python ctypes bindings for the CPU-LOOP-01 native Rust SIMD kernel library.

Exposes:
- Runtime CPUID capabilities (`cpu_caps`)
- Persistent affinity-pinned worker pools (`NativePool`)
- Prepacked / quantized native looped Transformer runtime (`NativeEngine`, `NativeSession`)
- Standalone memory-bandwidth, GEMM, and heterogeneous parallel microbenchmarks
- Optional BPD/SVD low-rank factorization of recurrent core blocks.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

DTYPE_MAP = {"fp32": 0, "bf16": 1, "q8": 2, "q8_0": 2, "q4": 3, "q4_0": 3}
PACK_MAP = {"row_major": 0, "prepacked4": 1, "prepacked16": 2}
ISA_MAP = {"auto": 0, "scalar": 1, "avx2": 2, "avx512": 3}
KV_DTYPE_MAP = {"fp32": 0, "bf16": 1, "q8": 2}
ADAPTIVE_KV_MODE_MAP = {"fixed": 0, "monotonic": 1, "masked": 2, "replay": 3}
AFFINITY_MAP = {
    "os_default": 0,
    "physical_p_first": 1,
    "p_cores_only": 2,
    "e_cores_only": 3,
    "compact_smt": 4,
    "ccx0_group": 5,
    "physical_group": 6,
}


class CpuCapsC(ctypes.Structure):
    _fields_ = [
        ("avx2", ctypes.c_int32),
        ("fma", ctypes.c_int32),
        ("avx512f", ctypes.c_int32),
        ("avx512bw", ctypes.c_int32),
        ("avx512dq", ctypes.c_int32),
        ("avx512vl", ctypes.c_int32),
        ("avx512vnni", ctypes.c_int32),
        ("avx512bf16", ctypes.c_int32),
        ("logical_cpus", ctypes.c_int32),
    ]


class DecodeProfileC(ctypes.Structure):
    _fields_ = [
        ("total_ns", ctypes.c_uint64),
        ("embed_ns", ctypes.c_uint64),
        ("rmsnorm_ns", ctypes.c_uint64),
        ("qkv_ns", ctypes.c_uint64),
        ("rope_kv_ns", ctypes.c_uint64),
        ("attn_ns", ctypes.c_uint64),
        ("o_proj_ns", ctypes.c_uint64),
        ("residual_ns", ctypes.c_uint64),
        ("gate_up_ns", ctypes.c_uint64),
        ("silu_mul_ns", ctypes.c_uint64),
        ("down_proj_ns", ctypes.c_uint64),
        ("lm_head_ns", ctypes.c_uint64),
        ("act_quant_ns", ctypes.c_uint64),
        ("barrier_wait_ns", ctypes.c_uint64),
        ("dispatch_count", ctypes.c_uint64),
        ("condvar_wakes", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("batch", ctypes.c_uint64),
    ]


_LIB: ctypes.CDLL | None = None


def _lib_filename() -> str:
    if sys.platform == "win32":
        return "aleph_cpu_kernels.dll"
    if sys.platform == "darwin":
        return "libaleph_cpu_kernels.dylib"
    return "libaleph_cpu_kernels.so"


def _find_library() -> Path:
    override = os.environ.get("ALEPH_NATIVE_LIBRARY")
    if override:
        path = Path(override).resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    here = Path(__file__).resolve().parent
    fname = _lib_filename()
    candidates = [
        here / fname,
        here / "native_kernels" / "target" / "release" / fname,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Native kernel library {fname} not found in {here}. "
        f"Build it via: cd {here / 'native_kernels'} && cargo build --release"
    )


def build_native_library() -> Path:
    """Compile the zero-dependency Rust SIMD kernel crate in release mode."""
    here = Path(__file__).resolve().parent
    crate = here / "native_kernels"
    cargo = Path.home() / ".cargo" / ("cargo.exe" if sys.platform == "win32" else "cargo")
    cmd = [str(cargo) if cargo.exists() else "cargo", "build", "--release"]
    subprocess.run(cmd, cwd=str(crate), check=True)
    src = crate / "target" / "release" / _lib_filename()
    dst = here / _lib_filename()
    dst.write_bytes(src.read_bytes())
    return dst


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    path = _find_library()
    lib = ctypes.CDLL(str(path))

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u64 = ctypes.c_uint64
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.aleph_cpu_caps.argtypes = [ctypes.POINTER(CpuCapsC)]
    lib.aleph_cpu_caps.restype = None

    lib.aleph_pool_create.argtypes = [c_i32, c_i32]
    lib.aleph_pool_create.restype = c_vp
    lib.aleph_pool_destroy.argtypes = [c_vp]
    lib.aleph_pool_destroy.restype = None

    lib.aleph_model_create.argtypes = [c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_fp, c_fp]
    lib.aleph_model_create.restype = c_vp
    lib.aleph_model_add_dense_block.argtypes = [
        c_vp, c_i32, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
    ]
    lib.aleph_model_add_dense_block.restype = None
    lib.aleph_model_add_factored_block.argtypes = [
        c_vp, c_i32, c_fp, c_fp,
        c_fp, c_fp, c_i32,
        c_fp, c_fp, c_i32,
        c_fp, c_fp, c_i32,
        c_fp, c_fp, c_i32,
    ]
    lib.aleph_model_add_factored_block.restype = None
    lib.aleph_model_block_bytes.argtypes = [c_vp]
    lib.aleph_model_block_bytes.restype = c_u64
    lib.aleph_model_total_bytes.argtypes = [c_vp]
    lib.aleph_model_total_bytes.restype = c_u64
    lib.aleph_model_destroy.argtypes = [c_vp]
    lib.aleph_model_destroy.restype = None

    lib.aleph_model_save_packed.argtypes = [c_vp, ctypes.c_char_p, ctypes.c_char_p]
    lib.aleph_model_save_packed.restype = c_i32
    lib.aleph_model_load_packed.argtypes = [ctypes.c_char_p, ctypes.c_char_p, c_i32]
    lib.aleph_model_load_packed.restype = c_vp

    lib.aleph_session_create.argtypes = [c_vp, c_i32, c_i32, c_i32p, c_i32, c_i32, c_i32, c_i32]
    lib.aleph_session_create.restype = c_vp
    lib.aleph_session_cache_bytes.argtypes = [c_vp]
    lib.aleph_session_cache_bytes.restype = c_u64
    lib.aleph_session_reset.argtypes = [c_vp]
    lib.aleph_session_reset.restype = None
    lib.aleph_session_last_visits.argtypes = [c_vp]
    lib.aleph_session_last_visits.restype = c_i32
    lib.aleph_session_replay_count.argtypes = [c_vp]
    lib.aleph_session_replay_count.restype = c_i32
    lib.aleph_session_destroy.argtypes = [c_vp]
    lib.aleph_session_destroy.restype = None

    lib.aleph_session_advance.argtypes = [c_vp, c_vp, c_vp, c_i64p, c_i32, c_fp, c_i32, c_f32, c_i32, c_i32, c_i32]
    lib.aleph_session_advance.restype = None

    lib.aleph_eval_all_logits.argtypes = [c_vp, c_vp, c_i32p, c_i32, c_i64p, c_i32, c_i32, c_fp, c_i32]
    lib.aleph_eval_all_logits.restype = None

    lib.aleph_session_advance_ccx_split.argtypes = [c_vp, c_vp, c_i32, c_vp, c_vp, c_i64p, c_i32, c_fp, c_i32]
    lib.aleph_session_advance_ccx_split.restype = None

    lib.aleph_session_decode_loop.argtypes = [
        c_vp, c_vp, c_vp, c_i64p, c_i32, c_i64p, c_i32, c_f32, c_i32, c_i32,
    ]
    lib.aleph_session_decode_loop.restype = c_i64

    lib.aleph_session_decode_loop_ccx.argtypes = [
        c_vp, c_vp, c_i32, c_vp, c_vp, c_i64p, c_i32, c_i64p, c_i32,
    ]
    lib.aleph_session_decode_loop_ccx.restype = c_i64

    lib.aleph_session_profile_decode.argtypes = [
        c_vp, c_vp, c_vp, c_i64p, c_i32, c_i32, ctypes.POINTER(DecodeProfileC),
    ]
    lib.aleph_session_profile_decode.restype = None

    lib.aleph_bench_parallel_hetero.argtypes = [c_vp, c_vp, c_i32, c_i32, c_i32, c_i32]
    lib.aleph_bench_parallel_hetero.restype = c_f64

    lib.aleph_bench_gemm.argtypes = [c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_u64p]
    lib.aleph_bench_gemm.restype = c_f64

    lib.aleph_bench_mem_bw.argtypes = [c_vp, c_u64, c_i32]
    lib.aleph_bench_mem_bw.restype = c_f64

    _LIB = lib
    return lib


def is_available() -> bool:
    try:
        load_lib()
        return True
    except Exception:
        return False


def cpu_caps() -> dict[str, int | bool]:
    lib = load_lib()
    c = CpuCapsC()
    lib.aleph_cpu_caps(ctypes.byref(c))
    return {
        "avx2": bool(c.avx2),
        "fma": bool(c.fma),
        "avx512f": bool(c.avx512f),
        "avx512bw": bool(c.avx512bw),
        "avx512dq": bool(c.avx512dq),
        "avx512vl": bool(c.avx512vl),
        "avx512vnni": bool(c.avx512vnni),
        "avx512bf16": bool(c.avx512bf16),
        "logical_cpus": int(c.logical_cpus),
    }


def auto_cpu_config(
    *,
    width: int = 2048,
    num_physical_blocks: int = 14,
    dtype: str = "q4",
    batch: int = 1,
) -> dict[str, str | int]:
    """Select optimal (threads, affinity, pack_mode, isa) from detected CPU topology & model geometry.

    Empirically tuned for Zen 5 / Zen 5c hybrid CPUs (CPU-LOOP-03):
    - `Prepacked16` (64B-aligned 16-row K4-interleaved) whenever AVX-512F is present.
    - `os_default` affinity avoids 1-bit pinning barrier convoys under Windows host contention;
      on compact L3-resident models (`width <= 768` & `<= 4` blocks), `ccx0_group` keeps threads
      inside the 16 MB Zen 5 L3 without 1-bit core lock-in.
    - Thread count scales to physical core count (10T on 20-logical hybrid Strix Point) for 1B
      DRAM-streaming decode and batched GEMM, avoiding SMT oversubscription.
    """
    caps = cpu_caps()
    n_log = int(caps["logical_cpus"])
    n_phys = max(1, n_log // 2)
    has_avx512 = bool(caps["avx512f"] and caps["avx512bw"] and caps["avx512dq"] and caps["avx512vl"])

    pack_mode = "prepacked16" if has_avx512 else "prepacked4"
    isa = "avx512" if has_avx512 else ("avx2" if caps["avx2"] else "scalar")

    is_compact_l3 = width <= 768 and num_physical_blocks <= 4 and dtype in ("q4", "q8")
    if is_compact_l3:
        p_cores = 4 if n_log == 20 else max(1, n_phys // 2)
        threads = p_cores if batch <= 4 else n_phys
        affinity = "ccx0_group" if batch <= 4 else "os_default"
    else:
        # 1B-class DRAM-streaming model: all physical cores with guided stealing & OS-free scheduling
        threads = n_phys if n_phys >= 4 else n_log
        affinity = "os_default"

    return {
        "threads": threads,
        "affinity": affinity,
        "pack_mode": pack_mode,
        "isa": isa,
        "logical_cpus": n_log,
        "physical_cores_est": n_phys,
    }


def _as_f32_ptr(t: torch.Tensor | np.ndarray):
    if isinstance(t, torch.Tensor):
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    else:
        arr = np.ascontiguousarray(t, dtype=np.float32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _svd_factor(weight: torch.Tensor, rank_ratio: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Low-rank truncated SVD factorization: W [out, in] ≈ U [out, r] @ V [r, in]."""
    w = weight.detach().to(device="cpu", dtype=torch.float32)
    m, n = w.shape
    r = max(16, min(m, n, round(min(m, n) * rank_ratio)))
    # Align rank to 16 for SIMD efficiency
    r = max(16, min(m, n, (r // 16) * 16 or 16))
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    sr = s[:r].sqrt()
    u_fac = (u[:, :r] * sr[None, :]).contiguous().numpy().astype(np.float32)
    v_fac = (sr[:, None] * vh[:r, :]).contiguous().numpy().astype(np.float32)
    return u_fac, v_fac, int(r)


class NativePool:
    def __init__(self, threads: int = 4, affinity: str = "physical_p_first"):
        self.lib = load_lib()
        self.threads = max(1, int(threads))
        self.affinity = affinity
        policy = AFFINITY_MAP[affinity]
        self._ptr = self.lib.aleph_pool_create(self.threads, policy)
        if not self._ptr:
            raise RuntimeError("failed to create native worker pool")

    @property
    def ptr(self):
        return self._ptr

    def close(self):
        if getattr(self, "_ptr", None):
            self.lib.aleph_pool_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class NativeModelHandle:
    """Owns the packed native Rust model weights."""

    def __init__(
        self,
        torch_model,
        *,
        dtype: str = "q4",
        pack_mode: str = "prepacked4",
        svd_rank_ratio: float | None = None,
        svd_core_only: bool = True,
    ):
        self.lib = load_lib()
        self.cfg = torch_model.cfg
        self.dtype = dtype
        self.pack_mode = pack_mode
        self.svd_rank_ratio = svd_rank_ratio
        self.svd_core_only = svd_core_only

        dt_id = DTYPE_MAP[dtype]
        pm_id = PACK_MAP[pack_mode]

        emb_arr, emb_p = _as_f32_ptr(torch_model.embed.weight)
        fn_arr, fn_p = _as_f32_ptr(torch_model.norm.weight)
        self._ptr = self.lib.aleph_model_create(
            self.cfg.width,
            self.cfg.vocab,
            self.cfg.heads,
            self.cfg.kv,
            self.cfg.context,
            dt_id,
            pm_id,
            emb_p,
            fn_p,
        )
        del emb_arr, fn_arr
        if not self._ptr:
            raise RuntimeError("aleph_model_create failed")

        core_start = getattr(self.cfg, "core_start", 1)
        core_end = getattr(self.cfg, "core_end", len(torch_model.blocks) - 3)

        for idx, blk in enumerate(torch_model.blocks):
            ff = blk.gate.weight.shape[0]
            n1_a, n1_p = _as_f32_ptr(blk.n1.weight)
            n2_a, n2_p = _as_f32_ptr(blk.n2.weight)
            use_svd = svd_rank_ratio is not None and (not svd_core_only or core_start <= idx < core_end)
            if use_svd:
                wqkv = torch.cat([blk.q.weight, blk.kp.weight, blk.v.weight], dim=0)
                wgu = torch.cat([blk.gate.weight, blk.up.weight], dim=0)
                qu, qv, qr = _svd_factor(wqkv, svd_rank_ratio)
                ou, ov, or_ = _svd_factor(blk.o.weight, svd_rank_ratio)
                gu, gv, gr = _svd_factor(wgu, svd_rank_ratio)
                du, dv, dr = _svd_factor(blk.down.weight, svd_rank_ratio)
                self.lib.aleph_model_add_factored_block(
                    self._ptr, ff, n1_p, n2_p,
                    qu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    qv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), qr,
                    ou.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ov.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), or_,
                    gu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    gv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), gr,
                    du.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), dr,
                )
            else:
                q_a, q_p = _as_f32_ptr(blk.q.weight)
                k_a, k_p = _as_f32_ptr(blk.kp.weight)
                v_a, v_p = _as_f32_ptr(blk.v.weight)
                o_a, o_p = _as_f32_ptr(blk.o.weight)
                g_a, g_p = _as_f32_ptr(blk.gate.weight)
                u_a, u_p = _as_f32_ptr(blk.up.weight)
                d_a, d_p = _as_f32_ptr(blk.down.weight)
                self.lib.aleph_model_add_dense_block(
                    self._ptr, ff, n1_p, n2_p, q_p, k_p, v_p, o_p, g_p, u_p, d_p
                )
                del q_a, k_a, v_a, o_a, g_a, u_a, d_a
            del n1_a, n2_a

    @classmethod
    def from_safetensors_streaming(
        cls,
        path: Path | str,
        cfg,
        *,
        dtype: str = "q4",
        pack_mode: str = "prepacked4",
        block_indices: Sequence[int] | None = None,
        svd_rank_ratio: float | None = None,
    ) -> NativeModelHandle:
        """Stream tensors block-by-block from safetensors via raw seek/read (zero mmap commit charge!).
        Avoids Windows os error 1455 and cuts load-time peak RAM from 8 GB to <700 MB for 1B Q4."""
        import json as _json
        import struct as _struct

        self = cls.__new__(cls)
        self.lib = load_lib()
        self.cfg = cfg
        self.dtype = dtype
        self.pack_mode = pack_mode
        self.svd_rank_ratio = svd_rank_ratio
        self.svd_core_only = False
        dt_id = DTYPE_MAP[dtype]
        pm_id = PACK_MAP[pack_mode]

        with open(path, "rb") as f:
            header_len = _struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(header_len).decode("utf-8"))
            data_base = 8 + header_len

            def read_f32(name: str) -> np.ndarray:
                meta = header[name]
                if meta["dtype"] != "F32":
                    raise ValueError(f"expected F32 tensor {name}, got {meta['dtype']}")
                s0, s1 = meta["data_offsets"]
                f.seek(data_base + s0)
                raw = f.read(s1 - s0)
                return np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()

            emb_a, emb_p = _as_f32_ptr(read_f32("embed.weight"))
            fn_a, fn_p = _as_f32_ptr(read_f32("norm.weight"))
            self._ptr = self.lib.aleph_model_create(
                cfg.width, cfg.vocab, cfg.heads, cfg.kv, cfg.context, dt_id, pm_id, emb_p, fn_p
            )
            del emb_a, fn_a
            if not self._ptr:
                raise RuntimeError("aleph_model_create failed")

            indices = list(block_indices) if block_indices is not None else list(range(cfg.num_physical_blocks))
            for src_idx in indices:
                pfx = f"blocks.{src_idx}."
                n1_a, n1_p = _as_f32_ptr(read_f32(pfx + "n1.weight"))
                n2_a, n2_p = _as_f32_ptr(read_f32(pfx + "n2.weight"))
                wq = read_f32(pfx + "q.weight")
                wk = read_f32(pfx + "kp.weight")
                wv = read_f32(pfx + "v.weight")
                wo = read_f32(pfx + "o.weight")
                wg = read_f32(pfx + "gate.weight")
                wu = read_f32(pfx + "up.weight")
                wd = read_f32(pfx + "down.weight")
                ff = int(wg.shape[0])
                if svd_rank_ratio is not None:
                    wqkv = torch.from_numpy(np.concatenate([wq, wk, wv], axis=0))
                    wgu = torch.from_numpy(np.concatenate([wg, wu], axis=0))
                    wo_t = torch.from_numpy(wo)
                    wd_t = torch.from_numpy(wd)
                    del wq, wk, wv, wo, wg, wu, wd
                    qu, qv, qr = _svd_factor(wqkv, svd_rank_ratio)
                    del wqkv
                    ou, ov, or_ = _svd_factor(wo_t, svd_rank_ratio)
                    del wo_t
                    gu, gv, gr = _svd_factor(wgu, svd_rank_ratio)
                    del wgu
                    du, dv, dr = _svd_factor(wd_t, svd_rank_ratio)
                    del wd_t
                    self.lib.aleph_model_add_factored_block(
                        self._ptr, ff, n1_p, n2_p,
                        qu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        qv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), qr,
                        ou.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ov.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), or_,
                        gu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        gv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), gr,
                        du.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        dv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), dr,
                    )
                else:
                    q_a, q_p = _as_f32_ptr(wq)
                    k_a, k_p = _as_f32_ptr(wk)
                    v_a, v_p = _as_f32_ptr(wv)
                    o_a, o_p = _as_f32_ptr(wo)
                    g_a, g_p = _as_f32_ptr(wg)
                    u_a, u_p = _as_f32_ptr(wu)
                    d_a, d_p = _as_f32_ptr(wd)
                    self.lib.aleph_model_add_dense_block(
                        self._ptr, ff, n1_p, n2_p, q_p, k_p, v_p, o_p, g_p, u_p, d_p
                    )
                    del q_a, k_a, v_a, o_a, g_a, u_a, d_a, wq, wk, wv, wo, wg, wu, wd
                del n1_a, n2_a
        return self

    def save_packed(self, path: str | Path, source_sha256: str) -> Path:
        """Serialize already-quantized/packed weights to a validated `.alephp` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rc = int(
            self.lib.aleph_model_save_packed(
                self._ptr,
                str(p).encode("utf-8"),
                source_sha256.strip().encode("ascii"),
            )
        )
        if rc != 0:
            raise RuntimeError(f"aleph_model_save_packed failed with code {rc} for {p}")
        return p

    @classmethod
    def load_packed(
        cls,
        path: str | Path,
        cfg,
        *,
        expected_source_sha256: str = "",
        dtype: str = "q4",
        pack_mode: str = "prepacked16",
        strict_isa: bool = False,
    ) -> NativeModelHandle:
        """Load and cryptographically verify a persistent `.alephp` packed checkpoint."""
        self = cls.__new__(cls)
        self.lib = load_lib()
        self.cfg = cfg
        self.dtype = dtype
        self.pack_mode = pack_mode
        sha_bytes = expected_source_sha256.strip().encode("ascii") if expected_source_sha256 else b""
        self._ptr = self.lib.aleph_model_load_packed(
            str(Path(path)).encode("utf-8"),
            sha_bytes if sha_bytes else None,
            1 if strict_isa else 0,
        )
        if not self._ptr:
            raise RuntimeError(
                f"Failed to load or verify packed checkpoint {path} "
                f"(magic/version/source-SHA256/payload-SHA256/ISA check failed)"
            )
        return self

    @classmethod
    def load_or_pack_safetensors(
        cls,
        safetensors_path: str | Path,
        cfg,
        *,
        source_sha256: str,
        cache_path: str | Path,
        dtype: str = "q4",
        pack_mode: str = "prepacked16",
    ) -> tuple[NativeModelHandle, bool]:
        """Load from verified `.alephp` cache if valid; otherwise stream-pack and persist it."""
        cp = Path(cache_path)
        if cp.exists():
            try:
                nm = cls.load_packed(
                    cp,
                    cfg,
                    expected_source_sha256=source_sha256,
                    dtype=dtype,
                    pack_mode=pack_mode,
                )
                return nm, True
            except RuntimeError:
                pass
        nm = cls.from_safetensors_streaming(safetensors_path, cfg, dtype=dtype, pack_mode=pack_mode)
        nm.save_packed(cp, source_sha256)
        return nm, False

    @property
    def ptr(self):
        return self._ptr

    @property
    def block_bytes(self) -> int:
        return int(self.lib.aleph_model_block_bytes(self._ptr))

    @property
    def total_bytes(self) -> int:
        return int(self.lib.aleph_model_total_bytes(self._ptr))

    def eval_all_logits(
        self,
        pool: NativePool,
        word: Sequence[int],
        ids: torch.Tensor,
        *,
        isa: str = "auto",
    ) -> torch.Tensor:
        """Evaluate exact teacher-forced full-sequence logits [batch, seq_t, vocab] in one call."""
        b, t = int(ids.shape[0]), int(ids.shape[1])
        sched = np.ascontiguousarray([int(v) for v in word], dtype=np.int32)
        arr = np.ascontiguousarray(ids.detach().cpu().numpy(), dtype=np.int64)
        out = np.empty((b, t, self.cfg.vocab), dtype=np.float32)
        self.lib.aleph_eval_all_logits(
            pool.ptr,
            self._ptr,
            sched.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(sched),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            b,
            t,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ISA_MAP[isa],
        )
        return torch.from_numpy(out)

    def close(self):
        if getattr(self, "_ptr", None):
            self.lib.aleph_model_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


class NativeSessionHandle:
    def __init__(
        self,
        native_model: NativeModelHandle,
        batch: int,
        capacity: int,
        word: Sequence[int],
        *,
        kv_dtype: str = "fp32",
        shared_kv_by_block: bool = False,
        adaptive_kv_mode: str = "fixed",
        pool: NativePool | None = None,
        pool_ccx1: NativePool | None = None,
        ccx_split_b0: int | None = None,
        isa: str = "auto",
        adaptive_tau: float = 0.0,
        min_visits: int = 0,
        tail_visits: int = 3,
    ):
        self.lib = native_model.lib
        self.native_model = native_model
        self.batch = int(batch)
        self.capacity = int(capacity)
        self.word = tuple(int(v) for v in word)
        self.length = 0
        self.isa = ISA_MAP[isa]
        self.adaptive_kv_mode = adaptive_kv_mode
        self.adaptive_tau = float(adaptive_tau)
        self.min_visits = int(min_visits)
        self.tail_visits = int(tail_visits)
        self.pool = pool
        self.pool_ccx1 = pool_ccx1
        self.ccx_split_b0 = ccx_split_b0 if ccx_split_b0 is not None else max(1, batch // 2)

        sched_arr = np.ascontiguousarray(self.word, dtype=np.int32)
        self._ptr = self.lib.aleph_session_create(
            native_model.ptr,
            self.batch,
            self.capacity,
            sched_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(self.word),
            KV_DTYPE_MAP[kv_dtype],
            1 if shared_kv_by_block else 0,
            ADAPTIVE_KV_MODE_MAP[adaptive_kv_mode],
        )
        if not self._ptr:
            raise RuntimeError("aleph_session_create failed")
        self.cache_bytes = int(self.lib.aleph_session_cache_bytes(self._ptr))
        self._logits_buf = np.empty((self.batch, native_model.cfg.vocab), dtype=np.float32)

    def enable_mlp_v2(self):
        """Fresh-session opt-in for the experimental exact Q4 P16 MLP path."""
        fn = self.lib.aleph_session_set_mlp_v2
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        fn.restype = ctypes.c_int32
        if self.native_model.dtype != "q4" or self.native_model.pack_mode != "prepacked16":
            raise ValueError("MLP v2 requires Q4 P16")
        if self.isa not in (ISA_MAP["auto"], ISA_MAP["avx512"]):
            raise ValueError("MLP v2 requires AVX512 VNNI")
        rc = fn(self._ptr, 1)
        if rc:
            raise ValueError(f"MLP v2 rejected ({rc})")

    @property
    def last_executed_visits(self) -> int:
        return int(self.lib.aleph_session_last_visits(self._ptr))

    @property
    def replay_count(self) -> int:
        return int(self.lib.aleph_session_replay_count(self._ptr))

    def reset(self):
        self.lib.aleph_session_reset(self._ptr)
        self.length = 0

    def advance(self, ids: torch.Tensor, *, forced_core_visits: int = 0) -> torch.Tensor:
        if ids.ndim != 2 or ids.shape[0] != self.batch:
            raise ValueError("expected [batch, seq_t] int64 CPU tensor")
        seq_t = int(ids.shape[1])
        if self.length + seq_t > self.capacity:
            raise ValueError("capacity exceeded")
        if self.length and seq_t != 1:
            raise ValueError("after prefill, submit one token per row")
        arr = np.ascontiguousarray(ids.detach().cpu().numpy(), dtype=np.int64)
        ids_p = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        out_p = self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if self.pool_ccx1 is not None and self.batch >= 2:
            self.lib.aleph_session_advance_ccx_split(
                self.pool.ptr,
                self.pool_ccx1.ptr,
                self.ccx_split_b0,
                self.native_model.ptr,
                self._ptr,
                ids_p,
                seq_t,
                out_p,
                self.isa,
            )
        else:
            self.lib.aleph_session_advance(
                self.pool.ptr,
                self.native_model.ptr,
                self._ptr,
                ids_p,
                seq_t,
                out_p,
                self.isa,
                self.adaptive_tau,
                self.min_visits,
                self.tail_visits,
                int(forced_core_visits),
            )
        self.length += seq_t
        return torch.from_numpy(self._logits_buf.copy())

    def decode_loop(self, first_tokens: torch.Tensor, steps: int) -> tuple[torch.Tensor, int]:
        """Run `steps` greedy decode steps inside one C-ABI call (zero Python per-step overhead)."""
        if self.length + steps > self.capacity:
            raise ValueError("capacity exceeded")
        cur = np.ascontiguousarray(first_tokens.detach().cpu().numpy(), dtype=np.int64).reshape(self.batch)
        out = np.empty((self.batch, steps), dtype=np.int64)
        if self.pool_ccx1 is not None and self.batch >= 2:
            total_visits = int(
                self.lib.aleph_session_decode_loop_ccx(
                    self.pool.ptr,
                    self.pool_ccx1.ptr,
                    self.ccx_split_b0,
                    self.native_model.ptr,
                    self._ptr,
                    cur.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    steps,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    self.isa,
                )
            )
        else:
            total_visits = int(
                self.lib.aleph_session_decode_loop(
                    self.pool.ptr,
                    self.native_model.ptr,
                    self._ptr,
                    cur.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    steps,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    self.isa,
                    self.adaptive_tau,
                    self.min_visits,
                    self.tail_visits,
                )
            )
        self.length += steps
        return torch.from_numpy(out), total_visits

    def profile_decode(self, first_tokens: torch.Tensor, steps: int) -> dict:
        """Run `steps` profiled decode steps returning exact per-phase ms, % share, and sync stats."""
        if self.length + steps > self.capacity:
            raise ValueError("capacity exceeded")
        cur = np.ascontiguousarray(first_tokens.detach().cpu().numpy(), dtype=np.int64).reshape(self.batch)
        prof = DecodeProfileC()
        self.lib.aleph_session_profile_decode(
            self.pool.ptr,
            self.native_model.ptr,
            self._ptr,
            cur.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(steps),
            self.isa,
            ctypes.byref(prof),
        )
        self.length += steps
        tot = max(1, int(prof.total_ns))
        def ms(ns):
            return round(ns / 1e6 / max(1, steps), 3)

        def pct(ns):
            return round(100.0 * ns / tot, 2)

        phases_sum = (
            prof.embed_ns + prof.rmsnorm_ns + prof.qkv_ns + prof.rope_kv_ns + prof.attn_ns
            + prof.o_proj_ns + prof.residual_ns + prof.gate_up_ns + prof.silu_mul_ns
            + prof.down_proj_ns + prof.lm_head_ns
        )
        sched_ns = max(0, tot - phases_sum)
        return {
            "steps": int(prof.steps),
            "batch": int(prof.batch),
            "agg_tps": round(prof.batch * prof.steps / (tot / 1e9), 2),
            "ms_per_step": {
                "total": ms(tot),
                "qkv": ms(prof.qkv_ns),
                "attn": ms(prof.attn_ns),
                "o_proj": ms(prof.o_proj_ns),
                "gate_up": ms(prof.gate_up_ns),
                "silu_mul": ms(prof.silu_mul_ns),
                "down_proj": ms(prof.down_proj_ns),
                "lm_head": ms(prof.lm_head_ns),
                "rmsnorm": ms(prof.rmsnorm_ns),
                "rope_kv": ms(prof.rope_kv_ns),
                "residual": ms(prof.residual_ns),
                "embed": ms(prof.embed_ns),
                "sched_other": ms(sched_ns),
                "act_quant_subset": ms(prof.act_quant_ns),
                "barrier_wait_subset": ms(prof.barrier_wait_ns),
            },
            "pct_of_total": {
                "qkv": pct(prof.qkv_ns),
                "attn": pct(prof.attn_ns),
                "o_proj": pct(prof.o_proj_ns),
                "gate_up": pct(prof.gate_up_ns),
                "silu_mul": pct(prof.silu_mul_ns),
                "down_proj": pct(prof.down_proj_ns),
                "lm_head": pct(prof.lm_head_ns),
                "rmsnorm": pct(prof.rmsnorm_ns),
                "rope_kv": pct(prof.rope_kv_ns),
                "residual": pct(prof.residual_ns),
                "embed": pct(prof.embed_ns),
                "sched_other": pct(sched_ns),
                "act_quant_subset": pct(prof.act_quant_ns),
                "barrier_wait_subset": pct(prof.barrier_wait_ns),
            },
            "sync": {
                "dispatches_per_step": round(prof.dispatch_count / max(1, steps), 1),
                "condvar_wakes_per_step": round(prof.condvar_wakes / max(1, steps), 2),
                "total_condvar_wakes": int(prof.condvar_wakes),
            },
        }

    def close(self):
        if getattr(self, "_ptr", None):
            self.lib.aleph_session_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def bench_mem_bw(pool: NativePool, num_bytes: int, iters: int) -> float:
    return float(load_lib().aleph_bench_mem_bw(pool.ptr, int(num_bytes), int(iters)))


def bench_gemm(
    pool: NativePool,
    m: int,
    n: int,
    k: int,
    *,
    dtype: str = "q4",
    pack_mode: str = "prepacked4",
    isa: str = "auto",
    iters: int = 50,
) -> dict[str, float | int]:
    w_bytes = ctypes.c_uint64(0)
    elapsed = float(
        load_lib().aleph_bench_gemm(
            pool.ptr,
            int(m),
            int(n),
            int(k),
            DTYPE_MAP[dtype],
            PACK_MAP[pack_mode],
            ISA_MAP[isa],
            int(iters),
            ctypes.byref(w_bytes),
        )
    )
    flops = 2.0 * m * n * k * iters
    return {
        "elapsed_s": elapsed,
        "gflops": flops / elapsed / 1e9,
        "eff_gb_s": (w_bytes.value * iters) / elapsed / 1e9,
        "weight_bytes": int(w_bytes.value),
        "us_per_call": (elapsed / iters) * 1e6,
    }


def bench_parallel_hetero(
    model_a: NativeModelHandle,
    model_b: NativeModelHandle,
    batch: int,
    iters: int,
    *,
    parallel_ccx: bool,
    isa: str = "auto",
) -> float:
    return float(
        load_lib().aleph_bench_parallel_hetero(
            model_a.ptr,
            model_b.ptr,
            int(batch),
            int(iters),
            1 if parallel_ccx else 0,
            ISA_MAP[isa],
        )
    )
