"""Regression & parity tests for CPU-LOOP-01 native Rust SIMD engine and Baby Goblin 3L."""
from __future__ import annotations

import pytest
import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config, generate_ids, selftest


def test_pr129_selftest_and_3l_parity():
    res = selftest()
    assert res["threaded_runner_parity"] is True
    assert res["checkpoint_roundtrip"] is True
    assert res["native_parameter_count"] == 999_352_320
    assert res["max_abs_error"] < 2e-5
    if res["native"]["available"]:
        assert res["native"]["baby_goblin_3l_fp32_max_err"] < 3e-5
        assert res["native"]["baby_goblin_3l_ccx_max_err"] < 3e-5


@pytest.mark.skipif(not nb.is_available(), reason="native SIMD library not built")
@pytest.mark.parametrize("dtype", ["fp32", "bf16", "q8", "q4"])
def test_isa_and_packing_exactness_one_block(dtype: str):
    """Scalar, AVX2, and AVX-512 plus RowMajor vs Prepacked4 must agree to FP32 rounding."""
    torch.manual_seed(42)
    cfg = Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=32)
    m = AlephCPU(cfg).eval().requires_grad_(False)
    ids = torch.randint(0, 128, (4, 5))
    pool = nb.NativePool(4, "p_cores_only")
    nm_pre = nb.NativeModelHandle(m, dtype=dtype, pack_mode="prepacked4")
    nm_rm = nb.NativeModelHandle(m, dtype=dtype, pack_mode="row_major")
    outs = {}
    for isa in ("scalar", "avx2", "avx512"):
        s = nb.NativeSessionHandle(nm_pre, 4, 16, [0], pool=pool, isa=isa)
        outs[isa] = s.advance(ids)
        s.close()
    s_rm = nb.NativeSessionHandle(nm_rm, 4, 16, [0], pool=pool, isa="avx512")
    z_rm = s_rm.advance(ids)
    s_rm.close()
    nm_pre.close()
    nm_rm.close()
    pool.close()

    torch.testing.assert_close(outs["scalar"], outs["avx2"], atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(outs["scalar"], outs["avx512"], atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(outs["avx512"], z_rm, atol=3e-5, rtol=1e-5)


@pytest.mark.skipif(not nb.is_available(), reason="native SIMD library not built")
def test_3l_schedules_kv_dtypes_svd_and_adaptive_halting():
    torch.manual_seed(137)
    cfg = Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=64)
    m = AlephCPU(cfg).eval().requires_grad_(False)
    ids = torch.randint(0, 128, (2, 8))

    # Block-major schedule parity vs PyTorch reference
    ref_bm = m.reference(ids, reasoning=4, answer=0, block_major=True)[:, -1]
    m.prepare("fp32", backend="native", threads=2, affinity="p_cores_only")
    s_bm = m.session(2, 16, reasoning=4, answer=0, block_major=True)
    z_bm = s_bm.advance(ids)
    assert float((z_bm - ref_bm).abs().max()) < 3e-5

    # BF16 and Q8 KV caches + shared-block KV
    for kv_dt in ("bf16", "q8"):
        m.prepare("q4", backend="native", threads=2, affinity="p_cores_only", kv_dtype=kv_dt)
        gen = generate_ids(m, ids[:, :5], 3, reasoning=4, answer=0)
        assert gen.shape == (2, 3)

    m.prepare("q4", backend="native", threads=2, affinity="p_cores_only", shared_kv_by_block=True)
    s_sh = m.session(2, 16, reasoning=4, answer=0)
    assert s_sh.advance(ids).shape == (2, 128)

    # SVD low-rank factored blocks
    m.prepare("q4", backend="native", threads=2, affinity="p_cores_only", svd_rank_ratio=0.5, svd_core_only=False)
    s_svd = m.session(2, 16, reasoning=4, answer=0)
    assert s_svd.advance(ids).shape == (2, 128)

    # Adaptive early halting reduces executed visits when tau is large
    m.prepare("q4", backend="native", threads=2, affinity="p_cores_only")
    s_ad = m.session(2, 24, reasoning=8, answer=0, adaptive_tau=10.0, min_visits=3, tail_visits=0)
    z = s_ad.advance(ids[:, :5])
    _, total_v = s_ad.decode_loop(z.argmax(-1), 4)
    assert total_v < 4 * 24
    m._release_native()
