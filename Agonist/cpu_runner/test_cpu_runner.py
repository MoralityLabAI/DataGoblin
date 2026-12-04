"""Regression & parity tests for CPU-LOOP-01 native Rust SIMD engine and Baby Goblin 3L."""
from __future__ import annotations

import pytest
import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config, generate_ids, schedule, selftest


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
    s_ad = m.session(
        2,
        24,
        reasoning=8,
        answer=0,
        adaptive_kv_mode="masked",
        adaptive_tau=10.0,
        min_visits=3,
        tail_visits=0,
    )
    z = s_ad.advance(ids[:, :5])
    _, total_v = s_ad.decode_loop(z.argmax(-1), 4)
    assert total_v < 4 * 24
    m._release_native()


@pytest.mark.skipif(not nb.is_available(), reason="native SIMD library not built")
def test_adversarial_alternating_shallow_deep_adaptive_kv_modes():
    """Stage B adversarial test: alternate shallow (3 visits) and deep (12 visits) tokens
    and verify exactness / safety invariants for Fixed, Monotonic, Masked, Replay, and Shared-KV."""
    torch.manual_seed(2026)
    cfg = Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=32)
    m = AlephCPU(cfg).eval().requires_grad_(False)
    ids = torch.randint(0, 128, (2, 8))

    # Full fixed-depth reference logits at positions 0..7 (R=4 -> 12 visits)
    ref_deep_all = m.reference(ids, reasoning=4, answer=0)
    ref_shallow_all = m.reference(ids, reasoning=1, answer=0)

    m.prepare("fp32", backend="native", threads=2, affinity="p_cores_only")

    # 1. Fixed mode ignores shallow override and always executes all 12 visits -> exact match to ref_deep
    s_fix = m.session(2, 16, reasoning=4, answer=0, adaptive_kv_mode="fixed")
    assert s_fix.execution_semantics == "exact_fixed_depth"
    z_fix = s_fix.advance(ids[:, :4], forced_core_visits=3)
    assert s_fix.last_executed_visits == 12
    for pos in range(4, 8):
        z_fix = s_fix.advance(ids[:, pos : pos + 1], forced_core_visits=3 if pos % 2 == 0 else 12)
        assert s_fix.last_executed_visits == 12
    torch.testing.assert_close(z_fix, ref_deep_all[:, -1], atol=3e-5, rtol=1e-5)

    # 2. Monotonic mode: once shallow (3 visits) runs, deeper requests are clamped to 3 -> exact match to ref_shallow!
    s_mon = m.session(2, 16, reasoning=4, answer=0, adaptive_kv_mode="monotonic")
    assert s_mon.execution_semantics == "exact_monotonic_depth"
    s_mon.advance(ids[:, :4], forced_core_visits=3)
    assert s_mon.last_executed_visits == 3
    for pos in range(4, 8):
        z_mon = s_mon.advance(ids[:, pos : pos + 1], forced_core_visits=12 if pos % 2 == 1 else 3)
        assert s_mon.last_executed_visits == 3
    torch.testing.assert_close(z_mon, ref_shallow_all[:, -1], atol=3e-5, rtol=1e-5)

    # 3. Replay mode: alternating shallow (3) -> deep (12) -> shallow (3) -> deep (12)
    #    backfills missing historical KV entries and matches full non-halted deep reference EXACTLY!
    s_rep = m.session(2, 16, reasoning=4, answer=0, adaptive_kv_mode="replay")
    assert s_rep.execution_semantics == "exact_replay_backfill"
    s_rep.advance(ids[:, :4], forced_core_visits=3)  # prefill shallow (visits 3..11 missing for pos 0..3)
    assert s_rep.last_executed_visits == 3
    z_rep_4 = s_rep.advance(ids[:, 4:5], forced_core_visits=12)  # deep! triggers exact backfill of pos 0..3
    assert s_rep.last_executed_visits == 12
    assert s_rep.replay_count >= 1
    torch.testing.assert_close(z_rep_4, ref_deep_all[:, 4], atol=3e-5, rtol=1e-5)
    s_rep.advance(ids[:, 5:6], forced_core_visits=3)  # shallow again (visit 3..11 skipped for pos 5)
    assert s_rep.last_executed_visits == 3
    z_rep_6 = s_rep.advance(ids[:, 6:7], forced_core_visits=12)  # deep again! triggers backfill for pos 5
    assert s_rep.replay_count >= 2
    torch.testing.assert_close(z_rep_6, ref_deep_all[:, 6], atol=3e-5, rtol=1e-5)
    z_rep_7 = s_rep.advance(ids[:, 7:8], forced_core_visits=12)  # deep consecutive (zero extra replay needed!)
    torch.testing.assert_close(z_rep_7, ref_deep_all[:, 7], atol=3e-5, rtol=1e-5)

    # 4. Masked mode: explicitly masks out skipped positions so attention NEVER reads uninitialized zero slots!
    s_msk = m.session(2, 16, reasoning=4, answer=0, adaptive_kv_mode="masked")
    assert s_msk.execution_semantics == "approximate_masked_kv"
    s_msk.advance(ids[:, :4], forced_core_visits=3)  # pos 0..3 have kv_valid=0 for visits 3..11
    z_msk_4 = s_msk.advance(ids[:, 4:5], forced_core_visits=12)  # attends ONLY to self (pos 4) in visits 3..11
    assert torch.isfinite(z_msk_4).all()
    assert s_msk.replay_count == 0
    # Verify masked mode does NOT silently equal deep full-prefix (it's approximate because pos 0..3 are masked!)
    assert float((z_msk_4 - ref_deep_all[:, 4]).abs().max()) > 1e-3

    # 5. Cyclic vs Block-Major explicit architectural separation
    s_cyc = m.session(2, 16, reasoning=4, answer=0, schedule_mode="cyclic")
    s_bm = m.session(2, 16, reasoning=4, answer=0, schedule_mode="block_major")
    assert s_cyc.architecture_identity == "native_cyclic"
    assert s_bm.architecture_identity == "distinct_non_equivalent_block_major"
    assert s_cyc.word != s_bm.word
    z_cyc = s_cyc.advance(ids)
    z_bm = s_bm.advance(ids)
    assert float((z_cyc - z_bm).abs().max()) > 1e-2

    # 6. Teacher-forced eval_all_logits matches PyTorch reference across ALL sequence positions
    all_logits = m._native_model.eval_all_logits(m._native_pool, s_cyc.word, ids, isa="avx512")
    torch.testing.assert_close(all_logits, ref_deep_all, atol=3e-5, rtol=1e-5)

    # 7. Shared-KV explicitly labeled as approximate architectural variant
    m.prepare("fp32", backend="native", threads=2, affinity="p_cores_only", shared_kv_by_block=True)
    s_sh = m.session(2, 16, reasoning=4, answer=0)
    assert s_sh.execution_semantics == "approximate_architectural_shared_kv"
    m._release_native()


def test_hardware_telemetry_and_analytical_separation():
    from Agonist.cpu_runner import telemetry
    pmc = telemetry.probe_hardware_pmc_capabilities()
    snap = telemetry.snapshot_host_telemetry("unit_test")
    ana = telemetry.analytical_cache_residency_model(
        block_bytes=5_100_000, lm_head_bytes=14_200_000, kv_active_bytes=1_000_000, loops_r=8, measured_tps=250.0
    )
    assert "telemetry_mode" in pmc
    assert snap["measurement_kind"] == "direct_hardware_and_os_telemetry"
    assert ana["measurement_kind"] == "analytical_estimate_not_pmc"
    assert ana["estimated_dram_traffic_reduction_pct"] > 50.0


def test_prepacked16_parity_batch_independence_and_thread_invariance():
    """CPU-LOOP-03 Gate: Prepacked16 parity vs FP32 & Prepacked4, batch independence, and 1T==8T."""
    from Agonist.cpu_runner import native_backend as nb

    if not nb.is_available():
        pytest.skip("native library not compiled")

    cfg = Config(width=128, heads=8, kv=2, core_ff=256, shell_ff=192, vocab=512, context=64)
    torch.manual_seed(103)
    model = AlephCPU(cfg).eval()
    word = schedule(2, 1)
    p1 = nb.NativePool(1, "os_default")
    p8 = nb.NativePool(8, "os_default")

    ids_full = torch.randint(0, cfg.vocab, (9, 10), generator=torch.Generator().manual_seed(303))
    ref_fp32 = model.reference(ids_full, 2, 1)[:, -1, :]

    for dt in ("fp32", "bf16", "q8", "q4"):
        nm4 = nb.NativeModelHandle(model, dtype=dt, pack_mode="prepacked4")
        nm16 = nb.NativeModelHandle(model, dtype=dt, pack_mode="prepacked16")

        s4 = nb.NativeSessionHandle(nm4, 9, 16, word, pool=p8, isa="auto")
        s16_8t = nb.NativeSessionHandle(nm16, 9, 16, word, pool=p8, isa="auto")
        s16_1t = nb.NativeSessionHandle(nm16, 9, 16, word, pool=p1, isa="auto")

        s4.advance(ids_full)
        z16 = s16_8t.advance(ids_full)
        s16_1t.advance(ids_full)

        # Multi-token cached decode step
        nxt = z16.argmax(-1)[:, None]
        z4_d = s4.advance(nxt)
        z16_d = s16_8t.advance(nxt)
        z1t_d = s16_1t.advance(nxt)

        cos_p4_p16 = float(torch.nn.functional.cosine_similarity(z4_d, z16_d, dim=-1).mean())
        assert cos_p4_p16 > 0.9995, f"{dt} Prepacked16 diverged from Prepacked4: {cos_p4_p16}"
        assert torch.allclose(z16_d, z1t_d, atol=1e-4, rtol=1e-4), f"{dt} 8T vs 1T mismatch"

        if dt == "fp32":
            assert torch.allclose(z16, ref_fp32, atol=1e-4, rtol=1e-4)

        # Batch independence: row 5 decoded alone must match row 5 inside B=9 batch!
        s_single = nb.NativeSessionHandle(nm16, 1, 16, word, pool=p8, isa="auto")
        s_single.advance(ids_full[5:6])
        zs_d = s_single.advance(nxt[5:6])
        assert torch.allclose(zs_d[0], z16_d[5], atol=1e-4, rtol=1e-4), f"{dt} batch independence failed"

        s4.close()
        s16_8t.close()
        s16_1t.close()
        s_single.close()
        nm4.close()
        nm16.close()

    p1.close()
    p8.close()


def test_persistent_alephp_save_load_and_integrity_rejection(tmp_path):
    """CPU-LOOP-03 Gate: .alephp round-trip bit-exactness, source-SHA binding, and tamper rejection."""
    from Agonist.cpu_runner import native_backend as nb

    if not nb.is_available():
        pytest.skip("native library not compiled")

    cfg = Config(width=128, heads=8, kv=2, core_ff=256, shell_ff=192, vocab=512, context=64)
    torch.manual_seed(202)
    model = AlephCPU(cfg).eval()
    word = schedule(2, 1)
    src_sha = "a" * 64
    wrong_sha = "b" * 64

    nm = nb.NativeModelHandle(model, dtype="q4", pack_mode="prepacked16")
    packed_path = tmp_path / "test_model_q4.alephp"
    nm.save_packed(packed_path, src_sha)
    assert packed_path.exists() and packed_path.stat().st_size > 256

    # Reload with matching SHA-256 -> bit-exact logits!
    nm2 = nb.NativeModelHandle.load_packed(
        packed_path,
        cfg,
        expected_source_sha256=src_sha,
        dtype="q4",
        pack_mode="prepacked16",
    )
    pool = nb.NativePool(4, "os_default")
    ids = torch.randint(0, cfg.vocab, (2, 8), generator=torch.Generator().manual_seed(55))
    s1 = nb.NativeSessionHandle(nm, 2, 16, word, pool=pool)
    s2 = nb.NativeSessionHandle(nm2, 2, 16, word, pool=pool)
    z1 = s1.advance(ids)
    z2 = s2.advance(ids)
    assert torch.equal(z1, z2), "Reloaded .alephp must produce bit-identical logits!"
    s1.close()
    s2.close()
    nm.close()
    nm2.close()
    pool.close()

    # Wrong source SHA-256 must be rejected
    with pytest.raises(RuntimeError):
        nb.NativeModelHandle.load_packed(packed_path, cfg, expected_source_sha256=wrong_sha)

    # Corrupting 1 byte in payload must fail SHA-256 integrity verification!
    raw = bytearray(packed_path.read_bytes())
    raw[-17] ^= 0xFF
    bad_path = tmp_path / "corrupted.alephp"
    bad_path.write_bytes(raw)
    with pytest.raises(RuntimeError):
        nb.NativeModelHandle.load_packed(bad_path, cfg, expected_source_sha256=src_sha)


def test_auto_cpu_config_and_profile_decode():
    """CPU-LOOP-03 Gate: topology-aware auto_cpu_config & phase profiler sanity."""
    from Agonist.cpu_runner import native_backend as nb

    if not nb.is_available():
        pytest.skip("native library not compiled")

    ac_1b = nb.auto_cpu_config(width=2048, num_physical_blocks=14, dtype="q4", batch=1)
    assert ac_1b["threads"] >= 1
    assert ac_1b["affinity"] in nb.AFFINITY_MAP
    assert ac_1b["pack_mode"] in nb.PACK_MAP

    cfg = Config(width=128, heads=8, kv=2, core_ff=256, shell_ff=192, vocab=512, context=64)
    model = AlephCPU(cfg).eval()
    nm = nb.NativeModelHandle(model, dtype="q4", pack_mode=str(ac_1b["pack_mode"]))
    pool = nb.NativePool(4, "os_default")
    sess = nb.NativeSessionHandle(nm, 2, 24, schedule(2, 1), pool=pool)
    ids = torch.randint(0, cfg.vocab, (2, 8))
    z = sess.advance(ids)
    prof = sess.profile_decode(z.argmax(-1), 4)
    assert prof["steps"] == 4 and prof["batch"] == 2
    assert prof["agg_tps"] > 0.0
    assert prof["ms_per_step"]["total"] > 0.0
    sess.close()
    nm.close()
    pool.close()
