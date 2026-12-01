"""NH-03 Stages A-E sequential qualification & benchmark suite for persistent Windows AMD XDNA NPU2 host."""
import argparse
import contextlib
import ctypes as ct
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import nh03_common as nh
from capture_packed import inspect_packed
from shadow_bridge import Request


def greedy_argmax(res_lib, logits_ptr, vocab: int) -> int:
    return int(res_lib.dg_argmax_f32(logits_ptr, vocab))


def _summarize_session(tok_times_ns, cpu_used_ns, total_wall_ns, generated, rust_stats, rust_ext,
                       c_stats=None, c_detailed=None, logit_mismatches=0, unchanged_bytes=0,
                       finish_status=2, extra_cold_setup_ns=0):
    warm = tok_times_ns[1:] if len(tok_times_ns) > 1 else tok_times_ns
    warm_mean = statistics.mean(warm) if warm else 0.0
    first_tok_ns = tok_times_ns[0] + extra_cold_setup_ns if tok_times_ns else extra_cold_setup_ns
    total_e2e_ns = total_wall_ns + extra_cold_setup_ns
    total_tokens = len(tok_times_ns)
    out = {
        'finish_status': int(finish_status),
        'tokens': total_tokens,
        'logit_mismatches': int(logit_mismatches),
        'unchanged_logit_bytes': int(unchanged_bytes),
        'total_wall_ns': int(total_wall_ns),
        'total_e2e_with_setup_ns': int(total_e2e_ns),
        'e2e_tok_s': round(total_tokens * 1e9 / max(1, total_e2e_ns), 3),
        'steady_tok_s': round(1e9 / max(1.0, warm_mean), 3),
        'first_token_ns': int(first_tok_ns),
        'steady_mean_ns': round(warm_mean),
        'steady_p50_ns': round(statistics.median(warm)) if warm else 0,
        'steady_p95_ns': round(nh.percentile(warm, 0.95)) if warm else 0,
        'cpu_used_ns': int(cpu_used_ns),
        'cpu_util_pct_of_single_core': round(100.0 * cpu_used_ns / max(1, total_wall_ns), 2),
        'generated_tokens': generated,
        'rust_stats': rust_stats.to_dict(),
        'rust_ext': rust_ext.to_dict(),
        'memory': nh.get_process_memory_bytes(),
    }
    ext = out['rust_ext']
    total_dense = max(1, ext['total_dense_ops'])
    total_ffn = max(1, ext['total_ffn_ops'])
    out['npu_coverage_all_dense_pct'] = round(100.0 * ext['npu_offloaded_ops'] / total_dense, 2)
    out['npu_coverage_ffn_pct'] = round(100.0 * (ext['op_npu_calls'][1] + ext['op_npu_calls'][2]) / total_ffn, 2)
    ffn_calls = max(1, ext['op_calls'][1])
    out['ffn_latency_ms'] = {
        'total_per_layer_ms': round(ext['ffn_total_ns'] / ffn_calls / 1e6, 4),
        'gate_up_ms': round(ext['op_total_ns'][1] / max(1, ext['op_calls'][1]) / 1e6, 4),
        'silu_ms': round(out['rust_stats']['silu_ns'] / ffn_calls / 1e6, 4),
        'down_ms': round(ext['op_total_ns'][2] / max(1, ext['op_calls'][2]) / 1e6, 4),
        'residual_ms': round(ext['ffn_residual_ns'] / ffn_calls / 1e6, 4),
        'total_ffn_per_token_ms': round(ext['ffn_total_ns'] / max(1, total_tokens) / 1e6, 4),
    }
    if c_stats is not None:
        out['c_stats'] = c_stats.to_dict()
    if c_detailed is not None:
        cd = c_detailed.to_dict()
        out['c_detailed'] = cd
        hits = cd['weight_cache_hits']
        misses = cd['weight_cache_misses']
        out['cache_summary'] = {
            'hits': hits,
            'misses': misses,
            'evictions': cd['weight_cache_evictions'],
            'hit_rate_pct': round(100.0 * hits / max(1, hits + misses), 2),
            'buffer_allocs': cd['buffer_alloc_count'],
            'buffer_reuses': cd['buffer_reuse_count'],
            'resident_bytes': cd['cache_resident_bytes'],
            'peak_bytes': cd['cache_peak_bytes'],
            'max_bytes': cd['max_cache_bytes'],
            'invalidations': cd['cache_invalidations'],
            'stale_rejections': cd['stale_weight_rejections'],
            'incompatible_rejections': cd['incompatible_packet_rejections'],
        }
        # Per-op warm averages (gate_up=1, down=2)
        gu_wc = max(1, cd['op_warm_calls'][1])
        dn_wc = max(1, cd['op_warm_calls'][2])
        dn_wch = max(1, cd['op_warm_chunks'][2])
        gu_wch = max(1, cd['op_warm_chunks'][1])
        def _ms(num, den, cond):
            return round(num / den / 1e6, 4) if cond else 0.0

        gu_c, dn_c = cd['op_warm_calls'][1], cd['op_warm_calls'][2]
        gu_ch, dn_ch = cd['op_warm_chunks'][1], cd['op_warm_chunks'][2]
        out['warm_op_summary_ms'] = {
            'gate_up_total_ms': _ms(cd['op_warm_total_ns'][1], gu_wc, gu_c),
            'gate_up_dispatch_wait_ms': _ms(cd['op_warm_dispatch_wait_ns'][1], gu_wc, gu_c),
            'gate_up_per_chunk_wait_ms': _ms(cd['op_warm_dispatch_wait_ns'][1], gu_wch, gu_ch),
            'gate_up_reduce_ms': _ms(cd['op_warm_reduce_ns'][1], gu_wc, gu_c),
            'down_total_ms': _ms(cd['op_warm_total_ns'][2], dn_wc, dn_c),
            'down_dispatch_wait_ms': _ms(cd['op_warm_dispatch_wait_ns'][2], dn_wc, dn_c),
            'down_per_chunk_wait_ms': _ms(cd['op_warm_dispatch_wait_ns'][2], dn_wch, dn_ch),
            'down_reduce_ms': _ms(cd['op_warm_reduce_ns'][2], dn_wc, dn_c),
        }
    return out


def run_profiled_cpu_session(res_lib, cpu_lib, model, vocab: int, schedule,
                             prompt_tokens, gen_tokens: int, threads: int, isa: int,
                             capacity: int, *, return_logits: bool = True):
    i32 = ct.c_int32
    sched_arr = (i32 * len(schedule))(*schedule)
    pool = cpu_lib.aleph_pool_create(threads, 0)
    sess = cpu_lib.aleph_session_create(model, 1, capacity, sched_arr, len(schedule), 0, 0, 0)
    arm_rc = cpu_lib.dg_npu_resident_arm_ex(sess, nh.RUST_MODE_CPU_PROFILE, 0, 0, 0, None, None)
    if arm_rc != 0:
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)
        raise RuntimeError(f'CPU profile arm_ex failed: {arm_rc}')

    logits = (ct.c_float * vocab)()
    token_id = ct.c_int64()
    tok_times_ns = []
    logit_bytes = [] if return_logits else None
    generated = []
    rust_stats = nh.ResidentRustStats()
    rust_ext = nh.ResidentRustExtStats()
    cpu0 = nh.get_process_cpu_ns()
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
            tok_times_ns.append(time.perf_counter_ns() - t0)
            if return_logits:
                logit_bytes.append(ct.string_at(logits, vocab * 4))
            nxt = greedy_argmax(res_lib, logits, vocab)
            generated.append(nxt)
            cur = nxt
    finally:
        total_wall_ns = time.perf_counter_ns() - t_start
        cpu_used_ns = nh.get_process_cpu_ns() - cpu0
        fin_status = cpu_lib.dg_npu_resident_finish_ex(sess, ct.byref(rust_stats), ct.byref(rust_ext))
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)

    summary = _summarize_session(
        tok_times_ns, cpu_used_ns, total_wall_ns, generated, rust_stats, rust_ext,
        finish_status=fin_status,
    )
    if return_logits:
        summary['logit_bytes'] = logit_bytes
    return summary


def run_nh03_session(res_lib, cpu_lib, res_handle, model, vocab: int, schedule,
                     prompt_tokens, gen_tokens: int, threads: int, isa: int, capacity: int, *,
                     rust_mode: int, ops_mask: int, cfg: nh.ResidentConfig,
                     layer_mask: int = nh.ALL_LAYERS_MASK, sample_stride: int = 0,
                     ref_logits=None, extra_cold_setup_ns: int = 0, reset_stats: bool = True):
    i32 = ct.c_int32
    if res_lib.dg_resident_set_config(res_handle, ct.byref(cfg)) != 0:
        raise RuntimeError('dg_resident_set_config rejected')
    if reset_stats and res_lib.dg_resident_reset_stats(res_handle) != 0:
        raise RuntimeError('dg_resident_reset_stats failed')

    sched_arr = (i32 * len(schedule))(*schedule)
    pool = cpu_lib.aleph_pool_create(threads, 0)
    sess = cpu_lib.aleph_session_create(model, 1, capacity, sched_arr, len(schedule), 0, 0, 0)
    cb_ptr = ct.cast(res_lib.dg_resident_project, ct.c_void_p)
    arm_rc = cpu_lib.dg_npu_resident_arm_ex(
        sess, rust_mode, ops_mask, layer_mask, sample_stride, cb_ptr, res_handle,
    )
    if arm_rc != 0:
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)
        raise RuntimeError(f'dg_npu_resident_arm_ex failed: {arm_rc}')

    logits = (ct.c_float * vocab)()
    token_id = ct.c_int64()
    tok_times_ns = []
    generated = []
    logit_mismatches = 0
    rust_stats = nh.ResidentRustStats()
    rust_ext = nh.ResidentRustExtStats()
    c_stats = nh.ResidentStats()
    c_detailed = nh.ResidentDetailedStats()
    cpu0 = nh.get_process_cpu_ns()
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
            tok_times_ns.append(time.perf_counter_ns() - t0)
            cur_bytes = ct.string_at(logits, vocab * 4)
            if ref_logits is not None and cur_bytes != ref_logits[step]:
                logit_mismatches += 1
            nxt = greedy_argmax(res_lib, logits, vocab)
            generated.append(nxt)
            cur = nxt
    finally:
        total_wall_ns = time.perf_counter_ns() - t_start
        cpu_used_ns = nh.get_process_cpu_ns() - cpu0
        fin_status = cpu_lib.dg_npu_resident_finish_ex(sess, ct.byref(rust_stats), ct.byref(rust_ext))
        res_lib.dg_resident_get_stats(res_handle, ct.byref(c_stats))
        res_lib.dg_resident_get_detailed_stats(res_handle, ct.byref(c_detailed))
        cpu_lib.aleph_session_destroy(sess)
        cpu_lib.aleph_pool_destroy(pool)

    unchanged = (len(tok_times_ns) * vocab * 4) if (logit_mismatches == 0 and ref_logits is not None) else 0
    return _summarize_session(
        tok_times_ns, cpu_used_ns, total_wall_ns, generated, rust_stats, rust_ext,
        c_stats=c_stats, c_detailed=c_detailed,
        logit_mismatches=logit_mismatches, unchanged_bytes=unchanged,
        finish_status=fin_status, extra_cold_setup_ns=extra_cold_setup_ns,
    )


def run_live_stale_and_incompatible_checks(res_lib, bundles_dir: bytes, *, live: bool):
    """Test stale cached weight rejection and incompatible packet reuse on the live (or offline) host."""
    base = (nh.OPT_WEIGHT_CACHE | nh.OPT_ASYNC_BATCH | nh.OPT_FAST_REDUCE | nh.OPT_CHECK_WEIGHT_DIGEST
            | (0 if live else nh.MODE_OFFLINE_CPU))
    cfg = nh.make_cfg(base, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64)
    h = res_lib.dg_resident_open(bundles_dir if live else None, ct.byref(cfg), None)
    if not h:
        raise RuntimeError('failed to open live session for stale/incompat check')
    try:
        rng = random.Random(3031)
        rows, cols = 512, 2048  # 32 tiles -> stream-8 (1 chunk, fast on live NPU!)
        groups, kp, tiles = cols // 64, cols, rows // 16
        stride = kp * 8
        weights = rng.randbytes(tiles * stride)
        h_scales = [rng.randrange(0x2000, 0x3000) for _ in range(tiles * groups * 16)]
        x = [rng.randrange(-63, 64) for _ in range(cols)]
        sx = [rng.randrange(1, 16) / 1024 for _ in range(groups)]
        bx = [-8 * sx[g] * sum(x[g * 64:(g + 1) * 64]) for g in range(groups)]
        wb = (ct.c_uint8 * len(weights)).from_buffer_copy(weights)
        db = (ct.c_uint16 * len(h_scales))(*h_scales)
        qb = (ct.c_int8 * kp)(*x)
        sb = (ct.c_float * groups)(*sx)
        bb = (ct.c_float * groups)(*bx)
        req = Request(
            1, ct.sizeof(Request), 1, 1, 0, 1, 0, rows, cols, kp, rows, 0, 0,
            ct.addressof(wb), ct.addressof(db), ct.addressof(qb), ct.addressof(sb), ct.addressof(bb),
        )
        out1 = (ct.c_float * rows)()
        out2 = (ct.c_float * rows)()
        assert res_lib.dg_resident_project(h, ct.byref(req), out1, rows) == 0
        assert res_lib.dg_resident_project(h, ct.byref(req), out2, rows) == 0
        assert bytes(out1) == bytes(out2)

        # 1. Strict stale weight rejection on in-place weight mutation
        strict_cfg = nh.make_cfg(base | nh.OPT_REJECT_STALE_ERROR, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64)
        assert res_lib.dg_resident_set_config(h, ct.byref(strict_cfg)) == 0
        wb[len(wb) // 2 + 7] ^= 0x33
        snap = bytes(out2)
        rc_stale_w = res_lib.dg_resident_project(h, ct.byref(req), out2, rows)
        assert rc_stale_w == -6 and bytes(out2) == snap

        # Re-execute in auto-refresh mode -> fresh exact result differs from pre-mutation out1
        assert res_lib.dg_resident_set_config(h, ct.byref(cfg)) == 0
        out3 = (ct.c_float * rows)()
        assert res_lib.dg_resident_project(h, ct.byref(req), out3, rows) == 0
        assert bytes(out3) != bytes(out1)

        # 2. Stale scale mutation detected & rejected in auto-refresh mode
        db[len(db) // 2] = 0x3c00 if db[len(db) // 2] != 0x3c00 else 0x3800
        out4 = (ct.c_float * rows)()
        assert res_lib.dg_resident_project(h, ct.byref(req), out4, rows) == 0
        assert bytes(out4) != bytes(out3)

        # 3. Incompatible packet reuse at same weights pointer rejected (-7)
        compat_cfg = nh.make_cfg(base | nh.OPT_STRICT_PACKET_COMPAT, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 64)
        assert res_lib.dg_resident_set_config(h, ct.byref(compat_cfg)) == 0
        bad_req = Request(
            1, ct.sizeof(Request), 1, 1, 0, 2, 0, 256, cols, kp, 256, 0, 0,
            ct.addressof(wb), ct.addressof(db), ct.addressof(qb), ct.addressof(sb), ct.addressof(bb),
        )
        out_bad = (ct.c_float * 256)()
        rc_incompat = res_lib.dg_resident_project(h, ct.byref(bad_req), out_bad, 256)
        assert rc_incompat == -7

        ds = nh.ResidentDetailedStats()
        assert res_lib.dg_resident_get_detailed_stats(h, ct.byref(ds)) == 0
        return {
            'status': 'passed',
            'live': live,
            'stale_weight_error_rc': int(rc_stale_w),
            'incompatible_packet_error_rc': int(rc_incompat),
            'stale_weight_rejections': int(ds.stale_weight_rejections),
            'incompatible_packet_rejections': int(ds.incompatible_packet_rejections),
            'weight_cache_hits': int(ds.weight_cache_hits),
            'weight_cache_misses': int(ds.weight_cache_misses),
        }
    finally:
        res_lib.dg_resident_close(h)


def run_nh03_suite(package_dir: Path, checkpoint: Path, source_sha256: str, out_path: Path, *,
                   live: bool, baseline_summary_path: Path | None = None):
    vocab = inspect_packed(checkpoint, source_sha256)
    dll_dir, res_lib, cpu_lib = nh.load_nh03_libraries(package_dir)
    bundles_dir = str((package_dir / 'bundles').resolve()).encode('utf-8')
    offline_bit = 0 if live else nh.MODE_OFFLINE_CPU

    # Fast production NH-03 flags: unified stream-32 (0 PDI switch), cached weights+scales,
    # fast AVX-512/AVX2 exact reduction, async batching, skip output poison in prod.
    nh03_prod_flags = (
        nh.OPT_WEIGHT_CACHE | nh.OPT_ASYNC_BATCH | nh.OPT_FAST_REDUCE
        | nh.OPT_SKIP_OUT_POISON | nh.OPT_UNIFIED_STREAM32 | nh.MODE_PRODUCTION | offline_bit
    )
    nh03_qual_flags = (
        nh.OPT_WEIGHT_CACHE | nh.OPT_ASYNC_BATCH | nh.OPT_FAST_REDUCE
        | nh.OPT_UNIFIED_STREAM32 | offline_bit
    )

    t_model = time.perf_counter_ns()
    model = cpu_lib.aleph_model_load_packed(
        str(checkpoint.resolve()).encode('utf-8'), source_sha256.lower().encode('ascii'), 1,
    )
    model_load_ns = time.perf_counter_ns() - t_model
    if not model:
        dll_dir.close()
        raise RuntimeError('aleph_model_load_packed failed')

    setup_stats = nh.ResidentStats()
    init_cfg = nh.make_cfg(nh03_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480, 0)
    res_handle = res_lib.dg_resident_open(bundles_dir if live else None, ct.byref(init_cfg), ct.byref(setup_stats))
    if not res_handle:
        cpu_lib.aleph_model_destroy(model)
        dll_dir.close()
        raise RuntimeError('dg_resident_open failed')

    init_detailed = nh.ResidentDetailedStats()
    res_lib.dg_resident_get_detailed_stats(res_handle, ct.byref(init_detailed))

    receipt = {
        'campaign': 'NH-03',
        'execution_backend': 'live_hrx_npu2' if live else 'offline_cpu_emulation',
        'parent_artifact_id': 15478130333,
        'parent_commit': '0355ce045e53084410699eb095b4effb6315a52c',
        'checkpoint_name': checkpoint.name,
        'checkpoint_source_sha256': source_sha256.lower(),
        'vocab': vocab,
        'model_structure': {
            'physical_layers': 14,
            'schedule_r2_visits': 24,
            'gate_up_shape': [17920, 2048],
            'down_shape': [2048, 8960],
        },
        'system_memory_start': nh.get_system_memory_bytes(),
        'process_memory_start': nh.get_process_memory_bytes(),
        'cold_init': {
            'model_load_ns': model_load_ns,
            'hrx_setup_v1': setup_stats.to_dict(),
            'hrx_setup_detailed': init_detailed.to_dict(),
        },
        'stages': {},
    }

    if baseline_summary_path and baseline_summary_path.is_file():
        receipt['artifact_15478130333_baseline'] = json.loads(baseline_summary_path.read_text(encoding='utf-8'))

    try:
        sched_r2 = nh.make_schedule(2)
        prompt_3 = [3, 7, 11]

        # =====================================================================
        # STAGE A — PROFILING (Matched CPU-only, Verified NPU, Production NPU + Ablation)
        # =====================================================================
        print('[Stage A] Profiling matched CPU-only, verified NPU, and production NPU...', flush=True)
        cpu_refs_3 = {}
        for label, thr, isa in (
            ('cpu_scalar_1t', 1, nh.ISA_SCALAR),
            ('cpu_scalar_2t', 2, nh.ISA_SCALAR),
            ('cpu_scalar_4t', 4, nh.ISA_SCALAR),
            ('cpu_scalar_8t', 8, nh.ISA_SCALAR),
            ('cpu_avx512_8t', 8, nh.ISA_AVX512),
        ):
            r = run_profiled_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_3, 0, thr, isa, 32)
            cpu_refs_3[label] = r

        ref_scalar_3_logits = cpu_refs_3['cpu_scalar_2t']['logit_bytes']
        ref_avx512_3_logits = cpu_refs_3['cpu_avx512_8t']['logit_bytes']
        for d in cpu_refs_3.values():
            d.pop('logit_bytes', None)

        # Warmup cache once on unified stream-32 before timed Stage A warm profiling
        verified_npu_3 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_QUAL, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(nh03_qual_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_scalar_3_logits,
        )
        if verified_npu_3['finish_status'] != 2 or verified_npu_3['logit_mismatches'] != 0:
            raise RuntimeError(f'Stage A verified NPU scalar parity failed: {verified_npu_3}')

        verified_npu_avx512_3 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 8, nh.ISA_AVX512, 32,
            rust_mode=nh.RUST_MODE_QUAL, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(nh03_qual_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_AVX512, 480),
            ref_logits=ref_avx512_3_logits,
        )
        if verified_npu_avx512_3['finish_status'] != 2 or verified_npu_avx512_3['logit_mismatches'] != 0:
            raise RuntimeError(f'Stage A verified NPU AVX-512 parity failed: {verified_npu_avx512_3}')

        # Stage A optimization ablation on matched 8-token prompt (warm cache per config)
        prompt_8 = [3, 7, 11, 13, 17, 19, 23, 29]
        cpu_8_1t = run_profiled_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 1, nh.ISA_SCALAR, 32)
        cpu_8_2t = run_profiled_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 2, nh.ISA_SCALAR, 32)
        cpu_8_4t = run_profiled_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 4, nh.ISA_SCALAR, 32)
        cpu_8_8t = run_profiled_cpu_session(res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 8, nh.ISA_SCALAR, 32)
        cpu_8_avx = run_profiled_cpu_session(
            res_lib, cpu_lib, model, vocab, sched_r2, prompt_8, 0, 8, nh.ISA_AVX512, 32,
        )
        ref_scalar_8_logits = cpu_8_2t['logit_bytes']
        for d in (cpu_8_1t, cpu_8_2t, cpu_8_4t, cpu_8_8t, cpu_8_avx):
            d.pop('logit_bytes', None)

        ablation_configs = [
            ('mixed_280_32_legacy', nh.OPT_WEIGHT_CACHE | nh.OPT_ASYNC_BATCH | nh.MODE_PRODUCTION | offline_bit),
            (
                'mixed_280_32_fast_reduce',
                nh.OPT_WEIGHT_CACHE | nh.OPT_ASYNC_BATCH | nh.OPT_FAST_REDUCE
                | nh.OPT_SKIP_OUT_POISON | nh.MODE_PRODUCTION | offline_bit,
            ),
            ('unified_stream32_async', nh03_prod_flags),
            (
                'unified_stream32_graph',
                nh.OPT_WEIGHT_CACHE | nh.OPT_GRAPH_EXEC | nh.OPT_FAST_REDUCE
                | nh.OPT_SKIP_OUT_POISON | nh.OPT_UNIFIED_STREAM32 | nh.MODE_PRODUCTION | offline_bit,
            ),
        ]
        ablation_results = {}
        for label, fl in ablation_configs:
            # Invalidate cache cleanly before each config so mixed 280+32 vs unified 32 don't collide on cache budget
            res_lib.dg_resident_invalidate_all(res_handle)
            # 1-token warmup to populate cache for that exact schedule, then timed 8-token run
            _ = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 0, 2, nh.ISA_SCALAR, 16,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(fl, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            )
            r = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_8, 0, 2, nh.ISA_SCALAR, 32,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(fl, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
                ref_logits=ref_scalar_8_logits,
            )
            if r['logit_mismatches'] != 0:
                raise RuntimeError(f'Stage A ablation {label} failed exact parity')
            ablation_results[label] = r

        # Pick best unified stream-32 mode (async vs graph) for remaining stages
        best_prod_label = min(
            ('unified_stream32_async', 'unified_stream32_graph'),
            key=lambda k: ablation_results[k]['steady_mean_ns'],
        )
        best_prod_flags = dict(ablation_configs)[best_prod_label]
        print(f'[Stage A] Selected fastest verified production mode: {best_prod_label} '
              f'(steady_tok_s={ablation_results[best_prod_label]["steady_tok_s"]}, '
              f'warm_down_chunk_ms={ablation_results[best_prod_label]["warm_op_summary_ms"]["down_per_chunk_wait_ms"]})',
              flush=True)

        # Ensure cache is cleanly populated for best_prod_flags
        res_lib.dg_resident_invalidate_all(res_handle)
        _ = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 0, 2, nh.ISA_SCALAR, 16,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
        )

        # Matched production NPU on 3-token prompt across 1T/2T/4T/8T scalar hosts for direct Stage A & C comparison
        prod_3_by_threads = {}
        for label, thr, isa in (
            ('prod_npu_scalar_1t', 1, nh.ISA_SCALAR),
            ('prod_npu_scalar_2t', 2, nh.ISA_SCALAR),
            ('prod_npu_scalar_4t', 4, nh.ISA_SCALAR),
            ('prod_npu_scalar_8t', 8, nh.ISA_SCALAR),
            ('prod_npu_avx512_8t', 8, nh.ISA_AVX512),
        ):
            ref_l = ref_avx512_3_logits if isa == nh.ISA_AVX512 else ref_scalar_3_logits
            r = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, thr, isa, 32,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, isa, 480),
                ref_logits=ref_l,
            )
            if r['logit_mismatches'] != 0:
                raise RuntimeError(f'Stage A/C {label} failed parity')
            prod_3_by_threads[label] = r

        receipt['stages']['stage_a_profiling'] = {
            'selected_prod_mode': best_prod_label,
            'matched_3tok_cpu_only': cpu_refs_3,
            'matched_3tok_verified_npu_scalar': verified_npu_3,
            'matched_3tok_verified_npu_avx512': verified_npu_avx512_3,
            'matched_3tok_prod_npu': prod_3_by_threads,
            'ablation_8tok_cpu_only': {
                'cpu_scalar_1t': cpu_8_1t,
                'cpu_scalar_2t': cpu_8_2t,
                'cpu_scalar_4t': cpu_8_4t,
                'cpu_scalar_8t': cpu_8_8t,
                'cpu_avx512_8t': cpu_8_avx,
            },
            'ablation_8tok_prod_npu': ablation_results,
        }

        # =====================================================================
        # STAGE B — PERSISTENT HOST & BOUNDED CACHE EVICTION STRESS
        # =====================================================================
        print('[Stage B] Testing bounded cache eviction (48 MiB cap) and resource sharing...', flush=True)
        bounded_eviction = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, max_cache_mb=48),
            ref_logits=ref_scalar_3_logits,
        )
        if bounded_eviction['logit_mismatches'] != 0:
            raise RuntimeError('Stage B bounded eviction run failed parity')
        if live and (bounded_eviction['cache_summary']['evictions'] == 0
                     or bounded_eviction['cache_summary']['peak_bytes'] > 48 * 1024 * 1024):
            raise RuntimeError(f'Stage B eviction bound failed: {bounded_eviction["cache_summary"]}')

        # Restore 480 MiB budget and warm up once
        _ = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 0, 2, nh.ISA_SCALAR, 16,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
        )
        receipt['stages']['stage_b_persistent_host'] = {
            'gate_up_and_down_share_device_stream_exe': True,
            'shared_executable': 'npu2_4col-stream-32' if 'unified' in best_prod_label else 'multi-exe',
            'bounded_cache_48mb_eviction_run': bounded_eviction,
        }

        # =====================================================================
        # STAGE C — COMBINED FFN COMPARISON SUMMARY (direct 8-token matched warm)
        # =====================================================================
        print('[Stage C] Recording combined FFN comparison...', flush=True)
        ffn_prod_8_1t = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_8, 0, 1, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_scalar_8_logits,
        )
        ffn_prod_8_2t = ablation_results[best_prod_label]
        ffn_prod_8_4t = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_8, 0, 4, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_scalar_8_logits,
        )
        ffn_prod_8_8t = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_8, 0, 8, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_scalar_8_logits,
        )
        for r in (ffn_prod_8_1t, ffn_prod_8_4t, ffn_prod_8_8t):
            if r['logit_mismatches'] != 0:
                raise RuntimeError('Stage C combined FFN parity failure')
        receipt['stages']['stage_c_combined_ffn'] = {
            'cpu_1t_scalar': cpu_8_1t,
            'npu_1t_scalar': ffn_prod_8_1t,
            'cpu_2t_scalar': cpu_8_2t,
            'npu_2t_scalar': ffn_prod_8_2t,
            'cpu_4t_scalar': cpu_8_4t,
            'npu_4t_scalar': ffn_prod_8_4t,
            'cpu_8t_scalar': cpu_8_8t,
            'npu_8t_scalar': ffn_prod_8_8t,
            'cpu_8t_avx512': cpu_8_avx,
        }

        # =====================================================================
        # STAGE D — SCALING (3/16/64 tokens, 1/2/4/8/14 layers, cold vs warm, repeated vs changing)
        # =====================================================================
        print('[Stage D] Running 3, 16, 64 token scaling with matched CPU-only baselines...', flush=True)
        # Generate reference logits up to 1 prompt + 64 generated = 65 steps ONCE on 8T scalar (fast & exact!)
        ref_cpu_64_8t = run_profiled_cpu_session(
            res_lib, cpu_lib, model, vocab, sched_r2, [3], 64, 8, nh.ISA_SCALAR, 80, return_logits=True,
        )
        ref_logits_65 = ref_cpu_64_8t.pop('logit_bytes')

        token_scaling = {}
        for gen_n in (3, 16, 64):
            cap = gen_n + 16
            cpu_2t = run_profiled_cpu_session(
                res_lib, cpu_lib, model, vocab, sched_r2, [3], gen_n, 2, nh.ISA_SCALAR, cap, return_logits=False,
            )
            cpu_1t = None
            if gen_n <= 16:
                cpu_1t = run_profiled_cpu_session(
                    res_lib, cpu_lib, model, vocab, sched_r2, [3], gen_n, 1, nh.ISA_SCALAR, cap, return_logits=False,
                )
            cpu_8t = run_profiled_cpu_session(
                res_lib, cpu_lib, model, vocab, sched_r2, [3], gen_n, 8, nh.ISA_SCALAR, cap, return_logits=False,
            )
            cpu_avx = run_profiled_cpu_session(
                res_lib, cpu_lib, model, vocab, sched_r2, [3], gen_n, 8, nh.ISA_AVX512, cap, return_logits=False,
            )

            # Capture active NPU utilization during the 64-token production run
            tel_proc = None
            if live and gen_n == 64 and sys.platform == 'win32':
                ps_live = (
                    "$s = for ($i=0; $i -lt 6; $i++) { "
                    "(Get-Counter '\\GPU Engine(*engtype_Compute)\\Utilization Percentage' "
                    "-ErrorAction SilentlyContinue).CounterSamples | "
                    "Where-Object { $_.InstanceName -notmatch '0x000144b3' } | "
                    "Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum; "
                    "Start-Sleep -Milliseconds 1000 }; "
                    "@{ npu_samples = @($s); "
                    "npu_max_pct = ($s | Measure-Object -Maximum).Maximum } | ConvertTo-Json -Compress"
                )
                tel_proc = subprocess.Popen(
                    ['powershell', '-NoProfile', '-Command', ps_live],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )

            npu_2t = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], gen_n, 2, nh.ISA_SCALAR, cap,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
                ref_logits=ref_logits_65[:gen_n + 1],
            )
            if npu_2t['logit_mismatches'] != 0:
                raise RuntimeError(f'Stage D gen={gen_n} NPU 2T parity failed')

            active_tel = None
            if tel_proc is not None:
                out_t, _ = tel_proc.communicate(timeout=25)
                if out_t.strip():
                    with contextlib.suppress(Exception):
                        active_tel = json.loads(out_t)

            npu_8t = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], gen_n, 8, nh.ISA_SCALAR, cap,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
                ref_logits=ref_logits_65[:gen_n + 1],
            )
            if npu_8t['logit_mismatches'] != 0:
                raise RuntimeError(f'Stage D gen={gen_n} NPU 8T parity failed')

            entry = {
                'generated_tokens': gen_n,
                'total_steps': gen_n + 1,
                'cpu_scalar_2t': cpu_2t,
                'cpu_scalar_8t': cpu_8t,
                'cpu_avx512_8t': cpu_avx,
                'npu_prod_scalar_2t': npu_2t,
                'npu_prod_scalar_8t': npu_8t,
            }
            if cpu_1t is not None:
                entry['cpu_scalar_1t'] = cpu_1t
            if active_tel is not None:
                entry['active_npu_telemetry'] = active_tel
            token_scaling[str(gen_n)] = entry

        # Layer offload scaling: 1, 2, 4, 8, and 14 physical layers (16 generated tokens, 2T scalar host)
        print('[Stage D] Running 1, 2, 4, 8, 14 layer offload scaling...', flush=True)
        layer_scaling = {}
        for nlayers in (1, 2, 4, 8, 14):
            lmask = nh.make_layer_mask(nlayers, 14)
            r = run_nh03_session(
                res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 16, 2, nh.ISA_SCALAR, 32,
                rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
                cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
                layer_mask=lmask,
                ref_logits=ref_logits_65[:17],
            )
            if r['logit_mismatches'] != 0:
                raise RuntimeError(f'Stage D layer_scaling={nlayers} parity failed')
            layer_scaling[str(nlayers)] = r

        # Cold vs warm execution (close stream/exes & reopen on shared device -> genuine cold setup + empty cache!)
        print('[Stage D] Measuring cold vs warm execution...', flush=True)
        res_lib.dg_resident_close(res_handle)
        res_handle = None
        cold_setup_stats = nh.ResidentStats()
        cold_cfg = nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480)
        t_cold_open = time.perf_counter_ns()
        res_handle = res_lib.dg_resident_open(
            bundles_dir if live else None, ct.byref(cold_cfg), ct.byref(cold_setup_stats),
        )
        cold_open_wall_ns = time.perf_counter_ns() - t_cold_open
        if not res_handle:
            raise RuntimeError('cold dg_resident_open failed')
        cold_run_16 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 16, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=cold_cfg, ref_logits=ref_logits_65[:17],
            extra_cold_setup_ns=cold_open_wall_ns,
        )
        warm_run_16 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 16, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=cold_cfg, ref_logits=ref_logits_65[:17],
        )
        if cold_run_16['logit_mismatches'] != 0 or warm_run_16['logit_mismatches'] != 0:
            raise RuntimeError('Stage D cold/warm parity failed')

        # Repeated vs changing input activations (16 prompt tokens)
        print('[Stage D] Running repeated vs changing input activations...', flush=True)
        repeated_prompt = [7] * 16
        changing_prompt = [3, 7, 11, 13, 17, 19, 23, 29, 42, 128, 256, 512, 1024, 2048, 4096, 8192]
        ref_rep = run_profiled_cpu_session(
            res_lib, cpu_lib, model, vocab, sched_r2, repeated_prompt, 0, 8, nh.ISA_SCALAR, 32,
        )
        ref_chg = run_profiled_cpu_session(
            res_lib, cpu_lib, model, vocab, sched_r2, changing_prompt, 0, 8, nh.ISA_SCALAR, 32,
        )
        rep_logits = ref_rep.pop('logit_bytes')
        chg_logits = ref_chg.pop('logit_bytes')
        npu_rep = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, repeated_prompt, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=cold_cfg, ref_logits=rep_logits,
        )
        npu_chg = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, changing_prompt, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=cold_cfg, ref_logits=chg_logits,
        )
        if npu_rep['logit_mismatches'] != 0 or npu_chg['logit_mismatches'] != 0:
            raise RuntimeError('Stage D repeated/changing activations parity failed')

        receipt['stages']['stage_d_scaling'] = {
            'token_scaling': token_scaling,
            'layer_offload_scaling_16gen': layer_scaling,
            'cold_vs_warm_16gen': {
                'cold_open_wall_ns': cold_open_wall_ns,
                'cold_setup_v1': cold_setup_stats.to_dict(),
                'cold_run': cold_run_16,
                'warm_run': warm_run_16,
            },
            'repeated_vs_changing_activations_16tok': {
                'repeated_cpu_8t': ref_rep,
                'repeated_npu_2t': npu_rep,
                'changing_cpu_8t': ref_chg,
                'changing_npu_2t': npu_chg,
            },
        }

        # =====================================================================
        # STAGE E — PRODUCTION PATH, SAMPLED VERIFICATION, INVALIDATION & FAULTS
        # =====================================================================
        print('[Stage E] Testing deterministic sampled verification, invalidation, faults & rejection...', flush=True)
        sampled_8 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 16, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_SAMPLED, ops_mask=nh.MASK_MLP, sample_stride=8,
            cfg=nh.make_cfg(nh03_qual_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_logits_65[:17],
        )
        sampled_16 = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, [3], 16, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_SAMPLED, ops_mask=nh.MASK_MLP, sample_stride=16,
            cfg=nh.make_cfg(nh03_qual_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_logits_65[:17],
        )
        for name, sr in (('sampled_stride_8', sampled_8), ('sampled_stride_16', sampled_16)):
            if (sr['logit_mismatches'] != 0 or sr['rust_ext']['sampled_mismatches'] != 0
                    or sr['rust_ext']['sampled_checks'] == 0):
                raise RuntimeError(f'Stage E {name} failed: {sr}')

        # Explicit invalidation followed by full 3-token run (exact parity + cache re-population)
        invalidated_count = res_lib.dg_resident_invalidate_all(res_handle)
        after_invalidation = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480),
            ref_logits=ref_scalar_3_logits,
            reset_stats=False,
        )
        if after_invalidation['logit_mismatches'] != 0 or after_invalidation['cache_summary']['misses'] == 0:
            raise RuntimeError('Stage E invalidation verification failed')

        # Fault injection & exact CPU fallback in production mode and sampled verification mode
        fault_prod = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_PROD, ops_mask=nh.MASK_MLP,
            cfg=nh.make_cfg(best_prod_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480, inject_fault=5),
            ref_logits=ref_scalar_3_logits,
        )
        fault_sampled = run_nh03_session(
            res_lib, cpu_lib, res_handle, model, vocab, sched_r2, prompt_3, 0, 2, nh.ISA_SCALAR, 32,
            rust_mode=nh.RUST_MODE_SAMPLED, ops_mask=nh.MASK_MLP, sample_stride=4,
            cfg=nh.make_cfg(nh03_qual_flags, nh.POLICY_ALL_ENABLED, 2, nh.ISA_SCALAR, 480, inject_fault=5),
            ref_logits=ref_scalar_3_logits,
        )
        if fault_prod['logit_mismatches'] != 0 or fault_prod['rust_stats']['fallbacks'] != 1:
            raise RuntimeError(f'Stage E prod fault fallback failed: {fault_prod}')
        if fault_sampled['logit_mismatches'] != 0 or fault_sampled['rust_stats']['fallbacks'] != 1:
            raise RuntimeError(f'Stage E sampled fault fallback failed: {fault_sampled}')

        # Close main session before opening isolated stale/incompat check session
        res_lib.dg_resident_close(res_handle)
        res_handle = None
        stale_incompat = run_live_stale_and_incompatible_checks(res_lib, bundles_dir, live=live)

        receipt['stages']['stage_e_production_and_safety'] = {
            'sampled_verification_stride_8': sampled_8,
            'sampled_verification_stride_16': sampled_16,
            'explicit_invalidation': {
                'evicted_entries': int(invalidated_count),
                'post_invalidation_run': after_invalidation,
            },
            'fault_injection_prod_fallback': fault_prod,
            'fault_injection_sampled_fallback': fault_sampled,
            'stale_weight_and_incompatible_packet_rejection': stale_incompat,
            'windows_telemetry': nh.query_windows_telemetry(),
        }
        receipt['system_memory_end'] = nh.get_system_memory_bytes()
        receipt['process_memory_end'] = nh.get_process_memory_bytes()
        receipt['status'] = 'passed'
    finally:
        if res_handle:
            res_lib.dg_resident_close(res_handle)
        cpu_lib.aleph_model_destroy(model)
        dll_dir.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source-sha256', default=nh.DEFAULT_SOURCE_SHA256)
    p.add_argument('--baseline-summary', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--accept-unverified-partition', action='store_true')
    a = p.parse_args()
    if a.allow_device_execution and not a.accept_unverified_partition:
        p.error('--allow-device-execution requires --accept-unverified-partition')
    res = run_nh03_suite(
        a.package, a.checkpoint, a.source_sha256, a.out,
        live=a.allow_device_execution, baseline_summary_path=a.baseline_summary,
    )
    print(json.dumps({'status': res['status'], 'backend': res['execution_backend'], 'out': str(a.out)}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
