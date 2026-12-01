"""Install the persistent multi-op resident NPU overlay into a disposable Rust crate."""
import argparse
import hashlib
from pathlib import Path

PINNED = {
    'model.rs': '2632b6d74aa91c12d12e383e5582045752e7e80e',
    'lib.rs': 'd5a1133e22d60c28e9eb419d30f220be868c18da',
    'kernels.rs': 'f2b1c78283a42759ce6a28d16a7693db1b4dca34',
}


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f'source anchor must occur exactly once: {old[:80]!r}')
    return text.replace(old, new, 1)


def install(crate: Path) -> None:
    src = crate / 'src'
    files = {name: (src / name).read_bytes() for name in PINNED}
    if any(blob_sha(data) != PINNED[name] for name, data in files.items()):
        raise ValueError('wrong CPU runner source revision; no files modified')

    res_out = src / 'resident_projection.rs'
    if res_out.exists():
        raise ValueError('resident overlay already exists')

    model = files['model.rs'].decode()

    # Hook session_advance entry and per-visit block loop.
    anchor = '    forced_core_visits: i32,\n) {\n    let b = session.batch;'
    model = once(model, anchor, anchor + '\n    let dg_res_session = session as *const NativeSession as usize;')

    anchor = ('        run_block_with_cap(\n            pool,\n            model,\n            phys,\n'
              '            &mut session.caches[cache_idx],\n            vmask,')
    model = once(
        model,
        anchor,
        '        let dg_res_visit = crate::resident_projection::enter(\n'
        '            dg_res_session, phys, visit, start_pos, b == 1 && seq_t == 1);\n' + anchor,
    )
    model = once(
        model,
        '        );\n        executed += 1;\n\n        if check_halt {',
        '        );\n        drop(dg_res_visit);\n        executed += 1;\n\n        if check_halt {',
    )

    # Replace the 4 dense projections in run_block_with_cap with resident_projection::forward_or_verify.
    replacements = [
        (
            '    blk.qkv.forward(\n        pool,\n        &sc.norm[..rows * d],\n        rows,\n'
            '        &mut sc.qkv[..rows * qkv_stride],\n        &mut sc.mid,\n        &mut sc.lin,\n'
            '        isa,\n        caps,\n    );',
            '    crate::resident_projection::forward_or_verify(\n'
            '        3, &blk.qkv, pool, &sc.norm[..rows * d], rows,\n'
            '        &mut sc.qkv[..rows * qkv_stride], &mut sc.mid, &mut sc.lin, isa, caps,\n    );',
        ),
        (
            '    blk.o.forward(\n        pool,\n        &sc.attn_out[..rows * d],\n        rows,\n'
            '        &mut sc.proj[..rows * d],\n        &mut sc.mid,\n        &mut sc.lin,\n'
            '        isa,\n        caps,\n    );',
            '    crate::resident_projection::forward_or_verify(\n'
            '        4, &blk.o, pool, &sc.attn_out[..rows * d], rows,\n'
            '        &mut sc.proj[..rows * d], &mut sc.mid, &mut sc.lin, isa, caps,\n    );',
        ),
        (
            '    blk.gate_up.forward(\n        pool,\n        &sc.norm[..rows * d],\n        rows,\n'
            '        &mut sc.gu[..rows * 2 * blk.ff_dim],\n        &mut sc.mid,\n        &mut sc.lin,\n'
            '        isa,\n        caps,\n    );',
            '    crate::resident_projection::forward_or_verify(\n'
            '        1, &blk.gate_up, pool, &sc.norm[..rows * d], rows,\n'
            '        &mut sc.gu[..rows * 2 * blk.ff_dim], &mut sc.mid, &mut sc.lin, isa, caps,\n    );',
        ),
        (
            '    silu_mul_fused(pool, &sc.gu[..rows * 2 * blk.ff_dim], '
            '&mut sc.silu[..rows * blk.ff_dim], rows, blk.ff_dim);',
            '    let dg_t_silu = std::time::Instant::now();\n'
            '    silu_mul_fused(pool, &sc.gu[..rows * 2 * blk.ff_dim], '
            '&mut sc.silu[..rows * blk.ff_dim], rows, blk.ff_dim);\n'
            '    crate::resident_projection::record_silu_ns(dg_t_silu.elapsed().as_nanos() as u64);',
        ),
        (
            '    blk.down.forward(\n        pool,\n        &sc.silu[..rows * blk.ff_dim],\n        rows,\n'
            '        &mut sc.proj[..rows * d],\n        &mut sc.mid,\n        &mut sc.lin,\n'
            '        isa,\n        caps,\n    );',
            '    crate::resident_projection::forward_or_verify(\n'
            '        2, &blk.down, pool, &sc.silu[..rows * blk.ff_dim], rows,\n'
            '        &mut sc.proj[..rows * d], &mut sc.mid, &mut sc.lin, isa, caps,\n    );',
        ),
        (
            '    sc.lin.q4_split_active = false;\n'
            '    residual_add_inplace(&mut sc.x[..rows * d], &sc.proj[..rows * d]);',
            '    sc.lin.q4_split_active = false;\n'
            '    let dg_t_res = std::time::Instant::now();\n'
            '    residual_add_inplace(&mut sc.x[..rows * d], &sc.proj[..rows * d]);\n'
            '    crate::resident_projection::record_ffn_residual_ns(dg_t_res.elapsed().as_nanos() as u64);',
        ),
    ]
    for old, new in replacements:
        model = once(model, old, new)

    lib = once(files['lib.rs'].decode(), 'mod kernels;\n', 'mod kernels;\nmod resident_projection;\n')
    overlay = Path(__file__).with_name('resident_projection.rs').read_bytes()

    res_out.write_bytes(overlay)
    (src / 'model.rs').write_bytes(model.encode())
    (src / 'lib.rs').write_bytes(lib.encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--disposable-crate', type=Path, required=True)
    p.add_argument('--allow-modify-scratch', action='store_true', required=True)
    a = p.parse_args()
    install(a.disposable_crate)
    print('Installed persistent multi-op resident overlay in disposable crate.')


if __name__ == '__main__':
    main()
