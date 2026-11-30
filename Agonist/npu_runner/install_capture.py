"""Install a source-pinned capture overlay in a disposable checkout, never the active runner."""
import argparse
import hashlib
from pathlib import Path

PINNED = {
    'model.rs': '2632b6d74aa91c12d12e383e5582045752e7e80e',
    'lib.rs': 'd5a1133e22d60c28e9eb419d30f220be868c18da',
    'kernels.rs': 'f2b1c78283a42759ce6a28d16a7693db1b4dca34',
}


def blob_sha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('source anchor must occur exactly once')
    return text.replace(old, new, 1)


def install(crate, with_shadow=False):
    src = crate / 'src'
    files = {name: (src / name).read_bytes() for name in PINNED}
    if any(blob_sha(data) != PINNED[name] for name, data in files.items()):
        raise ValueError('wrong CPU runner source revision; no files modified')
    output = src / 'capture_projection.rs'
    shadow_output = src / 'shadow_projection.rs'
    if output.exists() or shadow_output.exists():
        raise ValueError('capture overlay already exists')
    model = files['model.rs'].decode()
    # Only the ordinary session_advance path gets visit identity. Replay/backfill,
    # evaluation and fused speculative/CCX paths remain outside this pilot.
    anchor = ('        run_block_with_cap(\n            pool,\n            model,\n            phys,\n'
              '            &mut session.caches[cache_idx],\n            vmask,')
    model = once(model, anchor, '        let dg_capture_visit = crate::capture_projection::enter(\n'
                 '            phys, visit, start_pos, b == 1 && seq_t == 1);\n' + anchor)
    model = once(model, '        );\n        executed += 1;\n\n        if check_halt {',
                 '        );\n        drop(dg_capture_visit);\n        executed += 1;\n\n        if check_halt {')
    anchor = ('    silu_mul_fused(pool, &sc.gu[..rows * 2 * blk.ff_dim], '
              '&mut sc.silu[..rows * blk.ff_dim], rows, blk.ff_dim);')
    model = once(model, anchor, '    crate::capture_projection::capture(1, &blk.gate_up, &sc.lin,\n'
                 '        &sc.gu[..rows * 2 * blk.ff_dim], rows, isa, caps);\n' + anchor)
    anchor = ('    sc.lin.q4_split_active = false;\n'
              '    residual_add_inplace(&mut sc.x[..rows * d], &sc.proj[..rows * d]);')
    model = once(model, anchor, '    crate::capture_projection::capture(2, &blk.down, &sc.lin,\n'
                 '        &sc.proj[..rows * d], rows, isa, caps);\n' + anchor)
    lib = once(files['lib.rs'].decode(), 'mod kernels;\n', 'mod kernels;\nmod capture_projection;\n')
    overlay = Path(__file__).with_name('capture_projection.rs').read_bytes()
    if with_shadow:
        anchor = '    forced_core_visits: i32,\n) {\n    let b = session.batch;'
        model = once(model, anchor, anchor + '\n    let dg_shadow_session = session as *const NativeSession as usize;')
        anchor = ('        let dg_capture_visit = crate::capture_projection::enter(\n'
                  '            phys, visit, start_pos, b == 1 && seq_t == 1);\n')
        model = once(model, anchor, anchor + '        let dg_shadow_visit = crate::shadow_projection::enter(\n'
                     '            dg_shadow_session, phys, visit, start_pos,\n'
                     '            b == 1 && seq_t == 1);\n')
        model = once(model, '        drop(dg_capture_visit);\n',
                     '        drop(dg_shadow_visit);\n        drop(dg_capture_visit);\n')
        for op, field, target in ((1, 'gate_up', 'gu[..rows * 2 * blk.ff_dim]'),
                                  (2, 'down', 'proj[..rows * d]')):
            args = f'({op}, &blk.{field}, &sc.lin,\n        &sc.{target}, rows, isa, caps);\n'
            anchor = '    crate::capture_projection::capture' + args
            observe_args = args.replace('&sc.' + target, '&mut sc.' + target)
            model = once(model, anchor, anchor + '    crate::shadow_projection::observe' + observe_args)
        lib = once(lib, 'mod capture_projection;\n', 'mod capture_projection;\nmod shadow_projection;\n')
        shadow = Path(__file__).with_name('shadow_projection.rs').read_bytes()
    # All checks above complete before any write. Use a scratch checkout only.
    output.write_bytes(overlay)
    if with_shadow:
        shadow_output.write_bytes(shadow)
    (src / 'model.rs').write_bytes(model.encode())
    (src / 'lib.rs').write_bytes(lib.encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--disposable-crate', type=Path, required=True)
    p.add_argument('--allow-modify-scratch', action='store_true', required=True)
    p.add_argument('--with-shadow', action='store_true')
    a = p.parse_args()
    install(a.disposable_crate, a.with_shadow)
    print('Installed one-shot capture overlay; build the scratch crate only.')


if __name__ == '__main__':
    main()
