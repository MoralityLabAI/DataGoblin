"""Capture one 32-row projection from a trusted existing native Q4P16 .alephp checkpoint."""
import argparse
import ctypes as ct
import json
import os
import re
import struct
from pathlib import Path

from replay_capture import read_capture
from windows_stream import HERE, package_files


def inspect_packed(path, source_sha):
    if not re.fullmatch('[0-9a-fA-F]{64}', source_sha):
        raise ValueError('expected externally recorded source SHA-256')
    with path.open('rb') as f:
        h = f.read(256)
    if len(h) != 256 or h[:8] != b'ALEPHP03' or struct.unpack_from('<I', h, 8)[0] != 1:
        raise ValueError('unsupported native packed header')
    if h[28:60].hex() != source_sha.lower():
        raise ValueError('source checkpoint SHA mismatch')
    width, vocab, heads, kv, context, blocks, dtype, pack = struct.unpack_from('<8I', h, 60)
    payload = struct.unpack_from('<Q', h, 96)[0]
    if path.stat().st_size != payload+256 or payload > 2*1024**3:
        raise ValueError('packed checkpoint extent outside pilot')
    if (width, vocab, heads, kv, blocks, dtype, pack) != (2048, 49152, 16, 4, 14, 3, 2):
        raise ValueError('pilot requires the existing dense Aleph1B Q4P16 cache')
    if not 2 <= context <= 4096:
        raise ValueError('unsupported context')
    return vocab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--allow-local-weights', required=True, action='store_true')
    p.add_argument('--op', choices=('gate_up', 'down'), default='gate_up')
    a = p.parse_args()
    package_files()
    vocab = inspect_packed(a.checkpoint, a.source_sha256)
    out = a.out.resolve()
    if out.exists():
        p.error('capture directory must be fresh and private')
    lib = ct.CDLL(str(HERE / 'aleph_cpu_kernels.dll'))
    vp, i, f = ct.c_void_p, ct.c_int32, ct.c_float
    pf, pi, pi64 = ct.POINTER(f), ct.POINTER(i), ct.POINTER(ct.c_int64)

    def bind(name, args, result=None):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
        return fn

    load = bind('aleph_model_load_packed', [ct.c_char_p, ct.c_char_p, i], vp)
    free = bind('aleph_model_destroy', [vp])
    pool_create = bind('aleph_pool_create', [i, i], vp)
    pool_free = bind('aleph_pool_destroy', [vp])
    session_create = bind('aleph_session_create', [vp, i, i, pi, i, i, i, i], vp)
    session_free = bind('aleph_session_destroy', [vp])
    advance = bind('aleph_session_advance', [vp, vp, vp, pi64, i, pf, i, f, i, i, i])
    model = load(str(a.checkpoint.resolve()).encode('utf-8'), a.source_sha256.lower().encode(), 1)
    if not model:
        raise RuntimeError('trusted packed cache failed native verification')
    pool = None
    session = None
    try:
        pool = pool_create(2, 0)
        if not pool:
            raise RuntimeError('pool creation failed')
        schedule = (i*24)(0, *range(1, 11), *range(1, 11), 11, 12, 13)
        session = session_create(model, 1, 2, schedule, 24, 0, 0, 0)
        if not session:
            raise RuntimeError('session creation failed')
        for name in list(os.environ):
            if name.startswith('DG_NPU_CAPTURE_'):
                del os.environ[name]
        os.environ.update({'DG_NPU_CAPTURE_DIR': str(out), 'DG_NPU_CAPTURE_OP': a.op,
                           'DG_NPU_CAPTURE_PHYSICAL': '1', 'DG_NPU_CAPTURE_VISIT': '11',
                           'DG_NPU_CAPTURE_POS': '1', 'DG_NPU_CAPTURE_FIRST_ROW': '0'})
        logits = (f*vocab)()
        for token in (3, 7):
            advance(pool, model, session, (ct.c_int64*1)(token), 1, logits, 1, 0, 0, 0, 0)
        meta, *_ = read_capture(out / 'projection.bin')
        if (meta['physical'], meta['visit'], meta['position'], meta['projection']) != (1, 11, 1, a.op):
            raise RuntimeError('wrong capture identity')
        print(json.dumps({**meta, 'source_sha256': a.source_sha256.lower(),
                          'status': 'passed', 'scope': 'local native capture; keep payload private'}))
    finally:
        if session:
            session_free(session)
        if pool:
            pool_free(pool)
        free(model)


if __name__ == '__main__':
    main()
