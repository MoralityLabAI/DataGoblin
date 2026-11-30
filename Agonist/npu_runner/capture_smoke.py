"""Exercise a synthetic native repeated-block session using the capture-enabled library."""
import argparse
import ctypes
import json
import os
import random
from pathlib import Path

from replay_capture import read_capture, replay
from stream_q4p16 import cpu_stream_runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-lib', type=Path, required=True)
    p.add_argument('--host-lib', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--op', choices=('gate_up', 'down'), required=True)
    p.add_argument('--isa', choices=('scalar', 'avx512'), required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.is_absolute():
        p.error('use a fresh absolute capture directory')
    for name in list(os.environ):
        if name.startswith('DG_NPU_CAPTURE_'):
            del os.environ[name]
    lib = ctypes.CDLL(str(a.native_lib.resolve()))
    vp, i, f = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    pf = ctypes.POINTER(f)
    pi = ctypes.POINTER(i)
    pi64 = ctypes.POINTER(ctypes.c_int64)

    def bind(name, args, result=None):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
        return fn

    pool_create = bind('aleph_pool_create', [i, i], vp)
    pool_free = bind('aleph_pool_destroy', [vp])
    model_create = bind('aleph_model_create', [i]*7 + [pf, pf], vp)
    add_block = bind('aleph_model_add_dense_block', [vp, i] + [pf]*9)
    model_free = bind('aleph_model_destroy', [vp])
    session_create = bind('aleph_session_create', [vp, i, i, pi, i, i, i, i], vp)
    session_free = bind('aleph_session_destroy', [vp])
    advance = bind('aleph_session_advance', [vp, vp, vp, pi64, i, pf, i, f, i, i, i])
    rng = random.Random(416)
    width, vocab, heads, kv, ff = 64, 31, 4, 2, 96
    kd = kv*(width//heads)

    def weights(n):
        return (f*n)(*(rng.randrange(-64, 65)/1024 for _ in range(n)))

    norm = (f*width)(*([1.0]*width))
    model = model_create(width, vocab, heads, kv, 8, 3, 2, weights(vocab*width), norm)
    pool = pool_create(1, 0)
    if not model or not pool:
        raise RuntimeError('native setup failed')
    schedule = (i*4)(0, 1, 0, 1)
    isa = 1 if a.isa == 'scalar' else 3
    try:
        for _ in range(2):
            add_block(model, ff, norm, norm, weights(width*width), weights(kd*width), weights(kd*width),
                      weights(width*width), weights(ff*width), weights(ff*width), weights(width*ff))

        def tokens(capture=False):
            session = session_create(model, 1, 8, schedule, 4, 0, 0, 0)
            if not session:
                raise RuntimeError('native session creation failed')
            output = []
            try:
                for pos, token in enumerate((3, 7)):
                    logits = (f*vocab)()
                    advance(pool, model, session, (ctypes.c_int64*1)(token), 1, logits, isa, 0, 0, 0, 0)
                    if capture and pos == 0 and a.out.exists():
                        raise AssertionError('capture emitted at wrong position')
                    output.append(bytes(logits))
                return output
            finally:
                session_free(session)

        baseline = tokens()
        os.environ.update({'DG_NPU_CAPTURE_DIR': str(a.out), 'DG_NPU_CAPTURE_OP': a.op,
                           'DG_NPU_CAPTURE_PHYSICAL': '0', 'DG_NPU_CAPTURE_VISIT': '2',
                           'DG_NPU_CAPTURE_POS': '1', 'DG_NPU_CAPTURE_FIRST_ROW': '32'})
        if tokens(capture=True) != baseline:
            raise AssertionError('capture changed native logits')
        path = a.out / 'projection.bin'
        meta, *_ = read_capture(path)
        if (meta['physical'], meta['visit'], meta['position'], meta['projection'], meta['rows']) != (0, 2, 1, a.op, 32):
            raise AssertionError('wrong captured projection identity')
        receipt = replay(path, cpu_stream_runner(a.host_lib, 8), a.host_lib, 8)
        if receipt['status'] != 'passed':
            raise AssertionError(receipt)
        print(json.dumps({**receipt, 'synthetic_model': True, 'unchanged_logit_bytes': 2*vocab*4,
                          'requested_isa': a.isa}))
    finally:
        model_free(model)
        pool_free(pool)


if __name__ == '__main__':
    main()
