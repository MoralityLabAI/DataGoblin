"""Exercise synchronous shadow callbacks in a synthetic native repeated-block session."""
import argparse
import ctypes
import json
import os
import random
from pathlib import Path

from shadow_bridge import CALLBACK, make_callback, probe
from stream_q4p16 import cpu_stream_runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-lib', type=Path, required=True)
    p.add_argument('--host-lib', type=Path, required=True)
    p.add_argument('--op', choices=('gate_up', 'down'), required=True)
    p.add_argument('--isa', choices=('scalar', 'avx512'), required=True)
    a = p.parse_args()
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

        def tokens(case=None):
            session = session_create(model, 1, 8, schedule, 4, 0, 0, 0)
            if not session:
                raise RuntimeError('native session creation failed')
            other = None
            output = []
            receipt = {}
            try:
                for pos, token in enumerate((3, 7)):
                    logits = (f*vocab)()
                    ids = (ctypes.c_int64*1)(token)

                    def step(ids=ids, logits=logits):
                        advance(pool, model, session, ids, 1, logits, isa, 0, 0, 0, 0)

                    if pos != 1 or case is None:
                        step()
                    else:
                        op = 1 if a.op == 'gate_up' else 2
                        selector = (0, 99 if case == 'miss' else 2, 1, op,
                                    65536 if case == 'unsupported' else 32)

                        @CALLBACK
                        def incomplete(_req, _out, _count):
                            return 0

                        def failed(_w, _x):
                            raise RuntimeError('injected backend failure')

                        run = failed if case == 'backend_error' else cpu_stream_runner(a.host_lib, 8)
                        cb = incomplete if case == 'incomplete' else make_callback(run, a.host_lib, 8, receipt)
                        if case == 'wrong_session':
                            other = session_create(model, 1, 8, schedule, 4, 0, 0, 0)
                            if not other:
                                raise RuntimeError('second session creation failed')
                        _, status = probe(lib, other or session, selector, cb, step)
                        receipt.update(status)
                    output.append(bytes(logits))
                return output, receipt
            finally:
                if other:
                    session_free(other)
                session_free(session)

        baseline, _ = tokens()
        expected = {'pass': 0, 'miss': 1, 'wrong_session': 1, 'unsupported': -2,
                    'backend_error': -3, 'incomplete': -4}
        for case, code in expected.items():
            result, receipt = tokens(case)
            if result != baseline or receipt['status_code'] != code:
                raise AssertionError((case, receipt))
            if case == 'pass' and (receipt['physical'], receipt['visit'], receipt['position'], receipt['rows']) != (
                    0, 2, 1, 32):
                raise AssertionError('wrong selected projection')
            print(json.dumps({**receipt, 'case': case, 'requested_isa': a.isa, 'projection': a.op,
                              'synthetic_model': True, 'unchanged_logit_bytes': 2*vocab*4}))
    finally:
        model_free(model)
        pool_free(pool)


if __name__ == '__main__':
    main()
