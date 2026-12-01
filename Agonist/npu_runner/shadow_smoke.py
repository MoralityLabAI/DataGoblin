"""Exercise synchronous shadow callbacks in a synthetic native repeated-block session."""
import argparse
import ctypes
import json
import os
import random
from pathlib import Path

from shadow_bridge import CALLBACK, bind, make_callback, probe
from stream_q4p16 import cpu_stream_runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-lib', type=Path, required=True)
    p.add_argument('--host-lib', type=Path, required=True)
    p.add_argument('--op', choices=('gate_up', 'down'), required=True)
    p.add_argument('--isa', choices=('scalar', 'avx512'), required=True)
    p.add_argument('--full', action='store_true')
    p.add_argument('--native-host', type=Path)
    a = p.parse_args()
    if a.native_host and not a.full:
        p.error('native-host smoke requires --full')
    for name in list(os.environ):
        if name.startswith('DG_NPU_CAPTURE_'):
            del os.environ[name]
    lib = ctypes.CDLL(str(a.native_lib.resolve()))
    vp, i, f = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    pf = ctypes.POINTER(f)
    pi = ctypes.POINTER(i)
    pi64 = ctypes.POINTER(ctypes.c_int64)

    def bind_native(name, args, result=None):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
        return fn

    pool_create = bind_native('aleph_pool_create', [i, i], vp)
    pool_free = bind_native('aleph_pool_destroy', [vp])
    model_create = bind_native('aleph_model_create', [i]*7 + [pf, pf], vp)
    add_block = bind_native('aleph_model_add_dense_block', [vp, i] + [pf]*9)
    model_free = bind_native('aleph_model_destroy', [vp])
    session_create = bind_native('aleph_session_create', [vp, i, i, pi, i, i, i, i], vp)
    session_free = bind_native('aleph_session_destroy', [vp])
    advance = bind_native('aleph_session_advance', [vp, vp, vp, pi64, i, pf, i, f, i, i, i])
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
                for pos, token in enumerate((3, 7, 11)):
                    logits = (f*vocab)()
                    ids = (ctypes.c_int64*1)(token)

                    def step(ids=ids, logits=logits):
                        advance(pool, model, session, ids, 1, logits, isa, 0, 0, 0, 0)

                    if pos != 1 or case is None:
                        step()
                    else:
                        op = 1 if a.op == 'gate_up' else 2
                        first = 0 if a.full else (65536 if case == 'unsupported' else 32)
                        selector = (0, 99 if case == 'miss' else 2, 1, op, first)

                        @CALLBACK
                        def incomplete(_req, _out, _count):
                            return 0

                        def failed(_w, _x):
                            raise RuntimeError('injected backend failure')

                        run = failed if case == 'backend_error' else cpu_stream_runner(a.host_lib, 8)
                        if a.native_host and case == 'pass':
                            from native_host import make_native_callback
                            base = make_native_callback(None, a.native_host, 8, 1, receipt, live=False)
                        else:
                            base = make_callback(run, a.host_lib, 8, receipt, full=a.full)

                        @CALLBACK
                        def fault(req, out, count, case=case, base=base):
                            if case == 'partial_error':
                                out[0] = 1.0
                                return -1
                            rc = base(req, out, count)
                            if rc == 0:
                                out[count-1] = -out[count-1]
                            return rc

                        if case == 'incomplete':
                            cb = incomplete
                        elif case in ('last_mismatch', 'partial_error'):
                            cb = fault
                        else:
                            cb = base
                        if case == 'wrong_session':
                            other = session_create(model, 1, 8, schedule, 4, 0, 0, 0)
                            if not other:
                                raise RuntimeError('second session creation failed')
                        _, status = probe(lib, other or session, selector, cb, step, full=a.full)
                        receipt.update(status)
                    output.append(bytes(logits))
                return output, receipt
            finally:
                if other:
                    session_free(other)
                session_free(session)

        baseline, _ = tokens()
        expected = {'pass': 2 if a.full else 0, 'miss': 1, 'wrong_session': 1,
                    'backend_error': -3, 'incomplete': -4}
        if a.full:
            expected.update(last_mismatch=-4, partial_error=-3)
            session = session_create(model, 1, 8, schedule, 4, 0, 0, 0)
            if not session:
                raise RuntimeError('native session creation failed')
            try:
                arm, finish = bind(lib, full=True)

                @CALLBACK
                def unused(_req, _out, _count):
                    return -1

                assert arm(session, 0, 2, 1, 1, 16, unused) == -2
                assert finish(session) == -1
            finally:
                session_free(session)
        else:
            expected['unsupported'] = -2
        if a.native_host:
            expected = {'pass': 2}
        expected_rows = (2*ff if a.op == 'gate_up' else width) if a.full else 32
        for case, code in expected.items():
            result, receipt = tokens(case)
            if result != baseline or receipt['status_code'] != code:
                raise AssertionError((case, receipt))
            if case == 'pass' and (receipt['physical'], receipt['visit'], receipt['position'], receipt['rows']) != (
                    0, 2, 1, expected_rows):
                raise AssertionError('wrong selected projection')
            print(json.dumps({**receipt, 'case': case, 'requested_isa': a.isa, 'projection': a.op,
                              'synthetic_model': True, 'full': a.full, 'unchanged_logit_bytes': 3*vocab*4}))
    finally:
        model_free(model)
        pool_free(pool)


if __name__ == '__main__':
    main()
