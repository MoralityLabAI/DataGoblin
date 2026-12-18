"""Native packed projection callback; only bounded metadata crosses Python."""
import ctypes as ct
import time

from shadow_bridge import CALLBACK, Request


def make_native_callback(runner, library, rounds, calls, receipt, *, live):
    if rounds not in (8, 32, 280) or not 1 <= calls <= 5:
        raise ValueError('invalid native projection schedule')
    lib = ct.CDLL(str(library.resolve()))
    fn = lib.dg_project_native if live else lib.dg_project_cpu
    vp, size, ip = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)
    fn.argtypes = [ct.POINTER(Request), vp, size, ct.c_uint, vp, vp, ip, size]
    fn.restype = ct.c_int

    @CALLBACK
    def callback(req_ptr, out, count):
        start = time.perf_counter_ns()
        try:
            if not req_ptr or not out:
                raise ValueError('null native request')
            req = req_ptr.contents
            if (req.abi_version != 1 or req.struct_bytes != ct.sizeof(Request) or req.first_row != 0
                    or not 1 <= req.rows <= 32768 or req.rows != req.full_rows or count != req.rows
                    or not 1 <= req.cols <= 16384 or req.k_pad != (req.cols+63)//64*64
                    or req.op not in (1, 2) or req.fused not in (0, 1) or req.split_active > req.fused
                    or not all((req.weights, req.scales, req.qx, req.sx, req.bx))):
                raise ValueError('invalid full ABI geometry')
            groups, tiles, slots = req.k_pad//64, (req.rows+15)//16, rounds*4
            if (tiles*req.k_pad*8 + tiles*groups*32 > 32*1024*1024
                    or ((tiles+slots-1)//slots)*((groups+31)//32) != calls):
                raise ValueError('full projection exceeds byte cap or call schedule')
            timings = (ct.c_int64*(calls*6))()
            ctx = dispatch = None
            if live:
                if runner.poisoned or runner.calls or runner.count != calls or runner.rounds != rounds:
                    raise RuntimeError('invalid native context')
                runner.open_context()
                ctx = runner.handle
                dispatch = ct.cast(runner.lib.dg_persist_dispatch, vp)
            rc = fn(req_ptr, out, count, rounds, ctx, dispatch, timings, len(timings))
            if rc:
                raise RuntimeError(f'native project status {rc}')
            stages = ('packet_ns', 'prepare_ns', 'dispatch_wait_ns', 'readback_ns', 'total_ns', 'reduce_ns')
            records = [dict(zip(stages, timings[j*6:(j+1)*6], strict=True)) for j in range(calls)]
            if live:
                runner.calls = calls
                runner.receipt['dispatches'].extend(records)
            receipt.update(physical=req.physical, visit=req.visit, position=req.position, op=req.op,
                           first_row=req.first_row, rows=req.rows, cols=req.cols, calls=calls,
                           fused=bool(req.fused), split_active=bool(req.split_active),
                           native_host=True, native_stages=records,
                           callback_wall_ns=time.perf_counter_ns()-start)
            return 0
        except BaseException as exc:
            if live:
                runner.poisoned = True
            receipt['error'] = type(exc).__name__
            receipt['callback_wall_ns'] = time.perf_counter_ns()-start
            return -1

    return callback
