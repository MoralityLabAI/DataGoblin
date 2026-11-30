"""Bounded shadow and full exact-verified projection ABI."""
import ctypes as ct
import math
import sys

from projection_bridge import project_packed


class Request(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        'abi_version', 'struct_bytes', 'physical', 'visit', 'position', 'op', 'first_row',
        'rows', 'cols', 'k_pad', 'full_rows', 'fused', 'split_active',
    )] + [(name, ct.c_void_p) for name in ('weights', 'scales', 'qx', 'sx', 'bx')]


CALLBACK = ct.CFUNCTYPE(ct.c_int32, ct.POINTER(Request), ct.POINTER(ct.c_float), ct.c_size_t)
MAX_FULL_ROWS = 32768
MAX_PACKED_BYTES = 32 * 1024 * 1024
STATUS = {0: 'passed', 1: 'selector_not_reached', 2: 'committed_exact', -1: 'unarmed_or_wrong_session',
          -2: 'unsupported_projection', -3: 'callback_error', -4: 'bitwise_mismatch', -5: 'callback_active'}


def decode_request(req, count, *, full=False):
    limit = MAX_FULL_ROWS if full else 32
    if (sys.byteorder != 'little' or req.abi_version != int(full) or req.struct_bytes != ct.sizeof(Request)
            or not 1 <= req.rows <= limit or count != req.rows or not 1 <= req.cols <= 16384
            or req.k_pad != (req.cols+63)//64*64 or req.first_row % 16
            or req.first_row+req.rows > req.full_rows or req.op not in (1, 2)
            or req.fused not in (0, 1) or req.split_active not in (0, 1) or req.split_active > req.fused
            or not all((req.weights, req.scales, req.qx, req.sx, req.bx))):
        raise ValueError('invalid native shadow ABI or geometry')
    groups = req.k_pad//64
    padded = (req.rows+15)//16*16
    if full and (req.first_row != 0 or req.rows != req.full_rows
                 or padded*req.k_pad//2 + padded*groups*2 > MAX_PACKED_BYTES):
        raise ValueError('full projection identity or byte cap violated')
    w = ct.string_at(req.weights, padded*req.k_pad//2)
    d = ct.string_at(req.scales, padded*groups*2)
    q = list((ct.c_int8*req.k_pad).from_address(req.qx))
    s = list((ct.c_float*groups).from_address(req.sx))
    b = list((ct.c_float*groups).from_address(req.bx))
    return w, d, q, s, b


def make_callback(run, host_lib, rounds, receipt, *, full=False):
    """Copy bounded input slices synchronously; no pointer retained after the call."""
    @CALLBACK
    def callback(req_ptr, out, count):
        try:
            if not req_ptr or not out:
                raise ValueError('null callback pointer')
            req = req_ptr.contents
            w, d, q, s, b = decode_request(req, count, full=full)
            values, calls = project_packed(run, host_lib, w, d, q, s, b, rows=req.rows,
                                            cols=req.cols, rounds=rounds, fused=bool(req.fused))
            if len(values) != count or any(not math.isfinite(v) for v in values):
                raise ValueError('invalid candidate')
            for j, value in enumerate(values):
                out[j] = value
            receipt.update(physical=req.physical, visit=req.visit, position=req.position,
                           op=req.op, first_row=req.first_row, rows=req.rows, cols=req.cols,
                           fused=bool(req.fused), split_active=bool(req.split_active), calls=calls)
            return 0
        except BaseException as exc:
            # ctypes otherwise discards exceptions at the C boundary.
            receipt['error'] = type(exc).__name__
            return -1

    return callback


def bind(lib, *, full=False):
    arm = lib.dg_npu_verified_arm if full else lib.dg_npu_shadow_arm
    arm.argtypes = [ct.c_void_p, *([ct.c_uint32]*5), CALLBACK]
    arm.restype = ct.c_int32
    finish = lib.dg_npu_shadow_finish
    finish.argtypes = [ct.c_void_p]
    finish.restype = ct.c_int32
    return arm, finish


def probe(lib, session, selector, callback, advance, *, full=False):
    """Run one caller-owned advance. Always disarm; do not report a failed probe as success."""
    if len(selector) != 5 or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in selector):
        raise ValueError('invalid selector')
    arm, finish = bind(lib, full=full)
    rc = arm(session, *selector, callback)
    if rc:
        raise RuntimeError(f'arm failed: {rc}')
    try:
        result = advance()
    finally:
        status = finish(session)
    return result, {'status': STATUS.get(status, 'unknown'), 'status_code': status}
