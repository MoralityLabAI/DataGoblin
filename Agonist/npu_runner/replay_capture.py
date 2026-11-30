"""Replay a local, bounded projection capture; never send weights to a service."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

from projection_bridge import hrx_runner, project_packed
from stream_q4p16 import cpu_stream_runner

MAGIC = b'DGNPUC01'
HEADER = struct.Struct('<8s11I')
MAX_BYTES = 1024 * 1024


def read_capture(path):
    with path.open('rb') as f:
        data = f.read(MAX_BYTES + 1)
    if not HEADER.size <= len(data) <= MAX_BYTES:
        raise ValueError('capture outside bounded size')
    magic, physical, visit, pos, op, first, rows, cols, kp, fused, full_rows, split = HEADER.unpack_from(data)
    if (magic != MAGIC or op not in (1, 2) or not 1 <= rows <= 32 or not 1 <= cols <= 16384
            or kp != ((cols+63)//64)*64 or first % 16 or first+rows > full_rows
            or fused not in (0, 1) or split not in (0, 1) or split > fused):
        raise ValueError('capture header invalid')
    groups = kp//64
    padded_rows = ((rows+15)//16)*16
    sizes = (padded_rows*kp//2, padded_rows*groups*2, kp, groups*4, groups*4, rows*4)
    if HEADER.size + sum(sizes) != len(data):
        raise ValueError('capture payload length mismatch')
    parts = []
    cursor = HEADER.size
    for size in sizes:
        parts.append(data[cursor:cursor+size])
        cursor += size
    w, d, q, s, b, e = parts
    meta = {'physical': physical, 'visit': visit, 'position': pos, 'projection': ('gate_up' if op == 1 else 'down'),
            'first_row': first, 'rows': rows, 'cols': cols, 'fused': bool(fused), 'full_rows': full_rows,
            'split_active': bool(split), 'capture_sha256': hashlib.sha256(data).hexdigest()}
    return meta, w, d, list(struct.unpack(f'<{kp}b', q)), list(struct.unpack(f'<{groups}f', s)), \
        list(struct.unpack(f'<{groups}f', b)), e


def replay(path, run, lib, rounds):
    meta, w, d, q, s, b, expected = read_capture(path)
    got, calls = project_packed(run, lib, w, d, q, s, b, rows=meta['rows'], cols=meta['cols'],
                                rounds=rounds, fused=meta['fused'])
    actual = struct.pack(f"<{meta['rows']}f", *got)
    mismatches = sum(a != b for a, b in zip(struct.iter_unpack('<I', actual),
                                            struct.iter_unpack('<I', expected), strict=True))
    return {**meta, 'calls': calls, 'bitwise_mismatches': mismatches,
            'status': 'passed' if not mismatches else 'failed'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    p.add_argument('--host-lib', type=Path, required=True)
    p.add_argument('--rounds', type=int, choices=(8, 32, 280), default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu', action='store_true')
    mode.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--bundle', type=Path)
    p.add_argument('--target', choices=('npu1', 'npu2', 'npu2_4col'))
    a = p.parse_args()
    # Validate capture before creating any runtime context.
    read_capture(a.capture)
    if a.cpu:
        run = cpu_stream_runner(a.host_lib, a.rounds)
    else:
        if not a.bundle or not a.target:
            p.error('device mode requires --bundle and --target')
        run = hrx_runner(a.bundle, a.target, a.rounds, allow_device_execution=True)
    result = replay(a.capture, run, a.host_lib, a.rounds)
    result['backend'] = 'cpu' if a.cpu else 'hrx_requested'
    print(json.dumps(result, indent=2))
    return int(result['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
