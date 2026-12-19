"""Prepare independent integer fixtures and gate the standalone HRX host executable."""
import argparse
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import bringup


def cases(design):
    m = bringup.module(design)
    n = m.N
    rng = random.Random(62211)
    matrices = [
        [0] * (n*n),
        [-128 if i//n == i % n else 0 for i in range(n*n)],
        [-128] * (n*n),
        [rng.randrange(-128, 128) for _ in range(n*n)],
    ]
    policies = [(1, 1, 0), (4, 4, 0), (2, 8, 8), (1, 0, 0)]
    for k, w in enumerate(matrices):
        state = [-32768] * n if k == 2 else [rng.randrange(-32768, 32768) for _ in range(n)]
        if design == 'tile64':
            for j, policy in enumerate(policies):
                packet = m.packet(state, *policy)
                yield f'{k}-{j}', w, packet, m.oracle(w, packet)
        else:
            packet = []
            for policy in policies:
                packet.extend([*state, *policy, *([0] * (m.WORDS - n - 3))])
            yield str(k), m.pack(w), packet, m.oracle(w, packet)


def device_gate(target):
    devices = bringup.devices()
    if len(devices) != 1 or devices[0]['vendor'] != '0x1022':
        raise RuntimeError('expected exactly one AMD amdxdna accelerator')
    dev = devices[0]
    permitted = {'0x1502'} if target == 'npu1' else {'0x17f0', '0x17f1', '0x1640', '0x1641'}
    if dev['device'] not in permitted:
        raise RuntimeError('device generation does not match target')
    return dev


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--design', choices=bringup.DESIGNS, required=True)
    parser.add_argument('--target', choices=bringup.TARGETS, required=True)
    parser.add_argument('--toolchain-id', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, choices=range(1, 6), default=1)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--offline-check', action='store_true')
    modes.add_argument('--allow-device-execution', action='store_true')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {'status': 'started', 'target': args.target, 'design': args.design,
               'device_execution_requested': args.allow_device_execution, 'cases': []}
    path = args.out / 'native.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        receipt['artifacts'] = bringup.verify_bundle(args.bundle, args.design, args.target, args.toolchain_id)
        bringup.verify_runtime_abi(args.bundle, False)
        receipt['runner_sha256'] = bringup.sha(args.runner)
        receipt['host'] = bringup.inspect_host()
        if args.allow_device_execution:
            receipt['device'] = device_gate(args.target)
        mode = '--offline-check' if args.offline_check else '--allow-device-execution'
        if mode == '--offline-check':
            mode = '--check'
        for label, w, p, e in cases(args.design):
            folder = args.out / label
            folder.mkdir()
            files = [folder / name for name in ('weights.bin', 'input.bin', 'expected.bin')]
            files[0].write_bytes(struct.pack(f'<{len(w)}b', *w))
            files[1].write_bytes(struct.pack(f'<{len(p)}i', *p))
            files[2].write_bytes(struct.pack(f'<{len(e)}i', *e))
            command = [str(args.runner.resolve()), mode, args.design,
                       str(args.bundle / 'design.xclbin'), str(args.bundle / 'design.insts.bin'),
                       *map(str, files), str(args.repeats)]
            with (folder / 'stdout.txt').open('w') as stdout, (folder / 'stderr.txt').open('w') as stderr:
                subprocess.run(command, stdout=stdout, stderr=stderr, timeout=60, check=True)
            result = json.loads((folder / 'stdout.txt').read_text())
            expected_backend = 'offline_packet_check' if args.offline_check else 'libhrx_requested'
            if result.get('status') != 'passed' or result.get('backend') != expected_backend:
                raise ValueError('unexpected native result')
            receipt['cases'].append({'label': label, 'result': result,
                                     'fixture_sha256': {f.name: bringup.sha(f) for f in files}})
            path.write_text(json.dumps(receipt, indent=2) + '\n')
        receipt['status'] = 'passed'
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
