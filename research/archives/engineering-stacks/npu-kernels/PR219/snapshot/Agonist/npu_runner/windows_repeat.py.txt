"""Measure repeated native Windows HRX dispatch with exact synthetic Q4 parity."""
import argparse
import json
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from projection_bridge import verify_stream_bundle
from q4p16 import DOTS, WEIGHT_BYTES, K, sha
from stream_q4p16 import ROUNDS, WORKERS, cpu_stream_runner
from windows_stream import HERE, TARGET, gate, package_files, prepare_runtime

IDS = (0, 0, 0, 1, 1, 0)


def fixture_files(folder, rounds, cpu):
    rng = random.Random(71208)
    slots = WORKERS * rounds
    weights = [rng.randbytes(slots * WEIGHT_BYTES) for _ in range(2)]
    xs = [[rng.randrange(-127, 128) for _ in range(K)] for _ in range(5)]
    for i, w in enumerate(weights):
        (folder / f'w{i}.bin').write_bytes(w)
    for i, x in enumerate(xs):
        (folder / f'x{i}.bin').write_bytes(struct.pack(f'<{K}b', *x))
    times = []
    for i, weight_id in enumerate(IDS):
        start = time.perf_counter_ns()
        expected = cpu(weights[weight_id], xs[0 if i == 5 else i])
        times.append(time.perf_counter_ns() - start)
        if len(expected) != slots * DOTS:
            raise ValueError('CPU oracle length mismatch')
        (folder / f'y{i}.bin').write_bytes(struct.pack(f'<{len(expected)}i', *expected))
    return times


def validate(rows, rounds, live):
    if not rows:
        raise ValueError('empty native receipt')
    summary = rows[-1]
    expected = 'libhrx_requested' if live else 'offline_packet_check'
    if summary.get('status') != 'passed' or summary.get('backend') != expected or summary.get('cases') != 6:
        raise ValueError('native summary mismatch')
    if not live:
        if len(rows) != 1:
            raise ValueError('unexpected offline dispatch receipt')
        return {}
    if len(rows) != 7 or summary.get('weight_reloads') != 3:
        raise ValueError('incomplete repeated dispatch')
    if summary.get('logical_group_dots') != WORKERS * rounds * DOTS * 6:
        raise ValueError('dot count mismatch')
    if type(summary.get('setup_ns')) is not int or summary['setup_ns'] < 0:
        raise ValueError('invalid setup timing')
    for i, row in enumerate(rows[:-1]):
        if (row.get('case') != i or row.get('weight_id') != IDS[i]
                or row.get('weight_reload') is not (i in (0, 3, 5)) or row.get('bitwise_mismatches') != 0):
            raise ValueError('case identity or parity mismatch')
        stages = ('prepare_ns', 'dispatch_wait_ns', 'readback_ns', 'verify_ns')
        if any(type(row.get(k)) is not int or row[k] < 0 for k in stages):
            raise ValueError('invalid timing')
        if row.get('total_ns') != sum(row[k] for k in stages):
            raise ValueError('timing accounting mismatch')
    reused = [r for r in rows[:-1] if not r['weight_reload']]
    return {'first_dispatch_ns': rows[0]['dispatch_wait_ns'],
            'warm_same_weight_dispatch_median_ns': statistics.median(r['dispatch_wait_ns'] for r in reused),
            'warm_same_weight_total_median_ns': statistics.median(r['total_ns'] for r in reused),
            'warm_weight_change_total_median_ns': statistics.median(rows[i]['total_ns'] for i in (3, 5)),
            'bitwise_mismatches': 0, 'logical_group_dots': summary['logical_group_dots']}


def run(a, receipt):
    manifest = package_files()
    repeat = HERE / 'dg-win-repeat.exe'
    if sha(repeat) != manifest['files']['dg-win-repeat.exe']:
        raise ValueError('repeat executable hash mismatch')
    bundle = HERE / 'bundles' / f'{TARGET}-stream-{a.rounds}'
    receipt['artifacts'] = verify_stream_bundle(bundle, TARGET, a.rounds)
    if receipt['artifacts'] != manifest['bundles'][bundle.name]:
        raise ValueError('package graph mismatch')
    receipt['repeat_sha256'] = sha(repeat)
    if a.allow_device_execution:
        receipt['host'] = gate()
    with tempfile.TemporaryDirectory(prefix='dg-repeat-') as tmp:
        root = Path(tmp)
        original = prepare_runtime(root)
        exe = original.parent / repeat.name
        if exe.exists():
            raise ValueError('unexpected repeat executable')
        shutil.copyfile(repeat, exe)
        fixtures = root / 'fixtures'
        fixtures.mkdir()
        cpu = cpu_stream_runner(HERE / 'dg-q4-host.dll', a.rounds)
        receipt['cpu_oracle_ns'] = fixture_files(fixtures, a.rounds, cpu)
        env = os.environ.copy()
        env['HRX_GPU_DRIVER'] = 'amdxdna'
        env['PATH'] = str(exe.parent) + os.pathsep + env.get('PATH', '')
        mode = '--allow-device-execution' if a.allow_device_execution else '--check'
        cmd = [str(exe), mode, str(a.rounds), str(bundle / 'design.xclbin'),
               str(bundle / 'design.insts.bin'), str(fixtures)]
        start = time.perf_counter_ns()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
        receipt['process_wall_ns'] = time.perf_counter_ns() - start
        receipt['returncode'] = proc.returncode
        receipt['native'] = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        if proc.returncode:
            receipt['stderr'] = proc.stderr[-2000:]
            raise RuntimeError('native repeat failed; do not retry automatically')
        receipt.update(validate(receipt['native'], a.rounds, a.allow_device_execution))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rounds', choices=ROUNDS, type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--offline-check', action='store_true')
    modes.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--accept-unverified-partition', action='store_true')
    a = p.parse_args()
    if a.allow_device_execution and not a.accept_unverified_partition:
        p.error('explicit partition acknowledgement required')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    receipt = {'status': 'started', 'rounds': a.rounds, 'target': TARGET,
               'device_execution_requested': a.allow_device_execution}
    with a.out.open('x') as f:
        json.dump(receipt, f, indent=2)
    try:
        run(a, receipt)
        receipt['status'] = 'passed'
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    a.out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


if __name__ == '__main__':
    sys.exit(main())
