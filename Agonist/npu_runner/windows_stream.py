"""Windows-native raw-dot smoke and bounded local checkpoint replay."""
import argparse
import json
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from projection_bridge import verify_stream_bundle
from q4p16 import DOTS, WEIGHT_BYTES, K, sha
from replay_capture import read_capture, replay
from stream_q4p16 import ROUNDS, WORKERS, cpu_stream_runner

HERE = Path(__file__).resolve().parent
RELEASE_SHA = '39a42eb606a0a3e00bf6762261e7bd5d2eac986ab48b7e49581cf1b40a4f164f'
DLL_SHA = '7544da9b9d9401913809d49a6e0a329dc074f49805c665036ecc312a67187ef5'
TARGET = 'npu2_4col'
PNP_QUERY = r"""
$ErrorActionPreference = 'Stop'
$rows = @(Get-PnpDevice -PresentOnly | Where-Object {
    $_.InstanceId -match '^PCI\\VEN_1022&DEV_17F0(?:&|\\)'
} | ForEach-Object {
    $version = (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName 'DEVPKEY_Device_DriverVersion').Data
    [PSCustomObject]@{name=$_.FriendlyName;status=$_.Status;driver_version=[string]$version;vendor='1022';device='17F0'}
})
ConvertTo-Json -InputObject $rows -Compress
"""


def gate():
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise RuntimeError('native Windows x64 Python required')
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', PNP_QUERY],
                            capture_output=True, text=True, timeout=20, check=True)
    devs = json.loads(result.stdout)
    if not isinstance(devs, list) or len(devs) != 1:
        raise RuntimeError('expected exactly one present Strix Point accelerator')
    dev = devs[0]
    if (dev.get('vendor'), dev.get('device'), dev.get('status')) != ('1022', '17F0', 'OK'):
        raise RuntimeError('device identity or status failed')
    if not dev.get('driver_version'):
        raise RuntimeError('driver version unavailable')
    return {'device': dev, 'platform': platform.platform(), 'partition_columns': 'unverified'}


def package_files():
    manifest = json.loads((HERE / 'package.json').read_text())
    expected = {'dg-win-stream.exe', 'dg-q4-host.dll', 'hrx-release.zip', 'aleph_cpu_kernels.dll'}
    if not expected.issubset(manifest['files']):
        raise ValueError('incomplete package manifest')
    for name in expected:
        if sha(HERE / name) != manifest['files'][name]:
            raise ValueError(f'package hash mismatch: {name}')
    if sha(HERE / 'hrx-release.zip') != RELEASE_SHA:
        raise ValueError('wrong Windows HRX release')
    return manifest


def prepare_runtime(root):
    with zipfile.ZipFile(HERE / 'hrx-release.zip') as archive:
        for entry in archive.infolist():
            path = Path(entry.filename)
            if path.is_absolute() or path.drive or '..' in path.parts:
                raise ValueError('unexpected release archive path')
        archive.extractall(root)
    dlls = [p for p in root.rglob('*.dll') if p.name.lower() == 'hrx.dll']
    if len(dlls) != 1 or sha(dlls[0]) != DLL_SHA:
        raise ValueError('wrong runtime DLL')
    exe = dlls[0].parent / 'dg-win-stream.exe'
    if exe.exists():
        raise ValueError('unexpected executable in runtime archive')
    shutil.copyfile(HERE / 'dg-win-stream.exe', exe)
    return exe


class StreamRunner:
    """Fresh host process per packet; no persistent device-context claim."""
    def __init__(self, rounds, temp, receipt, live):
        if rounds not in ROUNDS:
            raise ValueError('unsupported rounds')
        self.rounds = rounds
        self.bundle = HERE / 'bundles' / f'{TARGET}-stream-{rounds}'
        receipt['artifacts'] = verify_stream_bundle(self.bundle, TARGET, rounds)
        manifest = package_files()
        if manifest['bundles'][self.bundle.name] != receipt['artifacts']:
            raise ValueError('package and compiler receipts differ')
        receipt['package_files'] = manifest['files']
        self.exe = prepare_runtime(temp)
        self.temp = temp
        self.receipt = receipt
        self.live = live
        self.poisoned = False
        self.calls = 0
        self.env = os.environ.copy()
        self.env['HRX_GPU_DRIVER'] = 'amdxdna'
        self.env['PATH'] = str(self.exe.parent) + os.pathsep + self.env.get('PATH', '')

    def __call__(self, w, x):
        if self.poisoned:
            raise RuntimeError('runner poisoned; stop and inspect')
        try:
            slots = WORKERS*self.rounds
            if len(w) != slots*WEIGHT_BYTES or len(x) != K or any(not -128 <= v <= 127 for v in x):
                raise ValueError('packet geometry invalid')
            self.calls += 1
            with tempfile.TemporaryDirectory(prefix='packet-', dir=self.temp) as folder:
                root = Path(folder)
                wp, xp, yp = (root / n for n in ('weights.bin', 'activation.bin', 'dots.bin'))
                wp.write_bytes(w)
                xp.write_bytes(struct.pack(f'<{K}b', *x))
                mode = '--allow-device-execution' if self.live else '--check'
                cmd = [str(self.exe), mode, str(self.rounds), str(self.bundle / 'design.xclbin'),
                       str(self.bundle / 'design.insts.bin'), str(wp), str(xp), str(yp)]
                p = subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=60, check=False)
                row = {'call': self.calls, 'returncode': p.returncode}
                self.receipt['dispatches'].append(row)
                if p.returncode:
                    row['stderr'] = p.stderr[-2000:]
                    raise RuntimeError(f'native stream returned {p.returncode}')
                result = json.loads(p.stdout)
                row.update(result)
                backend = 'libhrx_requested' if self.live else 'offline_packet_check'
                if result.get('status') != 'passed' or result.get('backend') != backend:
                    raise RuntimeError('native stream result mismatch')
                if not self.live:
                    if yp.exists():
                        raise ValueError('offline executable wrote output')
                    return None
                data = yp.read_bytes()
                if len(data) != slots*DOTS*4 or result.get('output_bytes') != len(data):
                    raise ValueError('output length mismatch')
                return list(struct.unpack(f'<{slots*DOTS}i', data))
        except BaseException:
            self.poisoned = True
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rounds', choices=ROUNDS, type=int, default=8)
    p.add_argument('--capture', type=Path)
    p.add_argument('--out', type=Path, required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--offline-check', action='store_true')
    modes.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--accept-unverified-partition', action='store_true')
    a = p.parse_args()
    if a.allow_device_execution and not a.accept_unverified_partition:
        p.error('explicit acceptance of unverified partition width required')
    if a.capture and a.rounds != 8:
        p.error('bounded checkpoint capture uses 8-round graph')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        p.error('use a fresh receipt file')
    receipt = {'status': 'started', 'target': TARGET, 'rounds': a.rounds,
               'device_execution_requested': a.allow_device_execution, 'dispatches': []}
    a.out.write_text(json.dumps(receipt, indent=2)+'\n')
    try:
        if a.allow_device_execution:
            receipt['host'] = gate()
        if a.capture:
            read_capture(a.capture)
        with tempfile.TemporaryDirectory(prefix='dg-win-q4-') as tmp:
            run = StreamRunner(a.rounds, Path(tmp), receipt, a.allow_device_execution)
            cpu = cpu_stream_runner(HERE / 'dg-q4-host.dll', a.rounds)
            if a.capture:
                reference = replay(a.capture, cpu, HERE / 'dg-q4-host.dll', a.rounds)
                receipt['cpu_capture_reference'] = reference
                if reference['status'] != 'passed':
                    raise ValueError('local CPU capture mismatch')
                if a.allow_device_execution:
                    candidate = replay(a.capture, run, HERE / 'dg-q4-host.dll', a.rounds)
                    receipt['capture_candidate'] = candidate
                    if candidate['status'] != 'passed':
                        raise ValueError('capture replay parity failed')
            else:
                rng = random.Random(71207)
                w = rng.randbytes(WORKERS*a.rounds*WEIGHT_BYTES)
                x = [rng.randrange(-127, 128) for _ in range(K)]
                expected = cpu(w, x)
                actual = run(w, x)
                if a.allow_device_execution:
                    mismatch = sum(u != v for u, v in zip(actual, expected, strict=True))
                    receipt.update(group_dots=len(expected), bitwise_mismatches=mismatch)
                    if mismatch:
                        raise ValueError('raw group-dot parity failed')
            receipt['status'] = 'passed'
            receipt['scope'] = 'live HRX parity requested' if a.allow_device_execution else 'offline only'
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    a.out.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


if __name__ == '__main__':
    sys.exit(main())
