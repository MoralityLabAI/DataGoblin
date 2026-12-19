"""Windows-only, read-only PnP preflight and bounded native HRX smoke."""
import argparse
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import bringup
from hrx_qualify import cases

RELEASE_SHA = '39a42eb606a0a3e00bf6762261e7bd5d2eac986ab48b7e49581cf1b40a4f164f'
TOOLCHAIN = ('mlir-aie=1.4.5;llvm-aie=22.0.0.2026102001+4f5df13d;'
             'hrx=86ca39d361d3b24bebfd2f699131fabb8fa47fc4;libhrx=6867cba;unfolded')
HERE = Path(__file__).resolve().parent
TARGETS = ('npu2_4col', 'npu2')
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


def inspect():
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise RuntimeError('run with native Windows x64 Python, outside WSL')
    p = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', PNP_QUERY],
                       capture_output=True, text=True, timeout=20, check=True)
    return {'platform': platform.platform(), 'devices': json.loads(p.stdout),
            'firmware': 'unavailable from this probe', 'partition_columns': 'unverified'}


def gate(host):
    devs = host['devices']
    if not isinstance(devs, list) or len(devs) != 1:
        raise RuntimeError('expected one present Strix Point PCI 1022:17F0 NPU')
    dev = devs[0]
    if (dev.get('vendor'), dev.get('device'), dev.get('status')) != ('1022', '17F0', 'OK'):
        raise RuntimeError('NPU identity or Windows device status failed')
    if not dev.get('driver_version'):
        raise RuntimeError('NPU driver version unavailable')
    return dev


def prepare_runtime(archive, runner, root):
    if bringup.sha(archive) != RELEASE_SHA:
        raise ValueError('pinned Windows HRX release hash mismatch')
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            p = Path(entry.filename)
            if p.is_absolute() or '..' in p.parts or p.drive:
                raise ValueError('unexpected archive path')
        z.extractall(root)
    dlls = [p for p in root.rglob('*.dll') if p.name.lower() == 'hrx.dll']
    if len(dlls) != 1:
        raise ValueError('expected one hrx.dll in pinned release')
    exe = dlls[0].parent / 'hrx-native.exe'
    if exe.exists():
        raise ValueError('unexpected executable in release')
    shutil.copyfile(runner, exe)
    return exe, dlls[0]


def run_smoke(args, receipt):
    bundle = HERE / 'bundles' / f'{args.target}-{args.design}'
    runner = HERE / 'hrx-native.exe'
    archive = HERE / 'hrx-release.zip'
    manifest = json.loads((HERE / 'package.json').read_text())
    if manifest.get('runner_sha256') != bringup.sha(runner):
        raise ValueError('Windows host binary hash mismatch')
    receipt['artifacts'] = bringup.verify_bundle(bundle, args.design, args.target, TOOLCHAIN)
    bringup.verify_runtime_abi(bundle, False)
    receipt['runner_sha256'] = bringup.sha(runner)
    receipt['runtime_archive_sha256'] = RELEASE_SHA
    if args.allow_device_execution:
        receipt['host'] = inspect()
        receipt['device'] = gate(receipt['host'])
        if not args.accept_unverified_partition:
            raise ValueError('partition width unverified: explicit acknowledgement required')
    fixtures = list(cases(args.design))
    # One nontrivial multi-round fixture first, full suite only by explicit request.
    selected = fixtures if args.all_cases else [next(f for f in fixtures if f[0] in ('3-1', '3'))]
    with tempfile.TemporaryDirectory(prefix='dg-hrx-win-') as tmp:
        exe, dll = prepare_runtime(archive, runner, Path(tmp))
        receipt['runtime_dll_sha256'] = bringup.sha(dll)
        env = os.environ.copy()
        env['HRX_GPU_DRIVER'] = 'amdxdna'
        env['PATH'] = str(dll.parent) + os.pathsep + env.get('PATH', '')
        for label, w, p, e in selected:
            folder = args.out / label
            folder.mkdir()
            files = [folder / name for name in ('weights.bin', 'input.bin', 'expected.bin')]
            files[0].write_bytes(struct.pack(f'<{len(w)}b', *w))
            files[1].write_bytes(struct.pack(f'<{len(p)}i', *p))
            files[2].write_bytes(struct.pack(f'<{len(e)}i', *e))
            mode = '--allow-device-execution' if args.allow_device_execution else '--check'
            cmd = [str(exe), mode, args.design, str(bundle / 'design.xclbin'),
                   str(bundle / 'design.insts.bin'), *map(str, files), '1']
            with (folder / 'stdout.txt').open('w') as stdout, (folder / 'stderr.txt').open('w') as stderr:
                subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, timeout=60, check=True)
            result = json.loads((folder / 'stdout.txt').read_text())
            backend = 'libhrx_requested' if args.allow_device_execution else 'offline_packet_check'
            if result.get('status') != 'passed' or result.get('backend') != backend:
                raise ValueError('unexpected native result')
            receipt['cases'].append({'label': label, 'result': result})
            (args.out / 'native.json').write_text(json.dumps(receipt, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--inspect', action='store_true')
    modes.add_argument('--offline-check', action='store_true')
    modes.add_argument('--allow-device-execution', action='store_true')
    p.add_argument('--target', choices=TARGETS)
    p.add_argument('--design', choices=bringup.DESIGNS)
    p.add_argument('--out', type=Path)
    p.add_argument('--accept-unverified-partition', action='store_true')
    p.add_argument('--all-cases', action='store_true')
    a = p.parse_args()
    if a.inspect:
        print(json.dumps(inspect(), indent=2))
        return 0
    if not (a.target and a.design and a.out):
        p.error('qualification requires --target --design --out')
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    receipt = {'status': 'started', 'design': a.design, 'target': a.target, 'cases': [],
               'device_execution_requested': a.allow_device_execution}
    path = a.out / 'native.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        run_smoke(a, receipt)
        receipt['status'] = 'passed'
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


if __name__ == '__main__':
    sys.exit(main())
