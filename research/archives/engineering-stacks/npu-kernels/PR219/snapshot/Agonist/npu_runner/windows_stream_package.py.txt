"""Package the precompiled unfolded four-column stream graphs and Windows host tools."""
import argparse
import json
import shutil
from pathlib import Path

from projection_bridge import ARTIFACTS, SOURCES, verify_stream_bundle
from q4p16 import sha
from windows_stream import DLL_SHA, HERE, RELEASE_SHA, ROUNDS, TARGET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compiled', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--host', type=Path, required=True)
    p.add_argument('--cpu-runner', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if sha(a.runtime) != RELEASE_SHA:
        raise ValueError('wrong runtime archive')
    a.out.mkdir(parents=True, exist_ok=False)
    files = (*SOURCES, 'projection_bridge.py', 'replay_capture.py', 'windows_stream.py',
             'capture_packed.py', 'WINDOWS_STREAM.md')
    for name in files:
        shutil.copyfile(HERE / name, a.out / name)
    manifest = {'source_commit': '7a5884f155176f2ea8a51c2c046e013ca18fe7a8',
                'compiler_artifact': 15352929747, 'compiler_run': 46369354708,
                'cpu_source_commit': 'cbaf5ea83b5c0b156bcb5b1cd53b65763ff2c382',
                'runtime_dll_sha256': DLL_SHA, 'files': {}, 'bundles': {}}
    for src, name in ((a.runtime, 'hrx-release.zip'), (a.host / 'dg-win-stream.exe', 'dg-win-stream.exe'),
                      (a.host / 'dg-q4-host.dll', 'dg-q4-host.dll'), (a.cpu_runner, 'aleph_cpu_kernels.dll')):
        shutil.copyfile(src, a.out / name)
        manifest['files'][name] = sha(a.out / name)
    for rounds in ROUNDS:
        label = f'{TARGET}-stream-{rounds}'
        candidates = [f.parent for f in a.compiled.rglob('compile.json') if f.parent.name == label
                      and json.loads(f.read_text()).get('ddr_addr_folded') is False]
        if len(candidates) != 1:
            raise ValueError(f'missing or ambiguous unfolded bundle: {label}')
        folder = candidates[0]
        manifest['bundles'][label] = verify_stream_bundle(folder, TARGET, rounds)
        dst = a.out / 'bundles' / label
        dst.mkdir(parents=True)
        for name in ('compile.json', *ARTIFACTS):
            shutil.copyfile(folder / name, dst / name)
    (a.out / 'package.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
