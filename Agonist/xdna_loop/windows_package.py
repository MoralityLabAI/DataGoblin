"""Assemble an offline Windows operator bundle from pinned upstream and CI artifacts."""
import argparse
import json
import shutil
from pathlib import Path

import bringup
import windows_qualify as win


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compiled', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if bringup.sha(a.release) != win.RELEASE_SHA:
        raise ValueError('Windows release hash mismatch')
    a.out.mkdir(parents=True, exist_ok=False)
    files = {'bringup.py', 'hrx_qualify.py', 'windows_qualify.py'}
    for names in bringup.DESIGNS.values():
        files.update(names)
    for name in files:
        shutil.copyfile(win.HERE / name, a.out / name)
    shutil.copyfile(a.runner, a.out / 'hrx-native.exe')
    shutil.copyfile(a.release, a.out / 'hrx-release.zip')
    manifest = {'runner_sha256': bringup.sha(a.runner), 'release_sha256': win.RELEASE_SHA,
                'compiled_source_commit': '133e9945e4156323d15786dd902efd30ca09d311',
                'compiler_run': 46348903972, 'compiler_artifact': 15345875764, 'bundles': {}}
    for target in win.TARGETS:
        for design in bringup.DESIGNS:
            label = f'{target}-{design}'
            matches = [f.parent for f in a.compiled.rglob('compile.json') if f.parent.name == label]
            if len(matches) != 1:
                raise ValueError(f'missing or ambiguous {label}')
            folder = matches[0]
            manifest['bundles'][label] = bringup.verify_bundle(folder, design, target, win.TOOLCHAIN)
            bringup.verify_runtime_abi(folder, False)
            dst = a.out / 'bundles' / label
            dst.mkdir(parents=True)
            for name in ('compile.json', *bringup.ARTIFACTS):
                shutil.copyfile(folder / name, dst / name)
    (a.out / 'package.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
