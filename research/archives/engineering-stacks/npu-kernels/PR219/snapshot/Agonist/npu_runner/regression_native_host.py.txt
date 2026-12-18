"""Frozen NPU-RESIDENT-01 regression fixture for commit 0355ce04 (artifact 15478130333)."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FROZEN_COMMIT = '0355ce045e53084410699eb095b4effb6315a52c'
FROZEN_RUN_ID = 46627977687
FROZEN_ARTIFACT_ID = 15478130333
FROZEN_SOURCE_SHA256 = '1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991'

FROZEN_FILES = {
    'hrx-release.zip': '39a42eb606a0a3e00bf6762261e7bd5d2eac986ab48b7e49581cf1b40a4f164f',
    'dg-win-stream.exe': 'ae3d1dfad9f915549f910381eeec857f637229c94366715e20fb899485faa734',
    'dg-q4-host.dll': 'cf86b20cfc99a33c59eff24f47a732a82f761c98e4b41332a223befbae67a0c3',
    'aleph_cpu_kernels.dll': '24726e078a28edd85fc1c14df8a11ccb971cdee9c4d2af3388e139de855fd3a0',
    'dg-win-repeat.exe': '16cadfd18b9f231db9f215cc585bcd0934a610c657146a7d498a785f48257319',
    'dg-win-persist.dll': '5958722eea7757e2de733836c5a4db8da573816fa8ca3732eacfd70d1db6c990',
    'aleph_cpu_shadow.dll': 'b4cd365b857c6c561212e01b797e428bef333ec8f41cf51eedfd635949b082f2',
    'dg-native-host.dll': 'fb35b30c33133591aa68a5034b06c0c39301737c1f823c333d1fabf109e7d4fa',
}

FROZEN_BUNDLES = {
    'npu2_4col-stream-8': {
        'design.mlir': '399e70d3ee809a407637c13077ef82babcd21fabfb253b5d6cef3c8684ae716f',
        'design.xclbin': '1e8ab1168f6dc8c6c4211f8504cdbbc11c24ca8f9b3cf6b2aa6309314061bdd5',
        'design.insts.bin': '2635c92b1381ced8dbe694a57f27d1a61d0140f2b17833809da4a592c6d59dae',
    },
    'npu2_4col-stream-32': {
        'design.mlir': 'd2a776df8e18b681c8c238b7af47ac195bb3565ff441e2964ff44ac2cf5d418c',
        'design.xclbin': 'ced00144e88d7cad4d5f27a50a6e80c12aa3b1fc9870458e09ca1dc99cc338fc',
        'design.insts.bin': '63f7ef30a90aff4fa0ab572370de1a5ffd2e833aa1f5e567fc3de03c18039a6e',
    },
    'npu2_4col-stream-280': {
        'design.mlir': '15a5cd6d4536323c184f788353887f9bcf3274272fb96375b4ccd4695e7663c8',
        'design.xclbin': '41f08aad27c7459b33669ae24243437fb0f3cae66468dfdfbe88aa9ce11251f7',
        'design.insts.bin': '375b23e33b8ec5d7972b47aaccc968edc0be0d42e4e6b7192bf406b180a1b059',
    },
}

EXPECTED_GEOMETRY = {
    'gate_up': {'op': 1, 'rows': 17920, 'cols': 2048, 'calls': 1, 'unchanged_logit_bytes': 589824},
    'down': {'op': 2, 'rows': 2048, 'cols': 8960, 'calls': 5, 'unchanged_logit_bytes': 589824},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_package(package_dir: Path) -> dict:
    manifest_path = package_dir / 'package.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'missing package.json in {package_dir}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name, expected_sha in FROZEN_FILES.items():
        if manifest.get('files', {}).get(name) != expected_sha:
            raise ValueError(f'manifest digest mismatch for {name}')
        target = package_dir / name
        if not target.is_file() or sha256_file(target) != expected_sha:
            raise ValueError(f'on-disk digest mismatch for {name}')
    for bundle_name, files in FROZEN_BUNDLES.items():
        if manifest.get('bundles', {}).get(bundle_name) != files:
            raise ValueError(f'manifest bundle mismatch for {bundle_name}')
        for fname, expected_sha in files.items():
            target = package_dir / 'bundles' / bundle_name / fname
            if not target.is_file() or sha256_file(target) != expected_sha:
                raise ValueError(f'on-disk bundle mismatch for {bundle_name}/{fname}')
    return manifest


def assert_full_receipt(receipt: dict, op: str, *, live: bool) -> dict:
    if receipt.get('status') != 'passed':
        raise AssertionError(f'{op} regression failed: {receipt}')
    child = receipt['child']
    expected_backend = 'hrx_requested' if live else 'cpu_stream'
    if child.get('status') != 'passed' or child.get('backend') != expected_backend:
        raise AssertionError(f'{op} child backend/status mismatch: {child}')
    if child.get('native_host') is not True:
        raise AssertionError(f'{op} expected native_host=True')
    proj = child['projection']
    exp = EXPECTED_GEOMETRY[op]
    if proj.get('status_code') != 2 or proj.get('status') != 'committed_exact':
        raise AssertionError(f'{op} did not return status 2 committed_exact: {proj}')
    for key in ('op', 'rows', 'cols', 'calls'):
        if proj.get(key) != exp[key]:
            raise AssertionError(f'{op} geometry mismatch on {key}: {proj.get(key)} != {exp[key]}')
    if child.get('unchanged_logit_bytes') != exp['unchanged_logit_bytes'] or child.get('unchanged_tokens') != 3:
        raise AssertionError(f'{op} logit parity mismatch')
    if len(proj.get('native_stages', [])) != exp['calls']:
        raise AssertionError(f'{op} native_stages length mismatch')
    if live and len(child.get('dispatches', [])) != exp['calls']:
        raise AssertionError(f'{op} live dispatch count mismatch')
    return {
        'op': op,
        'backend': expected_backend,
        'status_code': proj['status_code'],
        'unchanged_logit_bytes': child['unchanged_logit_bytes'],
        'setup_ns': child.get('setup_ns', 0),
        'callback_wall_ns': proj['callback_wall_ns'],
        'verified_session_ns': child['verified_session_ns'],
        'native_stages': proj['native_stages'],
    }


def run_regression(package_dir: Path, checkpoint: Path | None, source_sha256: str,
                   out_dir: Path, *, live: bool = False) -> dict:
    verify_frozen_package(package_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['DG_NATIVE_HOST'] = str((package_dir / 'dg-native-host.dll').resolve())
    env['DG_Q4P16_LIB'] = str((package_dir / 'dg-q4-host.dll').resolve())

    # 1. C++ native projection + fault rejection regression
    np_proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name('test_native_project.py'))],
        env=env, capture_output=True, text=True, timeout=60, check=True,
    )

    # 2. Shadow smoke across both ops & scalar/avx512
    shadow_results = []
    for op in ('gate_up', 'down'):
        for isa in ('scalar', 'avx512'):
            sp = subprocess.run(
                [sys.executable, str(Path(__file__).with_name('shadow_smoke.py')),
                 '--native-lib', str((package_dir / 'aleph_cpu_shadow.dll').resolve()),
                 '--host-lib', env['DG_Q4P16_LIB'],
                 '--native-host', env['DG_NATIVE_HOST'],
                 '--op', op, '--isa', isa, '--full'],
                env=env, capture_output=True, text=True, timeout=60, check=True,
            )
            shadow_results.append({'op': op, 'isa': isa, 'output': sp.stdout.strip()})

    summary = {
        'stage': 'NPU-RESIDENT-01',
        'frozen_commit': FROZEN_COMMIT,
        'frozen_run_id': FROZEN_RUN_ID,
        'frozen_artifact_id': FROZEN_ARTIFACT_ID,
        'package_verified': True,
        'test_native_project': np_proc.stdout.strip().splitlines()[-1],
        'shadow_smoke_count': len(shadow_results),
        'checkpoint_runs': [],
    }

    if checkpoint is not None:
        modes = [('offline', ['--offline-check'])]
        if live:
            modes.append(('live', ['--allow-device-execution', '--accept-unverified-partition']))
        for mode_name, mode_flags in modes:
            for op in ('gate_up', 'down'):
                out_file = out_dir / f'{op}-{mode_name}.json'
                if out_file.exists():
                    out_file.unlink()
                cmd = [
                    sys.executable, str((package_dir / 'windows_full.py').resolve()),
                    '--checkpoint', str(checkpoint.resolve()),
                    '--source-sha256', source_sha256,
                    '--op', op, '--out', str(out_file),
                    '--allow-local-weights', '--native-host', *mode_flags,
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f'{op} {mode_name} failed: {proc.stderr[-1000:]}')
                receipt = json.loads(out_file.read_text(encoding='utf-8'))
                summary['checkpoint_runs'].append(assert_full_receipt(receipt, op, live=(mode_name == 'live')))

    (out_dir / 'regression_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True, help='Extracted dg-windows-q4-native-host dir')
    p.add_argument('--checkpoint', type=Path, default=None)
    p.add_argument('--source-sha256', default=FROZEN_SOURCE_SHA256)
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--live', action='store_true')
    a = p.parse_args()
    if a.live and a.checkpoint is None:
        p.error('--live requires --checkpoint')
    if a.out_dir is None:
        with tempfile.TemporaryDirectory(prefix='dg-reg01-') as tmp:
            res = run_regression(a.package, a.checkpoint, a.source_sha256, Path(tmp), live=a.live)
            print(json.dumps(res, indent=2))
    else:
        res = run_regression(a.package, a.checkpoint, a.source_sha256, a.out_dir, live=a.live)
        print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
