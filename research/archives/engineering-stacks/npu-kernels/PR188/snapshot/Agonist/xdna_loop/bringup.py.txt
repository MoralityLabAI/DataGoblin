"""Offline inspection, explicit-target lowering, and opt-in artifact qualification."""
import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = {'npu1': 'NPU1', 'npu2': 'NPU2', 'npu2_4col': 'NPU2Col4'}
DESIGNS = {
    'tile64': ('iron_tile64.py', 'tile64.cc'),
    'session256': ('iron_session256.py', 'row256.cc', 'session256.cc', 'session256.h'),
}
ARTIFACTS = ('design.mlir', 'design.xclbin', 'design.insts.bin')


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(design):
    return {name: sha(HERE / name) for name in (*DESIGNS[design], 'bringup.py')}


def devices(root=Path('/sys/class/accel')):
    found = []
    for node in sorted(root.glob('accel[0-9]*')):
        dev = node / 'device'
        if (dev / 'driver').resolve().name != 'amdxdna':
            continue
        fields = {'node': node.name, 'pci': dev.resolve().name}
        for name in ('vendor', 'device', 'revision'):
            try:
                fields[name] = (dev / name).read_text().strip()
            except OSError:
                fields[name] = None
        found.append(fields)
    return found


def inspect_host():
    return {'kernel': platform.release(), 'machine': platform.machine(),
            'python': platform.python_version(), 'aie_available': importlib.util.find_spec('aie') is not None,
            'tools_on_path': {n: shutil.which(n) for n in ('aiecc', 'xrt-smi', 'xclbinutil')},
            'xdna_devices': devices()}


def module(design):
    if design == 'tile64':
        import iron_tile64
        return iron_tile64
    import iron_session256
    return iron_session256


def verify_bundle(folder, design, target, toolchain_id):
    receipt = json.loads((folder / 'compile.json').read_text())
    for key, value in {'stage': 'compile', 'status': 'passed', 'design': design, 'target': target,
                       'toolchain_id': toolchain_id, 'sources': source_hashes(design)}.items():
        if receipt.get(key) != value:
            raise ValueError(f'compile receipt mismatch: {key}')
    actual = {name: sha(folder / name) for name in ARTIFACTS}
    if actual != receipt.get('artifacts'):
        raise ValueError('compiled artifact hash mismatch')
    return actual


def verify_runtime_abi(folder, folded):
    receipt = json.loads((folder / 'compile.json').read_text())
    if receipt.get('ddr_addr_folded') is not folded:
        raise ValueError('DDR address patch ABI mismatch or missing compiler evidence')


def compile_stage(args, receipt):
    import aie.iron as iron
    from aie.iron import device
    from aie.utils import npu_runtime_folds_ddr_addr_offset

    receipt['ddr_addr_folded'] = npu_runtime_folds_ddr_addr_offset()
    target = getattr(device, TARGETS[args.target])()
    with iron.set_current_device(target):
        receipt['target_resources'] = {'name': target.name, 'cols': target.cols, 'rows': target.rows,
                                       'core_memory_bytes': target.core_memory_bytes,
                                       'core_dma_in': target.core_dma_channels_in,
                                       'core_dma_out': target.core_dma_channels_out}
        graph = module(args.design).design()
        (args.out / 'design.mlir').write_text(str(graph.as_mlir()))
        if args.stage == 'compile':
            graph.compile(xclbin_path=str(args.out / 'design.xclbin'),
                          inst_path=str(args.out / 'design.insts.bin'))
    names = ARTIFACTS if args.stage == 'compile' else ('design.mlir',)
    for name in names:
        if not (args.out / name).stat().st_size:
            raise ValueError(f'empty artifact: {name}')
    receipt['artifacts'] = {name: sha(args.out / name) for name in names}


def run_stage(args, receipt):
    receipt['artifacts'] = verify_bundle(args.out, args.design, args.target, args.toolchain_id)
    if len(receipt['host']['xdna_devices']) != 1:
        raise RuntimeError('expected exactly one Linux amdxdna device')
    import aie.iron as iron
    import numpy as np
    from aie.utils import NPUKernel, npu_runtime_folds_ddr_addr_offset

    verify_runtime_abi(args.out, npu_runtime_folds_ddr_addr_offset())
    actual = iron.get_current_device()
    if actual is None or actual.name != args.target:
        raise RuntimeError('detected target differs from compiled target')
    receipt['detected_target'] = actual.name
    m = module(args.design)
    size = m.WORDS if args.design == 'tile64' else m.BATCH
    kernel = NPUKernel(str(args.out / 'design.xclbin'), str(args.out / 'design.insts.bin'))

    def run(w, x):
        weights = iron.tensor(w, dtype=np.int8, device='npu')
        inputs = iron.tensor(x, dtype=np.int32, device='npu')
        output = iron.zeros(size, dtype=np.int32, device='npu')
        kernel(weights, inputs, output)
        return output.numpy().tolist()

    receipt['qualification'] = m.suite(run, 1) if args.design == 'tile64' else m.suite(run)
    receipt['execution_evidence'] = (
        'NPUKernel returned with CPU-oracle parity; independent runtime trace still required'
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('inspect', 'emit', 'compile', 'run'))
    parser.add_argument('--design', choices=DESIGNS)
    parser.add_argument('--target', choices=TARGETS)
    parser.add_argument('--toolchain-id')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--allow-device-execution', action='store_true')
    args = parser.parse_args(argv)
    if args.stage == 'inspect':
        print(json.dumps(inspect_host(), indent=2))
        return 0
    if not (args.design and args.target and args.toolchain_id and args.out):
        parser.error('stage requires --design, --target, --toolchain-id and --out')
    if args.stage == 'run' and not args.allow_device_execution:
        parser.error('run requires --allow-device-execution')
    if args.stage != 'run':
        args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / f'{args.stage}.json'
    if path.exists():
        parser.error('receipt already exists; preserve it and use a new directory')
    receipt = {'stage': args.stage, 'status': 'started', 'design': args.design, 'target': args.target,
               'toolchain_id': args.toolchain_id, 'sources': source_hashes(args.design), 'host': inspect_host()}
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        if args.stage == 'run':
            run_stage(args, receipt)
        else:
            compile_stage(args, receipt)
        receipt['status'] = 'passed'
    except Exception as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
