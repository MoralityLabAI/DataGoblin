"""Offline structural audit of a hosted XDNA compiler receipt directory or ZIP."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

TARGET_COLS = {'npu1': 4, 'npu2': 8, 'npu2_4col': 4}
DESIGN_CORES = {'tile64': 1, 'session256': 5}
REQUIRED_SECTIONS = ('AIE_PARTITION', 'MEM_TOPOLOGY', 'EMBEDDED_METADATA')
ARTIFACTS = ('design.mlir', 'design.xclbin', 'design.insts.bin')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_one(read, names, label):
    prefix = f'{label}/'
    receipt = json.loads(read(prefix + 'compile.json'))
    target, design = receipt['target'], receipt['design']
    require(label == f'{target}-{design}', 'label mismatch')
    require(receipt['stage'] == 'compile' and receipt['status'] == 'passed', 'compile failed')
    cols = TARGET_COLS[target]
    resources = receipt['target_resources']
    require(resources['name'] == target and resources['cols'] == cols, 'target mismatch')
    require(not receipt['host']['xdna_devices'], 'expected compiler-only host receipt')
    require(set(receipt['artifacts']) == set(ARTIFACTS), 'artifact manifest mismatch')
    artifacts = {}
    for name in ARTIFACTS:
        data = read(prefix + name)
        require(bool(data) and sha(data) == receipt['artifacts'][name], f'hash mismatch: {name}')
        if name == 'design.xclbin':
            require(data.startswith(b'xclbin2\0'), 'XCLBIN magic mismatch')
        if name == 'design.insts.bin':
            require(len(data) % 4 == 0, 'unaligned instruction stream')
        artifacts[name] = {'bytes': len(data), 'sha256': sha(data)}
    info = read(prefix + 'xclbin-info.txt').decode()
    require(all(section in info for section in REQUIRED_SECTIONS), 'missing container section')
    prj = prefix + 'design.prj/'
    partition = json.loads(read(prj + 'partition_main.json'))['aie_partition']['partition']
    require(partition['column_width'] == cols, 'partition width mismatch')
    ir = read(prj + 'input_with_addresses.mlir').decode()
    require(f'aie.device({target})' in ir, 'physical IR target mismatch')
    coords = {name: (int(c), int(r)) for name, c, r in re.findall(
        r'(%[\w.]+)\s*=\s*aie\.tile\((\d+),\s*(\d+)\)', ir)}
    cores = [coords[name] for name in re.findall(r'aie\.core\((%[\w.]+)\)', ir)]
    require(len(cores) == DESIGN_CORES[design] and len(set(cores)) == len(cores), 'core count mismatch')
    require(all(0 <= c < cols and 2 <= r < resources['rows'] for c, r in cores), 'core outside array')
    elfs = [n for n in names if n.startswith(prj + 'elfs_main_core_') and n.endswith('.elf')]
    expected_elfs = {f'{prj}elfs_main_core_{c}_{r}/elfs_main_core_{c}_{r}.elf' for c, r in cores}
    require(set(elfs) == expected_elfs, 'ELF placement mismatch')
    require(all(read(n).startswith(b'\x7fELF') for n in elfs), 'ELF magic mismatch')
    return {'target': target, 'design': design, 'partition_columns': cols,
            'core_coordinates': sorted(cores), 'placed_columns': sorted({c for c, _ in coords.values()}),
            'artifacts': artifacts, 'sources': receipt['sources'], 'toolchain_id': receipt['toolchain_id']}


def audit(read, names, targets):
    labels = {f'{target}-{design}' for target in targets for design in DESIGN_CORES}
    found = {name.split('/')[0] for name in names if name.endswith('/compile.json')}
    require(found == labels, f'build set mismatch: {sorted(found)} != {sorted(labels)}')
    return {'status': 'passed', 'scope': 'offline structure and recorded hashes; no silicon execution',
            'builds': [audit_one(read, names, label) for label in sorted(labels)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--targets', nargs='+', choices=TARGET_COLS, required=True)
    parser.add_argument('--sha256', help='expected ZIP digest from trusted release metadata')
    args = parser.parse_args(argv)
    try:
        if args.input.is_dir():
            require(not args.sha256, 'ZIP hash applies only to archive input')
            names = {p.relative_to(args.input).as_posix() for p in args.input.rglob('*') if p.is_file()}
            receipt = audit(lambda n: (args.input / n).read_bytes(), names, args.targets)
        else:
            digest = sha(args.input.read_bytes())
            require(not args.sha256 or digest == args.sha256, 'archive hash mismatch')
            with zipfile.ZipFile(args.input) as archive:
                require(archive.testzip() is None, 'ZIP CRC mismatch')
                prefix = 'xdna-receipts/'
                paths = [n[len(prefix):] for n in archive.namelist() if n.startswith(prefix)]
                require(len(paths) == len(set(paths)), 'duplicate ZIP entry')
                receipt = audit(lambda n: archive.read(prefix + n), set(paths), args.targets)
            receipt['archive_sha256'] = digest
        print(json.dumps(receipt, indent=2))
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}))
        return 1


if __name__ == '__main__':
    sys.exit(main())
