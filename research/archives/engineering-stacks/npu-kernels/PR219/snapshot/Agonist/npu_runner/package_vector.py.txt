"""Replace only device kernel artifacts in a copy of the qualified Windows package."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from projection_bridge import ARTIFACTS, SOURCES
from q4p16 import sha

HERE = Path(__file__).resolve().parent
BASE_ARTIFACT = 15462811649
ROUNDS = (8, 32, 280)


def check_bundle(folder, rounds, sources):
    receipt = json.loads((folder / 'compile.json').read_text())
    expected = {'status': 'passed', 'target': 'npu2_4col', 'rounds': rounds,
                'workers': 4, 'ddr_addr_folded': False, 'sources': sources}
    if any(receipt.get(k) != v for k, v in expected.items()) or receipt['ddr_addr_folded'] is not False:
        raise ValueError('compiler receipt mismatch')
    actual = {name: sha(folder / name) for name in ARTIFACTS}
    if actual != receipt.get('artifacts'):
        raise ValueError('artifact hash mismatch')
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scalar', type=Path, required=True)
    p.add_argument('--compiled', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    old = json.loads((a.scalar / 'package.json').read_text())
    for name, digest in old['files'].items():
        if sha(a.scalar / name) != digest:
            raise ValueError(f'original binary hash mismatch: {name}')
    if old.get('kernel_variant'):
        raise ValueError('expected original scalar package')
    sources = {name: sha(a.scalar / name) for name in SOURCES}
    for name in SOURCES:
        if sources[name] != sha(HERE / name):
            raise ValueError('original source mismatch')
    vector = HERE / 'q4p16_dot_vector.cc'
    new_sources = {**sources, 'q4p16_dot.cc': sha(vector)}
    new_bundles = {}
    for rounds in ROUNDS:
        label = f'npu2_4col-stream-{rounds}'
        if check_bundle(a.scalar / 'bundles' / label, rounds, sources) != old['bundles'][label]:
            raise ValueError('original bundle mismatch')
        new_bundles[label] = check_bundle(a.compiled / label, rounds, new_sources)
    shutil.copytree(a.scalar, a.out)
    shutil.copyfile(vector, a.out / 'q4p16_dot.cc')
    for label in new_bundles:
        for name in ('compile.json', *ARTIFACTS):
            shutil.copyfile(a.compiled / label / name, a.out / 'bundles' / label / name)
    shutil.copyfile(HERE / 'WINDOWS_VECTOR.md', a.out / 'WINDOWS_VECTOR.md')
    # Remove old scalar offline receipts from the candidate's top level.
    for file in a.out.glob('*offline*.json'):
        file.unlink()
    manifest = {**old, 'kernel_variant': 'aie_vector_i16_mac32', 'vector_parent_artifact': BASE_ARTIFACT,
                'scalar_graphs': old['bundles'], 'bundles': new_bundles, 'vector_sources': new_sources,
                'scalar_manifest_sha256': hashlib.sha256((a.scalar / 'package.json').read_bytes()).hexdigest()}
    (a.out / 'package.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
