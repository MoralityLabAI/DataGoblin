"""PKM-20 read-only checkpoint intake; never loads weights or starts training."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def inspect_header(path):
    with path.open('rb') as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError('truncated safetensors prefix')
        size, = struct.unpack('<Q', prefix)
        if not 2 <= size <= min(100_000_000, path.stat().st_size-8):
            raise ValueError('invalid safetensors header size')
        data = json.loads(f.read(size))
    spans = []
    for k, value in data.items():
        if k == '__metadata__':
            continue
        lo, hi = value['data_offsets']
        if not 0 <= lo <= hi <= path.stat().st_size-8-size:
            raise ValueError('out-of-range tensor data')
        spans.append((lo, hi))
    if not spans or any(a[1] > b[0] for a, b in zip(sorted(spans), sorted(spans)[1:], strict=False)):
        raise ValueError('empty or overlapping tensor data')
    return len(spans)


def qualify(root, manifest, max_weight_bytes):
    if max_weight_bytes < 1:
        raise ValueError('weight budget must be positive')
    root = root.resolve(strict=True)
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    if not spec.get('checkpoint_revision') or spec.get('authorized_copy') is not True:
        raise ValueError('require explicit revision and authorization of separate local copy')
    files = spec['files']
    if not isinstance(files, dict) or 'config.json' not in files:
        raise ValueError('manifest must pin config.json and weight/tokenizer files')
    if not any(k in files for k in ('tokenizer.json', 'tokenizer.model')):
        raise ValueError('tokenizer missing')
    weights = [k for k in files if k.endswith('.safetensors')]
    if not weights:
        raise ValueError('no safetensors weights in manifest')
    if set(weights) != {p.name for p in root.glob('*.safetensors')}:
        raise ValueError('weight shard inventory mismatch')
    records = []
    total = 0
    for name, expected in sorted(files.items()):
        if Path(name).name != name or name in ('', '.', '..'):
            raise ValueError('manifest paths must be single filenames')
        p = root/name
        if p.is_symlink() or not p.is_file():
            raise ValueError('missing or symlinked file: '+name)
        size = p.stat().st_size
        if name in weights:
            total += size
            if total > max_weight_bytes:
                raise ValueError('serialized weight budget exceeded')
        if sha256(p) != expected:
            raise ValueError('digest mismatch: '+name)
        records.append(dict(name=name, bytes=size, sha256=expected,
                            tensors=inspect_header(p) if name in weights else None))
    config = json.loads((root/'config.json').read_text(encoding='utf-8'))
    if not config.get('model_type') and not config.get('architectures'):
        raise ValueError('architecture not declared')
    return dict(status='intake_passed_only', revision=spec['checkpoint_revision'], files=records,
                model_type=config.get('model_type'), architectures=config.get('architectures'),
                serialized_weight_bytes=total, weight_budget_bytes=max_weight_bytes,
                training_authorized=False, checkpoint_evaluation=False,
                next_gate='independent loader parity, actual RAM/optimizer budget, cleared corpus and matched adapters')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-copy', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--max-weight-bytes', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.checkpoint_copy.resolve() in a.out.resolve().parents:
        p.error('output must be a fresh file outside the checkpoint copy')
    result = qualify(a.checkpoint_copy, a.manifest, a.max_weight_bytes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
