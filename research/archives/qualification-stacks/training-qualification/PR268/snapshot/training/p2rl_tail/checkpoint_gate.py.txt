"""Validate local checkpoint custody before the real-model P2RL experiment."""
import argparse
import hashlib
import json
import re
from pathlib import Path

HEX = re.compile(r'[0-9a-f]{64}')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError('expected lowercase SHA-256')
    return value


def verify(manifest, root, *, export_roots=None):
    root = root.resolve(strict=True)
    if manifest.get('schema') != 'p2rl-checkpoints-v1':
        raise ValueError('unknown inventory schema')
    for key in ('architecture_sha256', 'tokenizer_sha256', 'validation_manifest_sha256'):
        digest(manifest[key])
    if not manifest.get('lineage_id') or not manifest.get('family'):
        raise ValueError('family and lineage_id required')
    entries = manifest['checkpoints']
    if len(entries) < 3:
        raise ValueError('at least three checkpoints required')
    # The operator may bind each export separately when storage spans volumes.
    # Directories come from the caller, never from the untrusted inventory.
    if export_roots is not None and len(export_roots) != len(entries):
        raise ValueError('one local export root required per checkpoint')
    prev = -1
    seen = set()
    verified = []
    for i, item in enumerate(entries):
        base = root if export_roots is None else export_roots[i].resolve(strict=True)
        n, targets = item['processed_nonpadding_tokens'], item['target_positions']
        if type(n) is not int or type(targets) is not int or not 0 <= targets <= n or n <= prev:
            raise ValueError('invalid or nonmonotone exposure counts')
        prev = n
        digest(item['corpus_manifest_sha256'])
        digest(item['training_receipt_sha256'])
        if not item['files']:
            raise ValueError('empty checkpoint')
        paths = set()
        files = []
        for f in item['files']:
            rel = Path(f['path'])
            if rel.is_absolute() or '..' in rel.parts or rel in paths:
                raise ValueError('invalid checkpoint path')
            paths.add(rel)
            path = (base/rel).resolve(strict=True)
            if not path.is_relative_to(base) or not path.is_file():
                raise ValueError('checkpoint file escapes root or is not a file')
            expected = digest(f['sha256'])
            if sha256(path) != expected:
                raise ValueError('checkpoint digest mismatch')
            files.append(dict(path=str(rel), sha256=expected, bytes=path.stat().st_size))
        key = tuple(sorted(f['sha256'] for f in files))
        if key in seen:
            raise ValueError('duplicate checkpoint bytes')
        seen.add(key)
        verified.append(dict(processed_nonpadding_tokens=n, target_positions=targets, files=files))
    return dict(status='custody_verified', lineage_id=manifest['lineage_id'], family=manifest['family'],
                checkpoints=verified, claims='file custody only; receipt content and runtime parity still required')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    try:
        m = json.loads(a.inventory.read_text())
        result = verify(m, a.root)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = dict(status='blocked', reason=type(exc).__name__, detail=str(exc))
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    if result['status'] == 'blocked':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
