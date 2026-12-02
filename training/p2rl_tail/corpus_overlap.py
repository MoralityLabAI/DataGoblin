"""Check shard custody and exact root/token duplication against the historical dev panel."""
import argparse
import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def scan(open_file, index_name, dev, *, collect=False):
    with open_file(index_name) as src:
        raw = src.read()
    index = json.loads(raw)
    counts = Counter()
    distinct_hits = {'root': set(), 'sequence': set()}
    for lane in index['lanes'].values():
        manifest_name = lane['manifest_path'] if 'manifest_path' in lane else lane['path']
        with open_file(manifest_name) as stream:
            raw_manifest = stream.read()
        if hashlib.sha256(raw_manifest).hexdigest() != lane['manifest_sha256']:
            raise ValueError('lane manifest mismatch')
        for shard in json.loads(raw_manifest)['shards']:
            name = (Path(manifest_name).parent / shard['path']).as_posix()
            digest = hashlib.sha256()
            count = 0
            with open_file(name) as stream:
                for line in stream:
                    digest.update(line)
                    row = json.loads(line)
                    ids = np.array(row['token_ids'], dtype='<u4')
                    identity = {'sequence': hashlib.sha256(ids.tobytes()).digest(), 'root': row['root']}
                    for key, value in identity.items():
                        if collect:
                            dev[key].add(value)
                        elif value in dev[key]:
                            counts[key+'_matching_records'] += 1
                            distinct_hits[key].add(value)
                    count += 1
            if digest.hexdigest() != shard['sha256'] or count != shard['records']:
                raise ValueError('shard checksum or record count mismatch')
            counts['records'] += count
    return dict(index_sha256=hashlib.sha256(raw).hexdigest(), **counts,
                unique_matching_dev_keys={k: len(v) for k, v in distinct_hits.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--v2-archive', type=Path, required=True)
    parser.add_argument('--stages', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    dev = {'sequence': set(), 'root': set()}
    report = {'dev': scan(lambda n: (args.dev/n).open('rb'), 'dev_index.json', dev, collect=True)}
    report['dev_distinct'] = {k: len(v) for k, v in dev.items()}
    with zipfile.ZipFile(args.v2_archive) as z:
        report['v2'] = scan(z.open, 'index.json', dev)
    for stage in args.stages:
        report[stage.name] = scan(lambda n, root=stage: (root/n).open('rb'), 'index.json', dev)
    report['wall_s'] = time.monotonic()-started
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
