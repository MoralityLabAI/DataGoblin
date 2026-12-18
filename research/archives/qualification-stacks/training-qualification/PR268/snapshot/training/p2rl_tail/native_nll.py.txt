"""Small fresh BF16 causal NLL on the custody-checked Stage-1 development panel."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.checkpoint_gate import sha256
from training.p2rl_tail.lineage import PINS, STAGES

DEV_INDEX = '131cb6c80fae1a7063c58fa72a693fdbb92dc3b4dbd5c3084cbfd3bab3bd84bf'


def rows(root, skip=0, per_lane=2):
    path = root/'dev_index.json'
    if sha256(path) != DEV_INDEX:
        raise ValueError('different dev panel')
    for lane, entry in sorted(json.loads(path.read_text())['lanes'].items()):
        manifest = root/entry['manifest_path']
        if sha256(manifest) != entry['manifest_sha256']:
            raise ValueError('different lane manifest')
        group = []
        for shard in json.loads(manifest.read_text())['shards']:
            file = manifest.parent/shard['path']
            if sha256(file) != shard['sha256']:
                raise ValueError('different shard')
            with file.open(encoding='utf-8') as source:
                for line in source:
                    r = json.loads(line)
                    ids, mask = r['token_ids'][:65], r['target_mask'][:65]
                    if len(ids) == len(mask) == 65 and sum(mask[1:]) > 0:
                        key = hashlib.sha256(r['root'].encode()).hexdigest()
                        group.append((key, ids, mask))
        if skip < 0 or not 1 <= per_lane <= 64 or len(group) < skip+per_lane:
            raise ValueError('unsupported panel slice')
        for key, ids, mask in sorted(group)[skip:skip+per_lane]:
            yield lane, key, ids, mask


@torch.inference_mode()
def measure(model, panel):
    from local_worker import ALEPH_VISIT_SCHEDULE

    results = []
    for lane, key, ids, mask in panel:
        tokens = torch.tensor([ids[:-1]])
        h = model.embed(tokens)
        for idx in ALEPH_VISIT_SCHEDULE:
            h, _ = model.blocks[idx](h, start_pos=0, kv_cache=None)
        logits = F.linear(model.norm(h), model.embed.weight)[0].float()
        valid = torch.tensor(mask[1:], dtype=torch.bool)
        nll = F.cross_entropy(logits[valid], torch.tensor(ids[1:])[valid], reduction='sum')
        results.append(dict(lane=lane, root_sha256=key, positions=64, labels=int(valid.sum()), nll_sum=float(nll)))
    return results


def main():
    from datagoblin.goblinbench_bf02.native import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'dev', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--skip-per-lane', type=int, default=0)
    parser.add_argument('--per-lane', type=int, default=2)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    manifest = json.loads((args.export/'MANIFEST.json').read_text())
    pin = dict(zip((s for s, _ in STAGES), (h for _, h in PINS), strict=True))[manifest['step']]
    weights = args.export/'native/model.safetensors'
    if sha256(weights) != pin:
        raise ValueError('wrong native weights')
    result = measure(load_checkpoint(weights), list(rows(args.dev, args.skip_per_lane, args.per_lane)))
    with args.out.open('x') as f:
        json.dump(dict(weights_sha256=pin, step=manifest['step'], rows=result, wall_s=time.monotonic()-start,
                       nll=sum(r['nll_sum'] for r in result)/sum(r['labels'] for r in result)), f, allow_nan=False)


if __name__ == '__main__':
    main()
