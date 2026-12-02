"""Verify cumulative ledger counts, predecessor links and native export bytes on local volumes."""
import argparse
import json
from pathlib import Path

from training.p2rl_tail.checkpoint_gate import sha256, verify
from training.p2rl_tail.native_audit import historical

STAGES = ((39, 'v2'), (383, 'stage_100m'), (1528, 'stage_400m_gold'))
PINS = (
    ('9ac6fe2e1fe422431303969a2a2fc141e08b1efe', '2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8'),
    ('da5e806be9f47f47aa9f8079387a365fcfde5d50', '1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991'),
    ('1ed128261e16f774ae7bd8e5663adf7e4ec9bc74', '921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a'),
)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def exposure(records):
    counts = {}
    positions = labels = 0
    for step, row in enumerate(records, 1):
        p, y = row['positions'], row['labels']
        if type(p) is not int or type(y) is not int or not 0 <= y <= p or p <= 0:
            raise ValueError('invalid group denominators')
        positions += p
        labels += y
        if row['stop'] != positions or row['group'] != step:
            raise ValueError('discontinuous training ledger')
        counts[step] = (positions, labels)
    return counts


def qualify(args):
    overlap = load(args.overlap)
    counts = exposure(load(args.progress)['records'])
    historical_rows = [historical(load(path)) for path in args.eval_receipts]
    if any(x['panel'] != overlap['dev']['index_sha256'] for x in historical_rows):
        raise ValueError('historical panel mismatch')
    first, second = (r['checkpoints'] for r in historical_rows)
    if [r['step'] for r in [*first, *second]] != [39, 383, 383, 1528] or first[1] != second[0]:
        raise ValueError('historical evaluation lineage mismatch')
    inventory = dict(schema='p2rl-checkpoints-v1', family='Aleph Direct-A', lineage_id='direct-a-v2-stage2-gold',
                     architecture_sha256=sha256(args.config), tokenizer_sha256=sha256(args.tokenizer),
                     validation_manifest_sha256=overlap['dev']['index_sha256'], checkpoints=[])
    previous = None
    links = []
    for (step, stage), folder, manifest, (revision, weight) in zip(
            STAGES, args.exports, args.training_manifests, PINS, strict=True):
        src = load(manifest)
        identity = src['identity']
        export = load(folder/'MANIFEST.json')
        source_hash = sha256(manifest)
        pos, labels = counts[step]
        if src['step'] != step or (export['step'], export['positions']) != (step, pos):
            raise ValueError('exposure does not match training and export receipts')
        if identity['index'] != overlap[stage]['index_sha256']:
            raise ValueError('corpus identity mismatch')
        if previous and (identity['prior_manifest'] != previous
                         or export['source_checkpoint_manifest_sha256'] != source_hash):
            raise ValueError('broken prior or export manifest link')
        if any(export['files'][k]['sha256'] != v for k, v in
               [('llama24/config.json', inventory['architecture_sha256']),
                ('llama24/tokenizer.json', inventory['tokenizer_sha256']), ('native/model.safetensors', weight)]):
            raise ValueError('architecture, tokenizer or model registry hash mismatch')
        links.append(dict(step=step, revision=revision, training_manifest_sha256=source_hash,
                          prior_manifest_sha256=previous, export_manifest_sha256=sha256(folder/'MANIFEST.json')))
        previous = source_hash
        inventory['checkpoints'].append(dict(processed_nonpadding_tokens=pos, target_positions=labels,
                                             corpus_manifest_sha256=identity['index'],
                                             training_receipt_sha256=source_hash,
                                             files=[dict(path='native/model.safetensors', sha256=weight)]))
    return dict(inventory=inventory, custody=verify(inventory, args.exports[0], export_roots=args.exports),
                links=links, progress_sha256=sha256(args.progress), stage1179_counts=counts[1179],
                historical=historical_rows, overlap_receipt_sha256=sha256(args.overlap))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'tokenizer', 'overlap', 'progress', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name, n in (('exports', 3), ('training-manifests', 3), ('eval-receipts', 2)):
        parser.add_argument('--'+name, type=Path, nargs=n, required=True)
    opts = parser.parse_args()
    result = qualify(opts)
    with opts.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
