"""Replay model-card tokenizer and first-token checks on the local CPU scorer."""
import argparse
import json
from pathlib import Path

from training.p2rl_tail.checkpoint_gate import sha256
from training.p2rl_tail.lineage import PINS, STAGES


def main():
    import torch
    from datagoblin.goblinbench_bf02 import TOKENIZER_SHA256
    from datagoblin.goblinbench_bf02.native import NativeScorer, load_checkpoint
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'tokenizer', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.export/'MANIFEST.json').read_text())
    checkpoint = args.export/'native/model.safetensors'
    checks = args.export/'token_checks.json'
    expected = dict(zip((s for s, _ in STAGES), (h for _, h in PINS), strict=True))[manifest['step']]
    if (sha256(checkpoint) != expected or sha256(args.tokenizer) != TOKENIZER_SHA256
            or sha256(checks) != manifest['files']['token_checks.json']['sha256']):
        raise ValueError('parity file custody mismatch')
    model = NativeScorer(load_checkpoint(checkpoint), 2)
    tok = Tokenizer.from_file(str(args.tokenizer))
    results = []
    for row in json.loads(checks.read_text()):
        ids = tok.encode(row['prompt'], add_special_tokens=False).ids
        if ids != row['tokenizers_ids'] or len(ids) != row['n_tokens']:
            raise ValueError('tokenizer parity mismatch')
        _, logits = model.prefill(ids)
        actual = max(range(len(logits)), key=logits.__getitem__)
        results.append(dict(tokens=len(ids), actual=actual, native_reference=row['native_top1_id'],
                            equal=actual == row['native_top1_id']))
    with args.out.open('x') as f:
        json.dump(dict(step=manifest['step'], checks_sha256=sha256(checks), weights_sha256=expected, rows=results), f)


if __name__ == '__main__':
    main()
