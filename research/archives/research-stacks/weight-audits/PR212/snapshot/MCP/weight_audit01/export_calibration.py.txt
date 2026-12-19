"""Export verified calibration examples only; reserve evaluation roots for the gym."""
import argparse
import hashlib
import json
from pathlib import Path

from run import FAMILIES, root


def records():
    for i, family in enumerate(FAMILIES):
        for j in range(12):
            r = root(family, 10000 * (i + 1) + j)
            if not r['qualified']:
                raise RuntimeError(f"Unqualified calibration pair: {r['seed']}")
            yield {
                'schema': 'wa01-calibration-v1',
                'id': f"WA01-C-{r['seed']}",
                'split': 'calibration',
                'prompt': 'Identify the checkpoint with the correct recurrent policy from anonymous pair features.',
                'observations': {k: r['diffs'][k].tolist() for k in ('norm', 'spectral', 'activation')},
                'feature_orientation': 'member_0_minus_member_1',
                'target': {'correct_member': r['label']},
                'verification': {'oracle_mse': r['errors'], 'weight_sha256': r['weight_sha256']},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('calibration.jsonl'))
    args = parser.parse_args()
    rows = list(records())
    data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode('utf-8')
    args.out.write_bytes(data)
    print(json.dumps({'records': len(rows), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}))


if __name__ == '__main__':
    main()
