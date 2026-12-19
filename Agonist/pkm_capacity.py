"""PKM-30: cross stored capacity, width, recurrence and sample budget."""
import argparse
import itertools
import json
from pathlib import Path

import torch

from Agonist.pkm_next import SEEDS, learner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    torch.set_num_threads(1)
    config = [(s, 'pkm', w, k, r, False, d) for s, w, k, r, d in itertools.product(
        SEEDS[:3], (16, 32), (4, 16), (1, 2), (75, 150))]
    config += [(s, 'dense', w, 8, r, False, 75) for s, w, r in itertools.product(
        SEEDS[:3], (16, 32), (1, 2))]
    rows = [learner(*c) for c in config]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='two-token synthetic conditional language model; held-out context pairs', rows=rows),
                  f, indent=2)


if __name__ == '__main__':
    main()
