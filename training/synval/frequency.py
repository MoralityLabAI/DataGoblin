"""Train-only frequency controls for SYNVAL-09 (no learned weights)."""
import json

import torch
from autoregressive import datasets
from length_control import data_sets


def evaluate(train, test):
    # Each training-length pool has equal weight, matching alternating batches.
    counts = []
    for x, y in train:
        by_op = torch.stack([torch.stack([yy[xx[:, -1] == op, -1].bincount(minlength=31)
                                        for op in range(23, 27)]) for xx, yy in zip(x, y, strict=True)])
        counts.append(by_op.double() / x.shape[1])
    joint = torch.stack(counts).mean(0)
    majority = joint.sum(1).argmax(-1)
    by_op = joint.argmax(-1)
    return {name: {'majority': float((majority[:, None] == y[..., -1]).float().mean()),
                   'last_op': float((by_op.gather(1, x[..., -1] - 23) == y[..., -1]).float().mean())}
            for name, (x, y) in test.items()}


def main():
    torch.set_num_threads(1)
    train, test = datasets()
    mixed_train, mixed_test = data_sets()
    print(json.dumps({'length4': evaluate((train,), test), 'length_mixed': evaluate(mixed_train, mixed_test)}))


if __name__ == '__main__':
    main()
