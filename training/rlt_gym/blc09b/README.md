# BLC-09B train-only handoff

The BLC-09B inverse-table diagnostic exports 384 solver-verified chat
targets with intermediate-state witnesses. The data cover forward lookup,
reverse search and indexed inverse lookup on 128 graphs at depths 4 and 8.
The repeat arm contributes no duplicate prompt. The ZIP carries 256
train-bucket orientation hashes, a source commit, token counts and a
commitment to the separately excluded development orientations.

[Training ZIP](https://raw.githubusercontent.com/MoralityLabAI/BPD/98e656de9843de69f86122eb4e273b31aeb1fefd/mechinterp/bpd/experiments/blc09/hosted_results/datagoblin-train.zip)
· [Source manifest](https://github.com/MoralityLabAI/BPD/blob/98e656de9843de69f86122eb4e273b31aeb1fefd/mechinterp/bpd/experiments/blc09/hosted_results/datagoblin-manifest.json)
· [BPD evaluation PR](https://github.com/MoralityLabAI/BPD/pull/244)

The archive SHA-256 is `8813b870eab44287e729524e5949c537cedf128ef54b1af5b163c8babc1d98b8`.
DataGoblin independently replays each permutation state, checks both
orientations and train buckets, and verifies that the two inverse traces
match the reversed forward trace. It errors on mixed splits, broken
witnesses, duplicate cases and changed graph orientation hashes.

Run the importer from an installed DataGoblin checkout.

```sh
python -m datagoblin.training_gym.rlt_gym.blc09b_intake datagoblin-train.zip \
  --out /path/to/blc09b-verified-train
```

The output directory contains the verified `sft.jsonl`, the source
manifest and the independent replay receipt.
