# BLC-07 train-only handoff

BPD's BLC-07 permutation gym exports verified train-partition chat targets
and error-repair pairs. Each repair pairs a well-formed incorrect Inkling
output with an independently verified exact correction. The archive carries
the source graph family, root and split, tokenizer counts, solver and
model lineage, and hashes tying records to provider receipts.

The released archive and source manifest are pinned to one BPD commit.
[Training ZIP](https://github.com/MoralityLabAI/BPD/raw/2ff58ec3261ab24714e1ab017a131e07c7d688d0/mechinterp/bpd/experiments/blc07/hosted_results/datagoblin-train.zip)
· [Handoff manifest](https://github.com/MoralityLabAI/BPD/blob/2ff58ec3261ab24714e1ab017a131e07c7d688d0/mechinterp/bpd/experiments/blc07/hosted_results/datagoblin-manifest.json)
· [BPD evaluation PR](https://github.com/MoralityLabAI/BPD/pull/240)

The ZIP's SHA-256 is `e118189a47960e819445471359380bb222dbc246824ce9b2c9183589207c5b09`. The intake replay verified 3,584 chat targets, including 77 exact Inkling outputs, and five error-repair pairs across 1,536 train graph hashes.

The importer independently solves every task, verifies the seven-arm
families, checks graph split membership and replays the accepted and
rejected structured outputs. Malformed and capped model attempts remain
in the upstream research receipts. The train bundle contains exactly
verified targets. It has no model weights or development records.

Run from an installed DataGoblin checkout. Pass either the ZIP or its
extracted directory.

```sh
python -m datagoblin.training_gym.rlt_gym.blc07_intake datagoblin-train.zip \
  --out /path/to/verified-blc07-train
```

The output directory receives the verified `sft.jsonl` and `repairs.jsonl`
along with the source manifest and `intake_receipt.json`. Train weights and
activation artifacts are outside this handoff.
