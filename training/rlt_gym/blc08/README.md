# BLC-08 train-only intake

DataGoblin independently reproduced 16 complete forward boundary
trajectories and staged 48 exact Inkling chat targets across 16 training
graphs. The bundle contains 15 induced boundary-state repair pairs and
zero natural same-prompt errors. Each state-repair record preserves an
actual Inkling continuation from the corrupted state, the exact solver
correction, both input prompts, and the correct-state provider receipt.
These pairs support training on recovery from controlled state errors.

The training graph hashes are disjoint from the BLC-08 development
registry. This handoff contains train-only labels and their provenance.

- [Pinned training archive](https://github.com/MoralityLabAI/BPD/raw/bf5bbc657e4d51b2c787533cb9874c15c6733308/mechinterp/bpd/experiments/blc08/hosted_results/datagoblin-train.zip)
- [Pinned source manifest](https://github.com/MoralityLabAI/BPD/blob/bf5bbc657e4d51b2c787533cb9874c15c6733308/mechinterp/bpd/experiments/blc08/hosted_results/datagoblin-manifest.json)
- [BPD campaign PR](https://github.com/MoralityLabAI/BPD/pull/242)
- [Independent intake receipt](intake_receipt.json)

Run the intake verifier from an installed DataGoblin checkout.

```sh
python -m datagoblin.training_gym.rlt_gym.blc08_intake blc08-train.zip \
  --out /path/to/verified-blc08-train
```

The output includes `sft.jsonl` for successful trajectory steps,
`repairs.jsonl` for natural same-prompt pairs, and
`state_repairs.jsonl` for controlled two-prompt state interventions.

The archive SHA-256 is `3cee036a24be7f080955a55e44abf756989a6fd2a55b157f2aae43c1c3011c5f`.
