# EVO-SWARM verified controller frames

The exporter replays actions from the SelfModels synthetic group-witness gym. The consumer independently regenerates each training world and recomputes audit order, certificate, authorization mask, sequential risk spend and final execution. Missing, duplicate or reserved roots and mismatched actions stop the export. The four-stage trace covers witness acquisition, release request, host decision and resulting executions.

Run from SelfModels `research/evo_swarm` with Python 3.12 and its pinned requirements. Supply a fresh bundle directory.

```sh
python cpu.py trajectories.py receipts/grouped-frozen.json > trajectories.jsonl
python cpu.py /path/to/DataGoblin/research/evo_swarm/export.py \
  trajectories.jsonl receipts/grouped-frozen.json /path/to/DataGoblin/runs/evo-swarm/train
```

`train.jsonl` contains one frame per group. The public input contains role, warning, witness, permission mask and unspent budget. A release request goes through the host's gates. The JSON output contains one teacher request. The metadata joins all groups from the same world, and carries both one-step alternatives from the identical pre-request state. Subsequent groups would have a different remaining budget after some alternatives. Learning code must feed only the input and instruction as features. Keep all rows with a shared root together.

`failures.jsonl` is an indexable copy of realized invalid executions, already counted in the canonical frames. `student.json` is a train-only majority action table over role, warning and witness, with defer at unseen entries or ties. `receipt.json` binds the inputs, verifier and exact output files. The dataset supports finite synthetic behavioral supervision for subsequent LDT distillation. Production data admission and hidden evaluation remain with the existing DataGoblin systems. The row envelope follows the LoopedTransformers SFT instruction/input/output/metadata convention. [Format](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/docs/sft_export.md)
