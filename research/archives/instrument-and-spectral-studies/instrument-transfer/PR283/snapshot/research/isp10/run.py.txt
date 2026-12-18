"""Replay the public suite and export only its registered train roots."""
import argparse
import json
from pathlib import Path

from datagoblin.training_gym.isp10 import export_training, propose, public_cases, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = public_cases()
    counts = {}
    rejected = 0
    for c in cases:
        proposal = propose(c.problem)
        receipt = verify(c.problem, proposal)
        if not receipt["accepted"]:
            raise AssertionError(receipt)
        counts[c.split] = counts.get(c.split, 0) + 1
        field = next(iter(proposal))
        if verify(c.problem, {**proposal, field: proposal[field] + 1})["accepted"]:
            raise AssertionError("Altered arithmetic certificate passed")
        rejected += 1
    train = tuple(c for c in cases if c.split == "train")
    (args.output / "train.jsonl").write_bytes(export_training(train))
    summary = {"roots": len({c.root for c in cases}), "accepted": len(cases),
               "by_split": counts, "mutations_rejected": rejected, "training_rows": len(train),
               "model_calls": 0, "analytic_proof_verified": False}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
