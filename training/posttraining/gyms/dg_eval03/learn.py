"""Fit once on the pinned training pages. No reference-answer input."""

import argparse
import json
from pathlib import Path

from datagoblin.hillclimb.evidence import fit, write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model, metrics = fit(json.loads(args.training.read_bytes()))
    args.output.mkdir()
    write(args.output / "model.json", model)
    write(args.output / "training.json", metrics)
    print(metrics)
