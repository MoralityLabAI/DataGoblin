"""Freeze pre-output operator support judgments. Refuse incomplete or changed data."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from sources import load, save

from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.sufficiency import PANEL, inputs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    d = args.private
    panel = dict(rows=load(d / "notes.json"), support=load(d / "support.json"))
    check(sha(panel) == PANEL, "panel commitment")
    if (d / "panel.json").exists():
        check(load(d / "panel.json") == panel, "changed panel")
    else:
        save(d / "panel.json", panel)
    print(sha(panel), len(inputs(panel)))
