"""Check locked notes, evidence judgments and decoder input count."""

import argparse
from pathlib import Path

from retrieve import load, save

from datagoblin.hillclimb.name_eval import PANEL, inputs
from datagoblin.hillclimb.paired import check, sha

ROUTES = "e21d7982fc89071cd9997943ed082f1882d6fddaf742d724a0a9a4d2f5333569"
SUPPORT = "9f86aebd3c9a816919f5218dcf61277c10b6550197fbace65713c8a3672bf180"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    rows = load(a.private / "routes.json")
    support = load(a.private / "support.json")
    check(sha(rows) == ROUTES and sha(support) == SUPPORT, "pre-generation judgments")
    panel = dict(rows=rows, support=support)
    check(sha(panel) == PANEL and len(inputs(panel)) <= 480, "panel lock")
    path = a.private / "panel.json"
    if not a.verify:
        save(path, panel)
    check(load(path) == panel, "changed panel")
    print(sha(panel), len(inputs(panel)))
