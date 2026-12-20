"""Check locked notes, evidence judgments and decoder input count."""

import argparse
from pathlib import Path

from retrieve import load, save

from datagoblin.hillclimb.name_eval import inputs
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.work_eval import PANEL

ROUTES = "0c4bd9d42dd65ae4ec77571b3e2e4460b096a031173785134d755f36891e2218"
SUPPORT = "d42d841e6ebf67022159e176a4c2d62d18ae70acf0d80bb19773528660f3fa86"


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
