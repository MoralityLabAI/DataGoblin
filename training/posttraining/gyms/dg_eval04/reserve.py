"""Derive untouched page families only from the committed DG-EVAL-03 partition."""

import argparse
import json
import secrets
from pathlib import Path

from datagoblin.hillclimb.evidence import CONFIRM, TRAIN, write
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.sufficiency import PANEL


def reserve(previous, private, verify):
    def read(name):
        return json.loads((previous / name).read_bytes())

    receipt = read("sources.json")
    ids = read("allocation.json")
    check(
        sha(ids) == receipt["allocation_sha256"] == "b95c6cab555e6cd9152c9af67ee0425dc0e264ecb64473c3871677544b16aa78",
        "allocation",
    )
    pool = read("confirm.json")
    check(list(pool) == ids[1::2] and sha(pool) == CONFIRM and not set(pool) & set(ids[::2]), "prior pool")
    panel = read("panel.json")
    check(sha(panel) == PANEL, "prior panel")
    spent = {p for row in panel["rows"] for p in (row["source"], *row["top"])}
    # Retire the initial manual inspection window plus later capital candidates.
    preview = {ids[1::2][i] for i in [*range(256), 300, 364, 380, 471, 472, 475, 514, 524]}
    available = set(pool) - spent - preview
    check(len(spent) == 148 and spent <= set(pool), "spent pages")
    if not verify:
        allocation = sorted(available)
        secrets.SystemRandom().shuffle(allocation)
        write(private / "order.json", allocation)
    order = json.loads((private / "order.json").read_bytes())
    check(len(order) == len(available) and set(order) == available, "altered shuffle")
    fresh = {p: pool[p] for p in order}
    out = dict(
        train_sha256=TRAIN,
        prior_pool_sha256=CONFIRM,
        prior_pool=len(pool),
        prior_spent=len(spent),
        additional_preview_exclusions=len(preview - spent),
        fresh=len(fresh),
        order_sha256=sha(order),
        fresh_sha256=sha(fresh),
    )
    if not verify:
        write(private / "fresh.json", fresh)
        write(private / "sources.json", out)
    check(
        json.loads((private / "fresh.json").read_bytes()) == fresh
        and json.loads((private / "sources.json").read_bytes()) == out,
        "source replay",
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    reserve(a.previous, a.private, a.verify)
