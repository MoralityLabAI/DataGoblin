"""Start or resume a local first-three-shard qualification after candidates arrive.

Requires explicit local paths and authenticated HF. Stops at missing quotas.
No actual trainer invocation, paid teacher generation, or automatic publishing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_custody_index import index_custody
from intake import admit, assigned_roots, build, status
from verify_custody import check, prepare


def run(args):
    work = args.work.resolve()
    pilot = args.pilot.resolve()
    panels = args.sealed_eval_manifest.resolve()
    receipt = work / "prior" / "VERIFIED.json"
    if receipt.exists():
        o = json.loads(receipt.read_text())
        check(pilot, o["pilot_sha256"])
        check(panels, o["sealed_manifest_sha256"])
    else:
        prepare(work, pilot, panels)
    if not (work / "prior" / "index" / "INDEX_RECEIPT.json").exists():
        index_custody(work)
    admit(work, args.primitives.resolve(), args.tokenizer.resolve())
    _, complete = assigned_roots(work)
    status(work)
    for shard in range(complete + 1, args.through + 1):
        build(work, args.primitives.resolve(), args.tokenizer.resolve(), shard)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--sealed-eval-manifest", type=Path, required=True)
    p.add_argument("--primitives", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--through", type=int, choices=range(1, 24), default=3)
    run(p.parse_args())
