"""Deterministic search and library-compression comparators for the frozen Inky study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

from datagoblin.creative_induction import creativity
from datagoblin.creative_induction.language import DOMAINS, Signature
from datagoblin.creative_induction.routing_task import counterfactual
from datagoblin.creative_induction.search import synthesize
from datagoblin.hashing import sha256_json


def search(item, signature, library):
    public = item["public"]
    observations = {tuple(x): y for x, y in public["observations"]}
    if item["kind"] == "repair":
        witness = public["counterexample"]
        observations[tuple(witness["input"])] = witness["expected"]
    found, work = synthesize(signature, tuple(observations.items()), library, method="semantic",
                             size_limit=16, expansion_limit=10_000, seconds=2)
    result = creativity.score(item, {"program": found.json()} if found is not None else None)
    return {**result, "expansions": work.expansions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    suite = json.loads((options.run / "sealed-suite.json").read_text(encoding="utf-8"))
    freeze = json.loads((options.run / "freeze.json").read_text(encoding="utf-8"))
    if sha256_json(suite) != freeze["suite_sha256"]:
        raise ValueError("frozen creativity suite changed")
    start = monotonic()
    totals = {}
    for split in ("development", "confirmation"):
        tallies = {}
        for kind in creativity.KINDS:
            results = []
            for item in suite[split]:
                if item["kind"] != kind:
                    continue
                signature = Signature(tuple(item["signature"]["inputs"]), item["signature"]["output"])
                library = DOMAINS[item["domain"]]
                result = counterfactual(item, "compress") if kind == "abstraction" else search(item, signature, library)
                results.append(result)
            tallies[kind] = {"exact": sum(r["pass"] for r in results), "total": len(results),
                            "expansions": sum(r.get("expansions", 0) for r in results),
                            "nodes_saved": sum(r.get("nodes_saved", 0) for r in results if r["pass"])}
        totals[split] = tallies
    report = {"suite_sha256": freeze["suite_sha256"], "results": totals, "wall_seconds": monotonic() - start}
    options.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
