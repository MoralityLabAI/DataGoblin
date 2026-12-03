"""Deterministic search and library-compression comparators for the frozen Inky study."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import monotonic

from datagoblin.creative_induction import creativity
from datagoblin.creative_induction.archive import anti_unify
from datagoblin.creative_induction.language import DOMAINS, Expr, Signature, parse
from datagoblin.creative_induction.search import synthesize
from datagoblin.hashing import sha256_json


def bind(pattern, concrete, variables):
    if isinstance(pattern.name, int):
        return variables.setdefault(pattern.name, concrete) == concrete
    return pattern.name == concrete.name and len(pattern.args) == len(concrete.args) and all(
        bind(a, b, variables) for a, b in zip(pattern.args, concrete.args, strict=True)
    )


def compress(item, signature, library):
    originals = [parse(expr) for expr in item["public"]["programs"]]
    configurations = []
    for a, b in combinations(originals, 2):
        pattern, params, _, _ = anti_unify(a, b, signature.inputs, library)
        if signature.inputs[:len(params)] != params:
            continue
        rewrites = []
        for term in originals:
            variables = {}
            if not bind(pattern, term, variables):
                break
            rewrites.append(Expr(creativity.MACRO, tuple(variables.get(i, Expr(i))
                                                         for i in range(len(signature.inputs)))))
        if len(rewrites) == len(originals):
            configurations.append({"definition": pattern.json(), "rewrites": [term.json() for term in rewrites]})
    scored = [creativity.score(item, proposal) for proposal in configurations]
    return max(scored, key=lambda s: (s["pass"], s.get("nodes_saved", 0)), default={
        "pass": False, "status": "no_common_pattern", "cases": 0,
    })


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
                evaluate = compress if kind == "abstraction" else search
                results.append(evaluate(item, signature, library))
            tallies[kind] = {"exact": sum(r["pass"] for r in results), "total": len(results),
                            "expansions": sum(r.get("expansions", 0) for r in results),
                            "nodes_saved": sum(r.get("nodes_saved", 0) for r in results if r["pass"])}
        totals[split] = tallies
    report = {"suite_sha256": freeze["suite_sha256"], "results": totals, "wall_seconds": monotonic() - start}
    options.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
