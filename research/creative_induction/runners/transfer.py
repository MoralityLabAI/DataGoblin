"""CI-14 public, exploratory pointer-to-transducer abstraction-transfer probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.creative_induction.archive import Proposal, make_operator
from datagoblin.creative_induction.benchmark import REGIMES, episode, parameters
from datagoblin.creative_induction.language import Expr, parse
from datagoblin.creative_induction.worlds import make_worlds
from datagoblin.hashing import sha256_file

PROTOCOL = Path(__file__).resolve().parents[1] / "ci14" / "probe.json"


def rename(expr, symbols):
    if isinstance(expr.name, int):
        return expr
    return Expr(symbols[expr.name], tuple(rename(child, symbols) for child in expr.args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    fit = args.source / "checkpoints" / "fit.json"
    source = json.loads(fit.read_text(encoding="utf-8"))["payload"]["libraries"]["compression"]["pointer"][0]
    expr = rename(parse(source["definition_ast"]), protocol["primitive_mapping"])
    types = tuple(protocol["type_mapping"][name] for name in source["typed_signature"]["inputs"])
    translation = make_operator("transducer", Proposal(expr, types, 0, (source["operator_id"],), expr.size))
    decoy = Expr("invert", (expr,))
    misleading = make_operator("transducer", Proposal(decoy, types, 0, (source["operator_id"],), decoy.size))
    worlds = [w for w in make_worlds("smoke_eval", tuple(protocol["observation_seeds"])) if w.domain == "transducer"]
    pairs = {"semantic": (), "transferred": (translation,), "decoy_inverted": (misleading,), "classical": ()}
    report = {}
    for regime in REGIMES:
        budget = parameters(regime, 2)
        metrics = {}
        for arm, records in pairs.items():
            rows = [episode(w, "classical" if arm == "classical" else "semantic", budget, records) for w in worlds]
            work = sum(r["costs"]["unit_cost"] for r in rows)
            verification = budget["prices"][2] * sum(r["discovery_cost"]["independent_evaluations"] for r in records)
            computation = budget["prices"][1] * sum(r["discovery_cost"]["induction_work"] for r in records)
            metrics[arm] = {"exact": sum(r["exact"] for r in rows), "expansions": sum(
                r["costs"]["synthesis_expansions"] for r in rows), "deployment_work": work,
                "transfer_cost": verification + computation, "total_work": work + verification + computation,
                "per_family": {control: sum(r["exact"] for r in rows if r["control"] == control)
                               for control in sorted({w.control for w in worlds})}}
        report[regime] = metrics
    result = {"protocol_sha256": sha256_file(PROTOCOL), "source_fit_sha256": sha256_file(fit),
              "n_worlds": len(worlds), "n_target_semantics": len({w.identity for w in worlds}), "results": report,
              "transfer_certificate": translation["verification_receipts"][0]}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
