#!/usr/bin/env python3
"""Validate candidate-plan arithmetic and provenance; never admit payloads."""
import argparse
import json
import re
from pathlib import Path

def validate(plan):
    assert plan["schema"] == "aleph.final149m.candidate-plan.v1"
    assert plan["status"] == "candidate_only"
    assert plan["admitted_positions"] == 0
    refs = plan["reference_custody"]
    prior = refs["pilot"]["positions"] + sum(
        refs[key]["new_positions"] for key in ("stage100m", "stage400m", "next450m")
    )
    assert prior == plan["prior_nominal_positions"]
    for key in ("stage100m", "stage400m"):
        assert sum(refs[key]["lanes"].values()) == refs[key]["new_positions"]
    assert sum(plan["targets"].values()) == plan["target_new_positions"]
    assert prior + plan["target_new_positions"] == plan["target_total_positions"]
    assert refs["next450m"]["shards"] == 9
    assert refs["next450m"]["include_stored_tail_in_exclusion"]
    assert re.fullmatch(r"[0-9a-f]{64}", plan["tokenizer_sha256"])
    rows = plan["source_census"]["repositories"]
    assert len(rows) == len({row["repository"].lower() for row in rows}) == 49
    held = []
    estimates = {}
    for row in rows:
        assert row["rights"] == "unreviewed"
        assert row["lane"] in plan["targets"]
        assert 0 <= row["core_proxy_bytes"] <= row["text_like_bytes"]
        valid = bool(re.fullmatch(r"[0-9a-f]{40}", row["tree_sha"]))
        assert row["status"] == ("candidate_only" if valid else "hold_invalid_tree_sha")
        if not valid:
            held.append(row["repository"])
            continue
        estimates[row["lane"]] = estimates.get(row["lane"], 0) + row["core_estimate"]
    return {
        "status": "candidate_plan_valid_payload_unverified",
        "prior_nominal_positions": prior,
        "target_new_positions": plan["target_new_positions"],
        "admitted_positions": 0,
        "candidate_repositories": len(rows),
        "held_repositories": held,
        "eligible_metadata_core_estimates": estimates,
        "admission_authorized": False,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("plan.json"))
    args = parser.parse_args()
    print(json.dumps(validate(json.loads(args.plan.read_text(encoding="utf-8"))), indent=2))

if __name__ == "__main__":
    main()
