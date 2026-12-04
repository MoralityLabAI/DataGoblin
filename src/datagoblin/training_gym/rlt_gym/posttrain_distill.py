"""Audit a public-development DISTILL-05 research curriculum without importing Distill.

The adapter recomputes all legal first-action values by exact conditional recursion.
It is an evaluator-side tool: the public and referee exports must stay separate.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from .posttrain_critic import digest, require

DISTILL_REVISION = "7fa19c90372b13d71676e6fef13819d2a18b9be3"
SPLITS = ("train", "calibration", "public_eval")


def exact_options(data):
    require(set(data) == {"hypotheses", "tests", "budget", "correct_reward", "wrong_reward"}, "unexpected data fields")
    hypotheses = data["hypotheses"]
    tests = data["tests"]
    require(1 <= len(hypotheses) <= 32 and len(tests) <= 12, "fixture size bound")
    require(all(set(h) == {"weight", "class"} for h in hypotheses), "unexpected hypothesis fields")
    require(all(set(t) == {"id", "cost", "bits"} for t in tests), "unexpected test fields")
    weights = tuple(h["weight"] for h in hypotheses)
    require(all(type(w) is int and w > 0 for w in weights), "invalid prior weights")
    require(all(h["class"] in ("A", "B") for h in hypotheses), "invalid hypothesis class")
    require(type(data["budget"]) is int and 0 <= data["budget"] <= 24, "invalid budget")
    require(all(type(data[k]) is int for k in ("correct_reward", "wrong_reward")), "invalid reward")
    ids = tuple(t["id"] for t in tests)
    require(len(set(ids)) == len(ids) and all(isinstance(i, str) and i for i in ids), "invalid test ids")
    for t in tests:
        require(type(t["cost"]) is int and t["cost"] > 0, "invalid cost")
        require(len(t["bits"]) == len(weights) and all(type(b) is int and b in (0, 1) for b in t["bits"]),
                "invalid observation kernel")

    @lru_cache(None)
    def mass(indices):
        return sum(weights[i] for i in indices)

    @lru_cache(None)
    def options(indices, budget, unused):
        total = mass(indices)
        result = {"stop:defer": (Fraction(0), 0, (total,))}
        for choice in ("A", "B"):
            reward = sum(weights[i] * data[
                "correct_reward" if hypotheses[i]["class"] == choice else "wrong_reward"
            ] for i in indices)
            result["stop:" + choice] = (Fraction(reward, total), 0, (total,))
        for j in unused:
            t = tests[j]
            cost = t["cost"]
            if cost > budget:
                continue
            parts = tuple(tuple(i for i in indices if t["bits"][i] == b) for b in (0, 1))
            if not all(parts):
                continue
            remaining = tuple(i for i in unused if i != j)
            masses = tuple(mass(part) for part in parts)
            value = sum(Fraction(m, total) * max(
                x[0] for x in options(part, budget - cost, remaining).values()
            ) for m, part in zip(masses, parts, strict=True)) - cost
            result["test:" + t["id"]] = (value, cost, masses)
        return result

    return options(tuple(range(len(weights))), data["budget"], tuple(range(len(tests))))


def strict_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    require(path.stat().st_size <= 1_048_577, "Distill document too large")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=reject)


def audit_row(public, referee):
    expected = {"root_id", "source", "packet_id", "family", "difficulty", "public_case", "actions"}
    require(set(public) == expected, "unexpected public row fields")
    require(public["family"] == "adaptive_evidence", "wrong family")
    require(public["root_id"] == referee["root_id"] and digest(public) == referee["public_sha256"],
            "public/referee binding mismatch")
    public_case = public["public_case"]
    require(set(public_case) == {"classification", "case_id", "kind", "data"}, "unexpected public case fields")
    require(public_case["classification"] == "public_development" and public_case["kind"] == "adaptive_evidence",
            "unexpected public case scope")
    data = public_case["data"]
    root_id = digest({"kind": "adaptive_evidence", "data": data})
    require(public["root_id"] == root_id and public_case["case_id"] == "research-v1-" + root_id,
            "root content identity mismatch")
    # Recompute from the public finite problem. Do not execute an upstream policy tree.
    options = exact_options(data)
    p_actions = {r["id"]: r for r in public["actions"]}
    r_actions = {r["id"]: r for r in referee["actions"]}
    require(len(p_actions) == len(public["actions"]) and len(r_actions) == len(referee["actions"]),
            "duplicate actions")
    require(set(options) == set(p_actions) == set(r_actions), "action coverage mismatch")
    optimum = max(v[0] for v in options.values())
    require(Fraction(referee["optimal_value"]) == optimum, "wrong optimal value")
    for action, (value, cost, masses) in options.items():
        p, r = p_actions[action], r_actions[action]
        require(set(p) == {"id", "kind", "cost", "outcome_masses"}, "unexpected public action fields")
        require(p["kind"] == action.split(":")[0], "wrong action kind")
        require(p["cost"] == cost and p["outcome_masses"] == list(masses), "wrong transition metadata")
        require(Fraction(r["optimal_continuation_value"]) == value, "wrong action value")
        require(Fraction(r["regret"]) == optimum - value, "wrong action regret")
    return len(options)


def audit_archive(root):
    root = Path(root)
    manifest = strict_json(root / "manifest.json")
    require(manifest["schema_version"] == "distill.research_curriculum.v1", "wrong manifest schema")
    require(manifest["training_admission"] is False, "unexpected admission status")
    require(manifest["manifest_id"] == digest({k: v for k, v in manifest.items() if k != "manifest_id"}),
            "manifest digest mismatch")
    require([s["split"] for s in manifest["splits"]] == list(SPLITS), "unexpected split roster")
    seen_ids, seen_data = set(), set()
    result = []
    for spec in manifest["splits"]:
        split = spec["split"]
        public = strict_json(root / "public" / f"{split}.json")
        referee = strict_json(root / "referee" / f"{split}.json")
        require(public["schema_version"] == "distill.research_public.v1", "wrong public schema")
        require(referee["schema_version"] == "distill.research_referee.v1", "wrong referee schema")
        require(public["split"] == referee["split"] == split, "split mismatch")
        require(referee["custody"] == "evaluator_only" and referee["training_admission"] is False,
                "referee custody mismatch")
        require(digest(public) == spec["public_sha256"] and digest(referee) == spec["referee_sha256"],
                "document digest mismatch")
        require(len(public["rows"]) == len(referee["rows"]) == spec["roots"], "root coverage mismatch")
        actions = 0
        for x, y in zip(public["rows"], referee["rows"], strict=True):
            root_id = x["root_id"]
            data_id = digest(x["public_case"]["data"])
            require(root_id not in seen_ids and data_id not in seen_data, "duplicate root content")
            seen_ids.add(root_id)
            seen_data.add(data_id)
            actions += audit_row(x, y)
        require(actions == spec["actions"], "manifest action count mismatch")
        result.append({"split": split, "roots": spec["roots"], "action_checks": actions})
    return {
        "schema": "dg.posttrain.distill_audit.v1", "expected_source_revision": DISTILL_REVISION,
        "input_manifest_id": manifest["manifest_id"], "splits": result,
        "training_admission": False,
        "scope": "independent finite value parity and exact-content custody; source revision is an operator pin",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_archive(args.archive), sort_keys=True))


if __name__ == "__main__":
    main()
