"""Disposable scripted qualification of the LDT repair exporter, not training data."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from .joint_bench import task
from .rollout_audit import SCHEMA, export, semantic_fingerprint, sha
from .server import Service
from .service import Investigation


def capture(config, path, *, repair):
    inv = Investigation(config, path)
    svc = Service(inv)
    calls = []

    def call(name, args):
        result = svc.call(name, args)
        calls.append({"id": str(len(calls)), "name": name, "arguments": args, "ok": True,
                      "result": json.dumps(result, separators=(",", ":"))})
        return result

    call("ldt_status", {})
    observed = call("ldt_query", {"words": [[]]})["rows"][0]["reply"]
    if repair:
        # Public-evidence-only conjecture. With bound >=2 and only the empty
        # word observed, a constant-output proof is necessarily premature.
        hyp = {"T": [[0] * inv.alphabet], "Y": [observed], "start": 0}
        assert call("ldt_submit_conformance", {"hyp": hyp})["verified"] is False
    for _ in range(256):
        plan = call("ldt_portfolio_plan", {"strategy": "repair", "limit": 16})
        if plan["status"] == "needs_evidence":
            call("ldt_query", {"words": plan["words"]})
        elif plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                result = call("ldt_submit_cover", {
                    "representatives": plan["representatives"], "suffixes": plan["suffixes"],
                })
            else:
                result = call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
            if result["verified"] is not True:
                raise RuntimeError("planner recommended a rejected proof")
            break
        else:
            break
    if inv.state == "open":
        call("ldt_abstain", {})
    return {"profile": "ldt", "approve": "ledger", "error": None,
            "toolCalls": calls, "ldtOutcome": inv.status()}


def benchmark(count=96):
    """Paired clean and prematurely submitted trajectories; no model calls."""
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix="ldt-repair-fixture-") as directory:
        root = Path(directory)
        tasks = []
        receipts = root / "receipts.jsonl"
        with receipts.open("w", encoding="utf-8") as stream:
            for index, seed in enumerate(range(43801, 43801 + count)):
                config = {**task(seed), "task_id": f"repair-fixture-{index}", "split": "train",
                          "query_budget": 256, "tool_budget": 1024}
                # The train label is a disposable fixture to exercise custody.
                # These inputs and outputs never leave the temporary directory.
                file = root / f"task-{index}.json"
                raw = json.dumps(config).encode()
                file.write_bytes(raw)
                tasks.append({"task_id": config["task_id"], "version": config["version"], "split": "train",
                              "lineage_id": f"fixture-{index}", "config": file.name,
                              "config_sha256": sha(raw), "semantic_sha256": semantic_fingerprint(config)})
                for repair in (False, True):
                    result = capture(config, root / f"worker-{index}-{repair}", repair=repair)
                    stream.write(json.dumps(result) + "\n")
                    label = "repair" if repair else "clean"
                    counts[f"{label}_verified"] += result["ldtOutcome"]["state"] == "verified"
        custody = root / "custody.json"
        custody.write_text(json.dumps({"schema": SCHEMA, "split_inventory_complete": True, "tasks": tasks}),
                           encoding="utf-8")
        strict = export(custody, receipts, root / "strict", max_rows=2 * count)
        mixed = export(custody, receipts, root / "mixed", max_rows=2 * count, include_repairs=True)
        clean_unchanged = (root / "strict/sft.jsonl").read_bytes() == (root / "mixed/sft.jsonl").read_bytes()
        if not clean_unchanged:
            raise RuntimeError("repair option changed clean corpus bytes")
        kinds = Counter()
        for line in (root / "mixed/repair_candidates.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
            assert row["training_ready"] is False
            kinds[row["repair_kind"]] += 1
        return {"evidence": "exposed scripted wiring qualification; no model calls or training admission",
                "generated_cases": count, "investigations": 2 * count, "terminal": dict(counts),
                "strict": {"counts": strict["counts"], "clean_rows": strict["candidate_rows"]},
                "repair_enabled": {"counts": mixed["counts"], "clean_rows": mixed["candidate_rows"],
                                   "repair_rows": mixed["repair_candidate_rows"],
                                   "roots": mixed["total_candidate_roots"], "kinds": dict(kinds)},
                "clean_bytes_unchanged": clean_unchanged, "training_ready": False,
                "promotion_eligible": False, "generated_artifacts_discarded": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 97), default=96)
    args = parser.parse_args()
    result = benchmark(args.count)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
