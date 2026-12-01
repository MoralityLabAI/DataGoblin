"""Disposable, matched development qualification of proof-support and acquisition exports."""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from .joint_bench import task
from .rollout_audit import SCHEMA, export, inventory, replay_receipt, semantic_fingerprint, sha
from .server import Service
from .service import Investigation

MODES = ("clean", "repair", "padding")


def capture(config, path, mode, seed):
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
    if mode == "padding":
        # A deliberately inefficient acquisition control. Queries use only
        # the public alphabet, not the teacher or future observed labels.
        rng = random.Random(seed + 7923)
        padding = sorted({tuple(rng.randrange(inv.alphabet) for _ in range(8 + rng.randrange(5)))
                          for _ in range(16)})
        call("ldt_query", {"words": [list(w) for w in padding]})
    elif mode == "repair":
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
    terminal = Counter()
    with tempfile.TemporaryDirectory(prefix="ldt-acquisition-fixture-") as directory:
        root = Path(directory)
        tasks = []
        receipts = root / "receipts.jsonl"
        modes = []
        with receipts.open("w", encoding="utf-8") as stream:
            for index, seed in enumerate(range(44001, 44001 + count)):
                config = {**task(seed), "task_id": f"acquisition-fixture-{index}", "split": "train",
                          "query_budget": 256, "tool_budget": 1024}
                file = root / f"task-{index}.json"
                raw = json.dumps(config).encode()
                file.write_bytes(raw)
                tasks.append({"task_id": config["task_id"], "version": config["version"], "split": "train",
                              "lineage_id": f"acquisition-{index}", "config": file.name,
                              "config_sha256": sha(raw), "semantic_sha256": semantic_fingerprint(config)})
                for mode in MODES:
                    result = capture(config, root / f"worker-{index}-{mode}", mode, seed)
                    stream.write(json.dumps(result) + "\n")
                    modes.append((mode, config))
                    terminal[f"{mode}_verified"] += result["ldtOutcome"]["state"] == "verified"
        custody = root / "custody.json"
        custody.write_text(json.dumps({"schema": SCHEMA, "split_inventory_complete": True, "tasks": tasks}),
                           encoding="utf-8")
        # Map accepted sanitized trace IDs to acquisition modes. The first
        # identical row wins, exactly as in the normal export dedup rule.
        _, groups, custody_sha = inventory(custody)
        by_id = {}
        with receipts.open(encoding="utf-8") as stream:
            for (mode, cfg), line in zip(modes, stream, strict=True):
                r = json.loads(line)
                if r["ldtOutcome"]["state"] == "verified":
                    group = groups[(cfg["task_id"], cfg["version"])][0]
                    candidate = replay_receipt(r, cfg, group, custody_sha, include_repairs=True)
                    by_id.setdefault(candidate["id"], mode)
        base = export(custody, receipts, root / "base", max_rows=3 * count, include_repairs=True)
        extended = export(custody, receipts, root / "extended", max_rows=3 * count, include_repairs=True,
                          include_acquisition=True, max_acquisition_rows=min(9 * count, 1024))
        unchanged = all((root / "base" / name).read_bytes() == (root / "extended" / name).read_bytes()
                        for name in ("sft.jsonl", "repair_candidates.jsonl"))
        if not unchanged or any(extended[k] != v for k, v in base.items()):
            raise RuntimeError("acquisition option changed existing corpus")
        reports = json.loads((root / "extended/acquisition_audit.json").read_text())["reports"]
        totals = {}
        fields = ("observed_words", "observed_symbols", "batches", "essential_words", "essential_batches",
                  "redundant_word_drops", "redundant_batch_drops", "greedy_words", "greedy_symbols",
                  "reduced_words", "reduced_symbols", "direct_verifier_checks", "audit_membership_calls",
                  "audit_membership_symbols", "exact_nodes")
        for mode in (*MODES, "all"):
            rows = [r for r in reports if r["status"] == "audited" and (mode == "all" or by_id[r["trace_id"]] == mode)]
            prospective = [r for r in rows if r["prospective_status"] == "ready"]
            totals[mode] = {"audited_traces": len(rows), "proof_types": dict(Counter(r["proof_type"] for r in rows)),
                            **{k: sum(r[k] for r in rows) for k in fields},
                            "exact_minima": sum(r["exact_minimum_proved"] for r in rows),
                            "reduced_trace_count": sum(r["reduced_words"] < r["observed_words"] for r in rows),
                            "greedy_improved_count": sum(r["reduced_words"] < r["greedy_words"] for r in rows),
                            "prospective_ready": len(prospective),
                            "prospective_status": dict(Counter(r["prospective_status"] for r in rows)),
                            "prospective_words": sum(r["prospective_words"] for r in prospective),
                            "prospective_symbols": sum(r["prospective_symbols"] for r in prospective),
                            "matched_original_words": sum(r["observed_words"] for r in prospective),
                            "matched_original_symbols": sum(r["observed_symbols"] for r in prospective),
                            "matched_reduced_words": sum(r["reduced_words"] for r in prospective),
                            "prospective_cheaper": sum(
                                r["prospective_words"] < r["observed_words"] for r in prospective),
                            "prospective_costlier": sum(
                                r["prospective_words"] > r["observed_words"] for r in prospective)}
        return {"schema": "ldt.acquisition-bench.v1", "evidence": "exposed synthetic development; no model calls",
                "roots": count, "investigations": 3 * count, "terminal": dict(terminal), "by_mode": totals,
                "clean_and_repair_bytes_unchanged": unchanged, "candidate_counts": extended["counts"],
                "acquisition_counts": extended["acquisition_counts"],
                "acquisition_candidate_rows": extended["acquisition_candidate_rows"],
                "acquisition_candidate_roots": extended["acquisition_candidate_roots"],
                "acquisition_membership_calls": extended["acquisition_membership_calls"],
                "acquisition_membership_symbols": extended["acquisition_membership_symbols"],
                "training_ready": False, "promotion_eligible": False, "generated_artifacts_discarded": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 97), default=96)
    args = parser.parse_args()
    result = benchmark(args.count)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
