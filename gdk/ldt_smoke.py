"""Scripted local provider test of the actual Goose LDT profile; no model weights."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import ci_smoke

COVER = {"representatives": [[], [1]], "suffixes": [[]]}
TEACHER = {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}


def scripted(messages, *, repair=False):
    done = len(ci_smoke.tool_results(messages))
    steps = [
        ("ldt_status", {}),
        ("ldt_query", {"words": [[], [1]]}),
        ("ldt_certify_partial", COVER),
        ("ldt_execute", {"words": [[0], [1]]}),
        ("ldt_query", {"words": [[0], [1, 0], [1, 1]]}),
        ("ldt_submit_cover", COVER),
        ("ldt_execute", {"words": [[1, 1], [0, 1, 0]]}),
    ]
    if repair:
        steps.insert(4, ("ldt_submit_cover", COVER))
    if done < len(steps):
        return ci_smoke.call(*steps[done])
    return "The worker accepted the cover; the two outputs were certified."


def repair_script(messages):
    return scripted(messages, repair=True)


def replay_script(messages):
    done = len(ci_smoke.tool_results(messages))
    if done == 0:
        return ci_smoke.call("ldt_reuse", {})
    if done == 1:
        return ci_smoke.call("ldt_execute", {"words": [[1, 1, 1]]})
    return "Verified replay completed."


def planner_script(messages):
    results = ci_smoke.tool_results(messages)
    if not results:
        return ci_smoke.call("ldt_status", {})
    last = results[-1]
    if last.get("verified") is True:
        return "The trusted worker verified the learned hypothesis."
    if last.get("status") == "needs_evidence":
        return ci_smoke.call("ldt_query", {"words": last["words"]})
    if last.get("status") == "ready":
        if last["proof_type"] == "cover":
            return ci_smoke.call("ldt_submit_cover", {
                "representatives": last["representatives"], "suffixes": last["suffixes"],
            })
        return ci_smoke.call("ldt_submit_conformance", {"hyp": last["hypothesis"]})
    return ci_smoke.call("ldt_learn_plan", {"limit": 16})


def portfolio_script(messages):
    result = planner_script(messages)
    if isinstance(result, dict) and result["tool"] == "ldt_learn_plan":
        return ci_smoke.call("ldt_portfolio_plan", {"strategy": "repair", "limit": 16})
    return result


def local_edit_script(messages):
    result = planner_script(messages)
    if isinstance(result, dict) and result["tool"] == "ldt_learn_plan":
        return ci_smoke.call("ldt_portfolio_plan", {"strategy": "local_edit", "limit": 16})
    return result


def readonly_script(messages):
    if not ci_smoke.tool_results(messages):
        return ci_smoke.call("ldt_status", {})
    return "Read-only status inspected."


def main() -> int:
    binary = sys.argv[1]
    python = sys.argv[sys.argv.index("--python") + 1] if "--python" in sys.argv else sys.executable
    server = ThreadingHTTPServer(("127.0.0.1", 0), ci_smoke.Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            config = Path(tmp) / "private.json"
            config.write_text(json.dumps({"task_id": "gdk-public-fixture", "version": "1", "split": "dev",
                                          "teacher": TEACHER, "state_bound": 2, "alphabet": 2}), encoding="utf-8")
            ci_smoke.native_script = scripted
            receipt = ci_smoke.run(binary, python, server.server_address[1], state, "--ldt-config", str(config),
                                   "--approve", "ledger", "--skill", "ldt-investigate")
            assert receipt["profile"] == "ldt" and receipt["ldtOutcome"]["state"] == "verified", receipt
            assert receipt["ldtOutcome"]["queries"] == 5
            assert receipt["ldtOutcome"]["metrics"]["unresolved"] == 1
            assert all(c["ok"] for c in receipt["toolCalls"]), receipt["toolCalls"]
            offered = {t["function"]["name"] for t in ci_smoke.SEEN[0]["tools"]}
            assert {"ldt_query", "ldt_submit_cover", "ldt_reuse", "load_skill"} <= offered
            assert not ({"propose_move", "run_recipe", "agonist_send", "curate"} & offered)
            first = json.dumps(ci_smoke.SEEN[0]["messages"])
            assert str(config) not in first and '"teacher"' not in first
            ci_smoke.native_script = replay_script
            replay = ci_smoke.run(binary, python, server.server_address[1], state, "--ldt-config", str(config),
                                  "--approve", "ledger", "--skill", "ldt-investigate")
            assert replay["ldtOutcome"]["outcome"]["reused"] and replay["ldtOutcome"]["queries"] == 0
            assert replay["ldtOutcome"]["metrics"]["replay_queries"] == 5
            ci_smoke.SEEN.clear()
            ci_smoke.native_script = planner_script
            planned = ci_smoke.run(binary, python, server.server_address[1], Path(tmp) / "cold-planner",
                                   "--ldt-config", str(config), "--approve", "ledger", "--skill", "ldt-investigate")
            assert planned["ldtOutcome"]["state"] == "verified", planned
            assert planned["ldtOutcome"]["metrics"]["planner_calls"] > 0
            assert all(c["ok"] for c in planned["toolCalls"]), planned["toolCalls"]
            assert "ldt_learn_plan" in {t["function"]["name"] for t in ci_smoke.SEEN[0]["tools"]}
            ci_smoke.SEEN.clear()
            config.write_text(json.dumps({"task_id": "gdk-public-repair", "version": "1", "split": "dev",
                                          "teacher": TEACHER, "state_bound": 2, "alphabet": 2,
                                          "proposal": {"T": [[1, 1], [1, 0]], "Y": [0, 1], "start": 0}}),
                              encoding="utf-8")
            ci_smoke.native_script = portfolio_script
            repaired = ci_smoke.run(binary, python, server.server_address[1], Path(tmp) / "repair",
                                    "--ldt-config", str(config), "--approve", "ledger", "--skill", "ldt-investigate")
            assert repaired["ldtOutcome"]["state"] == "verified", repaired
            assert repaired["ldtOutcome"]["metrics"]["portfolio_calls"] > 0
            assert all(c["ok"] for c in repaired["toolCalls"]), repaired["toolCalls"]
            assert "ldt_portfolio_plan" in {t["function"]["name"] for t in ci_smoke.SEEN[0]["tools"]}
            ci_smoke.SEEN.clear()
            ci_smoke.native_script = local_edit_script
            edited = ci_smoke.run(binary, python, server.server_address[1], Path(tmp) / "local-edit",
                                  "--ldt-config", str(config), "--approve", "ledger", "--skill", "ldt-investigate")
            assert edited["ldtOutcome"]["state"] == "verified", edited
            assert edited["ldtOutcome"]["metrics"]["local_probe_recommendations"] <= 32
            assert all(c["ok"] for c in edited["toolCalls"]), edited["toolCalls"]
            ci_smoke.SEEN.clear()
            ci_smoke.native_script = readonly_script
            ro = ci_smoke.run(binary, python, server.server_address[1], state, "--ldt-config", str(config),
                              "--approve", "read-only", "--prompt", "Inspect status only.")
            offered = {t["function"]["name"] for t in ci_smoke.SEEN[0]["tools"]}
            assert offered == {"ldt_status", "ldt_evidence", "load_skill"}
            assert ro["ldtOutcome"]["read_only"] and ro["ldtOutcome"]["queries"] == 0
            # A public scripted training-split fixture tests the actual Rust receipt
            # format. The operator-only exporter never reads model prose or a held-out config.
            ci_smoke.SEEN.clear()
            config.write_text(json.dumps({"task_id": "gdk-public-audit-fixture", "version": "1",
                                          "split": "train", "teacher": TEACHER, "state_bound": 2,
                                          "alphabet": 2}), encoding="utf-8")
            ci_smoke.native_script = scripted
            train = ci_smoke.run(binary, python, server.server_address[1], Path(tmp) / "train-fixture",
                                 "--ldt-config", str(config), "--approve", "ledger", "--skill", "ldt-investigate")
            ci_smoke.SEEN.clear()
            ci_smoke.native_script = repair_script
            recovered = ci_smoke.run(binary, python, server.server_address[1], Path(tmp) / "repair-fixture",
                                     "--ldt-config", str(config), "--approve", "ledger", "--skill", "ldt-investigate")
            assert recovered["ldtOutcome"]["state"] == "verified", recovered
            assert recovered["ldtOutcome"]["metrics"]["rejected_submissions"] == 1
            assert all(c["ok"] for c in recovered["toolCalls"]), recovered["toolCalls"]
            semantic = json.dumps({"alphabet": 2, "minimal": TEACHER}, sort_keys=True, separators=(",", ":"))
            custody = Path(tmp) / "custody.json"
            custody.write_text(json.dumps({
                "schema": "ldt.rollout-custody.v1", "split_inventory_complete": True,
                "tasks": [{"task_id": "gdk-public-audit-fixture", "version": "1", "split": "train",
                           "lineage_id": "public-fixture", "config": config.name,
                           "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                           "semantic_sha256": hashlib.sha256(semantic.encode()).hexdigest()}],
            }), encoding="utf-8")
            traces = Path(tmp) / "audit-receipts.jsonl"
            traces.write_text(json.dumps(train) + "\n" + json.dumps(recovered) + "\n", encoding="utf-8")
            audit_out = Path(tmp) / "audit-out"
            audited = subprocess.run(
                [python, "-m", "datagoblin.ldt.rollout_audit", "--custody", str(custody),
                 "--receipts", str(traces), "--out", str(audit_out), "--include-repairs", "--include-acquisition"],
                cwd=ci_smoke.ROOT, capture_output=True, text=True, check=True, timeout=30,
            )
            audit_manifest = json.loads(audited.stdout)
            assert audit_manifest["candidate_rows"] == 1, audit_manifest
            assert audit_manifest["repair_candidate_rows"] == 1, audit_manifest
            assert not audit_manifest["training_ready"] and not audit_manifest["promotion_eligible"]
            candidate = json.loads((audit_out / "sft.jsonl").read_text(encoding="utf-8"))
            assert candidate["split"] == "train" and not candidate["training_ready"]
            repair = json.loads((audit_out / "repair_candidates.jsonl").read_text(encoding="utf-8"))
            assert [m["role"] for m in repair["messages"]] == ["system", "user", "assistant"]
            assert repair["repair_kind"] == "retry_same_submission"
            assert repair["rejected_proofs"] == 1 and repair["training_ready"] is False
            assert json.loads(repair["messages"][-1]["content"]) == {
                "name": "ldt_submit_cover", "arguments": COVER}
            assert audit_manifest["acquisition_candidate_rows"] > 0, audit_manifest
            assert audit_manifest["acquisition_candidate_roots"] == 1
            evidence = json.loads((audit_out / "acquisition_audit.json").read_text(encoding="utf-8"))["reports"]
            assert len(evidence) == 2, evidence
            assert all(r["status"] == "audited" and r["exact_minimum_proved"] for r in evidence)
            assert all(r["observed_words"] == r["reduced_words"] == 5 for r in evidence)
            assert all(r["prospective_status"] == "ready" for r in evidence)
            acquisition = (audit_out / "acquisition_candidates.jsonl").read_text(encoding="utf-8").splitlines()
            for line in acquisition:
                row = json.loads(line)
                assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
                assert json.loads(row["messages"][-1]["content"])["name"] == "ldt_query"
                assert row["training_ready"] is False
            print(json.dumps({"ok": True, "verified": True, "queries": 5, "replay_queries": 5,
                              "planner_verified": True, "planner_queries": planned["ldtOutcome"]["queries"],
                              "repair_verified": True, "repair_queries": repaired["ldtOutcome"]["queries"],
                              "local_edit_verified": True, "local_edit_queries": edited["ldtOutcome"]["queries"],
                              "rollout_audit_rows": audit_manifest["candidate_rows"],
                              "repair_audit_rows": audit_manifest["repair_candidate_rows"],
                              "acquisition_rows": audit_manifest["acquisition_candidate_rows"], "read_only": True}))
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
