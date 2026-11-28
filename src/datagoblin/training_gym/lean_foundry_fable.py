"""Phase 2 & Phase 5: Fable Scientific Architect Review and Continuation for DG-LEAN-01.

Submits bounded, reviewed mathematical source packets to Claude Fable 5.2 via
the upgraded raw-preserving Message Batches collector (`fable_client.py`),
freezes Fable's selected registered architecture experiment and quantitative
predictions BEFORE observing training outcomes, and later runs Phase 5
scientific continuation conditioned on actual independent training curves,
evaluation metrics, and native Lean 4.19.0 kernel receipts.

Strict custody: all Fable outputs are `research_only`, `training_eligible=False`.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dg_cotp_02.budget import BudgetLedger, estimate_max_cost_micro_usd
from .dg_cotp_02.fable_client import (
    extract_json_object,
    poll_and_collect_fable_batch,
    submit_fable_batch,
)
from .lean_foundry_corpus import SCHEMA, canonical, digest, git, read, sha_file, write
from .lean_foundry_model import RECIPES

PHASE2_SYSTEM_PROMPT = (
    "You are inhabiting DataGoblin as its scientific architect designing novel recurrent "
    "proof transformers to develop genuine mathematical reasoning capabilities in Lean 4. "
    "You are given independently verified corpus statistics, the registered architecture "
    "experimental gym menu, and reviewed mathematical and experimental excerpts covering "
    "Plastic Proof Transformer Plan A, Lean-CGRT/HRM scaling, RLT supervision and placement, "
    "LBF loss factorials, BPD and activation funnels, Compactification Theory, EvalMath "
    "Synthetic Foundry, and GoblinWorld monographs on recurrent depth aliasing, loss "
    "compatibility, and continuation-sufficient memory. "
    "Deliver a deeply technical, equation-rich public scientific print, concrete parameter "
    "accounting, learning objectives, a curriculum design explaining specifically how our "
    "custom Lean mathematics corpus can train reusable algorithms and mathematical "
    "abstractions, expected learning dynamics, competing hypotheses, explicit falsifiers, "
    "a concise pre-action decision proxy (<=60 words, no code fences), an executable "
    "experiment selected strictly from `registered_arms`, and frozen quantitative predictions "
    "BEFORE seeing training results. Distinguish offline tactic ranking from live Lean "
    "kernel-verified proof closure, and pool misses from ranking errors. Never fabricate "
    "experimental outcomes. "
    "Return ONE valid JSON object with exact keys: "
    "`scientific_print` (extensive Markdown string containing sections: Abstract; "
    "Mathematical Foundations & Equations; Proposed Novel Architectures & Parameter Accounting; "
    "Learning Objectives & Loss Compatibility; Custom Lean Curriculum for Reusable Algorithms; "
    "Expected Learning Dynamics & Failure Modes; Experimental Design & Falsifiable Hypotheses), "
    "`decision_proxy` (concise string <=60 words), "
    "`action` (exact arm ID string from `registered_arms`), "
    "`secondary_arms` (list of 2-4 exact arm IDs from `registered_arms` to prioritize alongside controls), "
    "`predictions` (object with explicit quantitative forecasts and uncertainty ranges across "
    "depths 1,2,3,4,5,6,8, depth-OOD, family transfer, mirror holdouts, and correct-to-wrong transitions), "
    "`controls` (list of matched control arm IDs), "
    "`falsifiers` (list of quantitative falsification criteria), "
    "`curriculum_design` (object detailing staged curriculum phases and abstraction transfer metrics), "
    "`followup_gym` (object specifying next diagnostic probe)."
)

PHASE5_SYSTEM_PROMPT = (
    "You are continuing your scientific architecture investigation inside DataGoblin (DG-LEAN-01) "
    "after receiving ACTUAL independently executed PyTorch CPU training curves, matched-seed "
    "nine-arm and novel-architecture tournament results, depth-OOD and misleading-premise "
    "evaluations, correct-to-wrong visit transition matrices, and independent native Lean 4.19.0 "
    "kernel verification receipts. "
    "Update your beliefs honestly: compare every frozen Phase 2 prediction against the observed "
    "numbers, diagnose unexpected outcomes and failed hypotheses rigorously, derive improved "
    "mathematical objectives and a successor architecture specification, evaluate whether the "
    "resulting architecture can become a specialized Lean reasoning module for Aleph or Pocket "
    "Goblin (with concrete parameter, RAM, and inference-latency accounting), and rank the "
    "top follow-up experiments for larger models. Never claim any theorem or metric beyond "
    "the supplied independent receipts. "
    "Return ONE valid JSON object with exact keys: "
    "`scientific_monograph_revised` (extensive Markdown monograph string with sections: "
    "Executive Diagnosis; Prediction vs Actual Observation Audit; Root-Cause Analysis of "
    "Unexpected Outcomes & Failed Hypotheses; Revised Mathematical Objectives & Equations; "
    "Successor Architecture Specification; Integration Feasibility for Aleph & Pocket Goblin; "
    "Ranked Follow-Up Experiments for Larger Models), "
    "`prediction_audit` (list of dicts with `prediction`, `observed`, `verdict` in "
    "['confirmed','partially_confirmed','falsified','inconclusive'], `diagnosis`), "
    "`revised_beliefs` (list of dicts with `hypothesis`, `prior_status`, `posterior_status`, `evidence`), "
    "`successor_architecture` (dict with `name`, `mechanism`, `parameter_budget`, `objective_formula`, "
    "`matched_controls`, `aleph_or_pocket_goblin_integration`), "
    "`decision_proxy_round2` (concise string <=60 words), "
    "`ranked_followup_experiments` (list of >=5 dicts with `rank`, `name`, `hypothesis`, "
    "`target_scale`, `primary_metric`, `falsifier`, `estimated_cost`)."
)


def build_reviewed_source_excerpts(checkouts: dict[str, str]) -> list[dict[str, Any]]:
    """Extract verified, hash-pinned excerpts spanning all 10 Phase 2 mathematical source areas."""
    specs = [
        ("MoralityLabAI/LoopedTransformers", "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
         "research/lean_cgrt_hrm400/PPT_PLAN_A_DRAM_PLASTIC_PROOF_TRANSFORMER.md", 1, 80,
         "PPT Plan A: DRAM-plastic proof transformer"),
        ("MoralityLabAI/LoopedTransformers", "f86175f6a31c4d64f86f773df8e5cd78b70e5684",
         "research/lean_cgrt_hrm400/LOCAL_SCALING_RESULTS.md", 1, 75,
         "Lean-CGRT & HRM local scaling results"),
        ("MoralityLabAI/DataGoblin", "7381edbd19f13ca8455e26579439c99b1ad67f42",
         "docs/rlt_trm_supervision.md", 1, 55,
         "RLT supervision and placement study"),
        ("MoralityLabAI/DataGoblin", "7381edbd19f13ca8455e26579439c99b1ad67f42",
         "reports/dg_rpg_01/monographs/GW-01_monograph.md", 60, 145,
         "GoblinWorld GW-01: recurrent depth aliasing"),
        ("MoralityLabAI/DataGoblin", "7381edbd19f13ca8455e26579439c99b1ad67f42",
         "reports/dg_rpg_01/monographs/GW-06_monograph.md", 40, 125,
         "GoblinWorld GW-06: loss compatibility & LBF/RLT factorials"),
        ("MoralityLabAI/DataGoblin", "7381edbd19f13ca8455e26579439c99b1ad67f42",
         "reports/dg_rpg_01/monographs/GW-04_monograph.md", 40, 125,
         "GoblinWorld GW-04: continuation-sufficient memory"),
        ("MoralityLabAI/EvalMath", "f115865b1bf8cdaca59cae97ff66fcda60e348a2",
         "experiments/bpd_lean_curriculum_v2/README.md", 1, 58,
         "EvalMath Synthetic Foundry & BPD-LG-02 kernel-audited curriculum"),
        ("MoralityLabAI/BPD", "ab93e4da986beef87897f8d1244c7fe7564b5bde",
         "mechinterp/bpd/README.md", 1, 55,
         "BPD & activation funnels"),
        ("MoralityLabAI/Compactification-Theory", "bccf2e459a70412843d9407802dcb61d15997e5a",
         "research/dcf13_decision_compactification/THEORY.md", 1, 19,
         "Compactification Theory: decision compactification"),
        ("MoralityLabAI/DataGoblin", "7381edbd19f13ca8455e26579439c99b1ad67f42",
         "reports/dg_cotp_02/CAMPAIGN_REPORT.md", 1, 50,
         "EvalMath / DG-COTP-02 Synthetic Foundry & CoT-Proxy findings"),
    ]
    excerpts: list[dict[str, Any]] = []
    for repo, commit, path, a, b, topic in specs:
        ck = checkouts.get(repo)
        if not ck:
            continue
        raw = git(Path(ck), "show", f"{commit}:{path}")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        end = min(b, len(lines))
        text = "\n".join(lines[a - 1:end])
        excerpts.append({
            "topic": topic,
            "repo": repo,
            "commit": commit,
            "path": path,
            "lines": [a, end],
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "excerpt_sha256": digest(text),
            "excerpt": text,
        })
    return excerpts


def run_phase2_fable_review(
    *,
    checkouts: dict[str, str],
    pack_manifest: dict[str, Any],
    pack_manifest_sha256: str,
    token_audit: dict[str, Any],
    source_scan_summary: dict[str, Any],
    ledger_path: Path,
    out_dir: Path,
    max_tokens: int = 24576,
    effort: str = "high",
    cap_micro_usd: int = 4_000_000,
) -> dict[str, Any]:
    """Prepare, submit, collect (raw-preserving), and freeze Fable's Phase 2 architecture review."""
    out_dir.mkdir(parents=True, exist_ok=True)
    excerpts = build_reviewed_source_excerpts(checkouts)
    packet = {
        "schema": SCHEMA,
        "phase": "DG-LEAN-01_Phase2_Scientific_Architecture_Review",
        "custody": "research_only",
        "training_eligible": False,
        "pack_manifest_sha256": pack_manifest_sha256,
        "corpus_summary": {
            "roots_loaded": pack_manifest["roots_loaded"],
            "rows_by_split": pack_manifest["rows_by_split"],
            "rows_by_source": pack_manifest["rows_by_source"],
            "excluded": pack_manifest["excluded"],
            "alpha_structural_cross_split_train_roots": pack_manifest.get("alpha_structural_cross_split_train_roots"),
            "aleph_unique_statement_tokens": token_audit.get("unique_statement_aleph_tokens"),
            "aleph_total_example_tokens": token_audit.get("total_example_aleph_tokens"),
            "aleph_tokens_by_source": token_audit.get("example_aleph_tokens_by_source"),
            "source_repo_scan": {
                "repositories_scanned_locally": source_scan_summary["repositories_scanned_locally"],
                "repositories_with_lean": source_scan_summary["repositories_with_lean"],
                "total_lean_paths": source_scan_summary["total_lean_paths"],
                "unique_git_blobs": source_scan_summary["unique_git_blobs"],
                "unique_aleph_tokens_by_lane": source_scan_summary["unique_aleph_tokens_by_lane"],
                "historical_224_repo_baseline_files": source_scan_summary["historical_224_repo_baseline"]["lean_files"],
                "historical_224_repo_giant_certificates": source_scan_summary["historical_224_repo_baseline"]["giant_certificate_files"],
            },
        },
        "registered_arms": RECIPES,
        "constraints": (
            "CPU-first 0 GB GPU VRAM pilot; matched seeds, initialization, and example schedule; "
            "report unique parameters, executed block visits, lexical positions, estimated FLOPs, "
            "RAM, and wall time separately; preserve all evaluation holdouts untouched."
        ),
        "reviewed_sources": excerpts,
    }
    packet_sha = digest(packet)
    packet["packet_sha256"] = packet_sha
    cid = f"dglean01_p2_{effort}_{max_tokens}_" + packet_sha[:12]

    req_spec = [{
        "custom_id": cid,
        "root_id": "dg_lean01_phase2_arch_review",
        "system": PHASE2_SYSTEM_PROMPT,
        "user": (
            "Inhabit DataGoblin as its scientific architect designing novel recurrent proof "
            "transformers for Lean 4. Review the pinned mathematical sources and corpus inventory "
            "below, author an extensive equation-rich scientific print (including how our custom "
            "Lean mathematics serves as a curriculum for reusable algorithms and mathematical "
            "abstractions), select one primary registered arm plus secondary arms and controls, "
            "and freeze quantitative predictions BEFORE observing training outcomes.\n\n"
            + json.dumps(packet, indent=2, sort_keys=True)
        ),
    }]
    req_bundle = {
        "schema": SCHEMA,
        "custody": "research_only",
        "training_eligible": False,
        "packet_sha256": packet_sha,
        "max_tokens": max_tokens,
        "effort": effort,
        "requests": req_spec,
    }
    req_bundle["request_sha256"] = digest(req_bundle)
    (out_dir / "phase2_request.json").write_text(json.dumps(req_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ledger = BudgetLedger(ledger_path, cap_micro_usd=cap_micro_usd)
    sub = submit_fable_batch(
        ledger=ledger,
        wave_name="dg_lean01_phase2_review",
        requests_spec=req_spec,
        out_dir=out_dir / "batches",
        effort=effort,
        max_tokens=max_tokens,
    )
    batch_id = sub["batch_id"]
    if batch_id is None:
        raise RuntimeError("Phase 2 request was deduplicated; inspect existing batch output")
    col = poll_and_collect_fable_batch(
        ledger=ledger,
        batch_id=batch_id,
        out_dir=out_dir / "batches",
        poll_interval_seconds=10.0,
        max_wait_seconds=1800.0,
    )
    results_obj = read(Path(col["results_path"]))
    res_item = results_obj[cid]
    parsed = None
    parse_error = None
    if res_item.get("status") == "succeeded" and res_item.get("visible_text"):
        try:
            parsed = extract_json_object(res_item["visible_text"])
        except Exception as e:
            parse_error = str(e)

    frozen = {
        "schema": SCHEMA,
        "phase": "phase2_frozen_decision",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "custody": "research_only",
        "training_eligible": False,
        "batch_id": batch_id,
        "custom_id": cid,
        "provider_message_id": res_item.get("message_id"),
        "stop_reason": res_item.get("stop_reason"),
        "truncated": res_item.get("truncated"),
        "usage": res_item.get("usage"),
        "reconciled_micro_usd": res_item.get("reconciled_micro_usd"),
        "raw_jsonl_sha256": res_item.get("raw_jsonl_sha256"),
        "raw_jsonl_gz_sha256": res_item.get("raw_jsonl_gz_sha256"),
        "request_sha256": req_bundle["request_sha256"],
        "pack_manifest_sha256": pack_manifest_sha256,
        "provider_result_sha256": digest(res_item),
        "parsed_ok": parsed is not None,
        "parse_error": parse_error,
        "proposal": parsed,
        "visible_text_len": len(res_item.get("visible_text") or ""),
        "required_controls": ["flat", "tied", "untied"],
    }
    frozen["decision_sha256"] = digest(frozen)
    (out_dir / "phase2_frozen_decision.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if parsed and parsed.get("scientific_print"):
        (out_dir / "phase2_scientific_print.md").write_text(str(parsed["scientific_print"]), encoding="utf-8")
    elif res_item.get("visible_text"):
        (out_dir / "phase2_raw_visible.txt").write_text(str(res_item["visible_text"]), encoding="utf-8")
    return frozen


def run_phase5_fable_continuation(
    *,
    phase2_frozen: dict[str, Any],
    tournament_summary: dict[str, Any],
    search_summary: dict[str, Any],
    ood_eval_summary: dict[str, Any],
    pack_manifest_sha256: str,
    ledger_path: Path,
    out_dir: Path,
    max_tokens: int = 24576,
    effort: str = "high",
    cap_micro_usd: int = 4_000_000,
) -> dict[str, Any]:
    """Run Phase 5 scientific continuation conditioned on actual independent receipts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p2_prop = phase2_frozen.get("proposal") or {}
    payload = {
        "schema": SCHEMA,
        "phase": "DG-LEAN-01_Phase5_Scientific_Continuation",
        "custody": "research_only",
        "training_eligible": False,
        "pack_manifest_sha256": pack_manifest_sha256,
        "phase2_frozen_decision_sha256": phase2_frozen.get("decision_sha256"),
        "phase2_frozen_proposal": {
            "action": p2_prop.get("action"),
            "secondary_arms": p2_prop.get("secondary_arms"),
            "decision_proxy": p2_prop.get("decision_proxy"),
            "predictions": p2_prop.get("predictions"),
            "controls": p2_prop.get("controls"),
            "falsifiers": p2_prop.get("falsifiers"),
        },
        "actual_training_tournament_observations": tournament_summary,
        "actual_ood_and_transfer_observations": ood_eval_summary,
        "actual_proof_search_and_lean419_kernel_receipts": search_summary,
    }
    payload_sha = digest(payload)
    payload["payload_sha256"] = payload_sha
    cid = f"dglean01_p5_{effort}_{max_tokens}_" + payload_sha[:12]

    req_spec = [{
        "custom_id": cid,
        "root_id": "dg_lean01_phase5_continuation",
        "system": PHASE5_SYSTEM_PROMPT,
        "user": (
            "You now have the ACTUAL independently executed training curves, 9-arm + 8-novel-architecture "
            "matched-seed observations, depth-OOD/family/mirror transfer evaluations, correct-to-wrong "
            "visit transitions, and independent native Lean 4.19.0 kernel verification receipts. "
            "Audit every frozen Phase 2 prediction honestly, diagnose unexpected outcomes and failed "
            "hypotheses, derive improved mathematical objectives and a successor architecture specification, "
            "assess integration as a specialized Lean reasoning module for Aleph or Pocket Goblin, and "
            "rank follow-up experiments for larger models.\n\n"
            + json.dumps(payload, indent=2, sort_keys=True)
        ),
    }]
    req_bundle = {
        "schema": SCHEMA,
        "custody": "research_only",
        "training_eligible": False,
        "payload_sha256": payload_sha,
        "max_tokens": max_tokens,
        "effort": effort,
        "requests": req_spec,
    }
    req_bundle["request_sha256"] = digest(req_bundle)
    (out_dir / "phase5_request.json").write_text(json.dumps(req_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ledger = BudgetLedger(ledger_path, cap_micro_usd=cap_micro_usd)
    sub = submit_fable_batch(
        ledger=ledger,
        wave_name="dg_lean01_phase5_continuation",
        requests_spec=req_spec,
        out_dir=out_dir / "batches",
        effort=effort,
        max_tokens=max_tokens,
    )
    batch_id = sub["batch_id"]
    if batch_id is None:
        raise RuntimeError("Phase 5 request was deduplicated")
    col = poll_and_collect_fable_batch(
        ledger=ledger,
        batch_id=batch_id,
        out_dir=out_dir / "batches",
        poll_interval_seconds=10.0,
        max_wait_seconds=1800.0,
    )
    results_obj = read(Path(col["results_path"]))
    res_item = results_obj[cid]
    parsed = None
    parse_error = None
    if res_item.get("status") == "succeeded" and res_item.get("visible_text"):
        try:
            parsed = extract_json_object(res_item["visible_text"])
        except Exception as e:
            parse_error = str(e)

    record = {
        "schema": SCHEMA,
        "phase": "phase5_scientific_continuation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "custody": "research_only",
        "training_eligible": False,
        "batch_id": batch_id,
        "custom_id": cid,
        "provider_message_id": res_item.get("message_id"),
        "stop_reason": res_item.get("stop_reason"),
        "truncated": res_item.get("truncated"),
        "usage": res_item.get("usage"),
        "reconciled_micro_usd": res_item.get("reconciled_micro_usd"),
        "raw_jsonl_sha256": res_item.get("raw_jsonl_sha256"),
        "raw_jsonl_gz_sha256": res_item.get("raw_jsonl_gz_sha256"),
        "request_sha256": req_bundle["request_sha256"],
        "phase2_decision_sha256": phase2_frozen.get("decision_sha256"),
        "provider_result_sha256": digest(res_item),
        "parsed_ok": parsed is not None,
        "parse_error": parse_error,
        "continuation": parsed,
        "visible_text_len": len(res_item.get("visible_text") or ""),
    }
    record["continuation_sha256"] = digest(record)
    (out_dir / "phase5_continuation.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if parsed and parsed.get("scientific_monograph_revised"):
        (out_dir / "phase5_monograph_revised.md").write_text(str(parsed["scientific_monograph_revised"]), encoding="utf-8")
    elif res_item.get("visible_text"):
        (out_dir / "phase5_raw_visible.txt").write_text(str(res_item["visible_text"]), encoding="utf-8")
    return record
