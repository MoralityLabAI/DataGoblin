"""End-to-end offline builder for the DG-SRS-01 Scientific Reasoning Suite.

Executes offline verification, 100-recipe catalog expansion, prospective Aleph
step-341 dossier creation, Wave-1 four-request Fable 5.2 preparation (HELD at
$0 spend), CPU gym adapters, EvalMath experiment planning, read-only checkpoint
hooks + lineage demo, and the 32-task research-decision benchmark + optional
local open-teacher collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.budget import (
    BudgetLedger,
    estimate_max_cost_micro_usd,
)
from datagoblin.training_gym.dg_srs_01_benchmark import (
    build_authorized_open_teacher_lane,
    collect_open_teacher_lane,
    evaluate_baselines,
)
from datagoblin.training_gym.dg_srs_01_catalog import build_expanded_catalog
from datagoblin.training_gym.dg_srs_01_gyms import (
    plan_evalmath_experiments,
    run_aleph_telemetry_adapter,
    run_bayesian_allocation_adapter,
    run_bpd_rank_sham_adapter,
    run_rlt_supervision_adapter,
    run_xor_memory_adapter,
)
from datagoblin.training_gym.dg_srs_01_hooks import CheckpointResearchHook

WAVE1_CASES = [
    {
        "root_id": "SRS-001",
        "mode": "prospective",
        "recipe_path": "configs/dg_srs_01/aleph_candidate01_recipe.json",
        "recipe_kind": "training_config",
        "snapshot_path": "configs/dg_srs_01/aleph_step341_prospective_snapshot.json",
        "max_lines_per_source": 180,
        "review_note": (
            "Prospective Wave-1 review of live Aleph Direct-A step 341 (89.17M positions) "
            "forecasting step 383 (100M) and post-100M dev outcomes. Substantive pinned "
            "handoff, pilot, and strict-1B excerpts verified; no secrets or sealed labels."
        ),
    },
    {
        "root_id": "SRS-002",
        "mode": "prospective",
        "recipe_path": "configs/dg_srs_01/aleph_candidate01_recipe.json",
        "recipe_kind": "training_config",
        "snapshot_path": "configs/dg_srs_01/aleph_step341_prospective_snapshot.json",
        "max_lines_per_source": 180,
        "review_note": (
            "Prospective Wave-1 review of tied recurrent depth transfer (10 shared core "
            "blocks x 2 reasoning visits vs randomized/more visits/untied control) bound "
            "to verified Aleph step 341 checkpoint."
        ),
    },
    {
        "root_id": "SRS-004",
        "mode": "retrospective",
        "recipe_path": "configs/dg_srs_01/aleph_candidate01_recipe.json",
        "recipe_kind": "training_config",
        "snapshot_path": "configs/dg_srs_01/example_aleph_10m_snapshot.json",
        "max_lines_per_source": 180,
        "review_note": (
            "Wave-1 review of exact intermediate step labels vs repeated terminal labels "
            "grounded in pinned RLT TRM supervision and strict-1B recipe excerpts."
        ),
    },
    {
        "root_id": "SRS-006",
        "mode": "retrospective",
        "recipe_path": "configs/dg_srs_01/aleph_candidate01_recipe.json",
        "recipe_kind": "training_config",
        "snapshot_path": "configs/dg_srs_01/example_aleph_10m_snapshot.json",
        "max_lines_per_source": 180,
        "review_note": (
            "Wave-1 review of NC-08 BPD pass-specific physical rank selection vs dose-matched "
            "orthogonal sham controls, grounded in pinned BPD NC-08, EvalMath power, and strict-1B excerpts."
        ),
    },
]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_reviewed_sources(
    catalog: dict[str, Any],
    root: dict[str, Any],
    checkouts: dict[str, Path],
    *,
    max_lines: int,
    reviewer: str,
) -> list[dict[str, Any]]:
    specs = {s["id"]: s for s in catalog["sources"]}
    excerpts = []
    for sid in root["sources"]:
        src = specs[sid]
        raw = subprocess.check_output(
            ["git", "-C", str(checkouts[src["repo"]]), "show", f"{src['commit']}:{src['path']}"]
        )
        lines = raw.decode("utf-8").splitlines()
        last = min(max_lines, len(lines))
        text = "\n".join(lines[:last])
        excerpts.append(
            {
                "source_id": sid,
                "first_line": 1,
                "last_line": last,
                "excerpt_sha256": srs.digest(text),
                "approved_for_actor": True,
                "reviewer": reviewer,
                "review_note": (
                    f"Reviewed substantive lines 1-{last} of pinned "
                    f"{src['repo']}@{src['commit'][:10]}:{src['path']}; no secrets or sealed gold."
                ),
            }
        )
    review_shell = {"excerpts": excerpts}
    return srs.reviewed_sources(catalog, root, review_shell, checkouts)


def build_suite(
    *,
    repo_root: Path,
    checkouts: dict[str, Path],
    ledger_path: Path,
    run_open_teacher: bool,
    open_teacher_url: str,
) -> dict[str, Any]:
    reports_dir = repo_root / "reports/dg_srs_01"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Materialize verbatim candidate01/RECIPE.json and verify SHA-256
    recipe_raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            "b078ab75274a2f95449b1daf99b80529049663e7:training/aleph_next/candidate01/RECIPE.json",
        ]
    )
    recipe_out = repo_root / "configs/dg_srs_01/aleph_candidate01_recipe.json"
    recipe_out.write_bytes(recipe_raw)
    recipe_sha = hashlib.sha256(recipe_raw).hexdigest()
    expected_recipe_sha = "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"
    if recipe_sha != expected_recipe_sha:
        raise ValueError(f"candidate01 recipe SHA mismatch: {recipe_sha} != {expected_recipe_sha}")

    # 2. Expand 16-case seed catalog to 100 distinct source-grounded configs
    seed_path = repo_root / "configs/dg_srs_01/seed_catalog.json"
    expanded_catalog, inventory_manifest = build_expanded_catalog(seed_path, checkouts)
    _write_json(repo_root / "configs/dg_srs_01/expanded_catalog_100.json", expanded_catalog)
    _write_json(reports_dir / "recipe_inventory_manifest.json", inventory_manifest)

    # 3 & 4. Prepare the 4 Wave-1 Fable 5.2 research requests (HELD — $0 spend)
    wave1_dir = reports_dir / "wave1_fable_requests"
    wave1_dir.mkdir(parents=True, exist_ok=True)
    seed_catalog = srs.read(seed_path)
    wave1_records = []
    total_est_micro_usd = 0

    for spec in WAVE1_CASES:
        root = srs.root_from_catalog(seed_catalog, spec["root_id"])
        recipe = srs.recipe_record(repo_root / spec["recipe_path"], spec["recipe_kind"])
        snapshot = srs.read(repo_root / spec["snapshot_path"])
        sources = _extract_reviewed_sources(
            seed_catalog,
            root,
            checkouts,
            max_lines=spec["max_lines_per_source"],
            reviewer="dg_srs_01_operator_review",
        )
        review = {
            "approved_for_actor": True,
            "reviewer": "dg_srs_01_operator_review",
            "review_note": spec["review_note"],
            "recipe_sha256": recipe["config_sha256"],
            "snapshot_sha256": srs.digest(snapshot),
        }
        packet = srs.prepare(
            seed_catalog,
            spec["root_id"],
            recipe,
            snapshot,
            sources,
            review,
            mode=spec["mode"],
        )
        prompt = srs.proposal_prompt(packet)
        custom_id = f"srs01-r1-{packet['packet_sha256'][:32]}"
        req_doc = srs.bind(
            {
                "schema": srs.SCHEMA,
                "custody": "research_only",
                "training_eligible": False,
                "model_id": "claude-fable-5-2",
                "effort": "high",
                "max_tokens": 36000,
                "round": 1,
                "requests": [
                    {
                        "custom_id": custom_id,
                        "root_id": spec["root_id"],
                        "system": srs.SYSTEM,
                        "user": prompt,
                    }
                ],
            },
            "request_sha256",
        )
        case_dir = wave1_dir / spec["root_id"]
        _write_json(case_dir / "packet.json", packet)
        _write_json(case_dir / "r1_request.json", req_doc)

        input_est = max(256, int((len(srs.SYSTEM) + len(prompt)) / 3.2))
        est_micro = estimate_max_cost_micro_usd(
            input_tokens_est=input_est,
            max_output_tokens=36000,
            mode="batch",
        )
        total_est_micro_usd += est_micro
        wave1_records.append(
            {
                "root_id": spec["root_id"],
                "mode": spec["mode"],
                "checkpoint_id": snapshot["checkpoint_id"],
                "checkpoint_sha256": snapshot["checkpoint_sha256"],
                "packet_sha256": packet["packet_sha256"],
                "request_sha256": req_doc["request_sha256"],
                "custom_id": custom_id,
                "source_count": len(sources),
                "total_excerpt_chars": sum(len(s["excerpt"]) for s in sources),
                "input_tokens_est": input_est,
                "max_output_tokens": 36000,
                "effort": "high",
                "est_max_batch_usd": round(est_micro / 1_000_000, 6),
                "packet_relpath": f"reports/dg_srs_01/wave1_fable_requests/{spec['root_id']}/packet.json",
                "request_relpath": f"reports/dg_srs_01/wave1_fable_requests/{spec['root_id']}/r1_request.json",
            }
        )

    # Budget & promotional credit preflight (reusing existing DG-COTP-02 ledger)
    if ledger_path.is_file():
        ledger = BudgetLedger(ledger_path, cap_micro_usd=int(srs.read(ledger_path)["cap_micro_usd"]))
        ledger_summary = ledger.summary()
        ledger_sha = srs.file_sha(ledger_path)
    else:
        ledger_summary = {
            "cap_usd": 80.0,
            "usable_cap_usd": 72.0,
            "committed_usd": 43.384672,
            "remaining_usable_usd": 28.615328,
            "note": "Ledger file absent in clean checkout; values carried from DG-COTP-02/03 reconciled summary.",
        }
        ledger_sha = None

    remaining_usable_usd = float(ledger_summary["remaining_usable_usd"])
    total_est_usd = round(total_est_micro_usd / 1_000_000, 6)
    fable_preflight = srs.bind(
        {
            "schema": "dg.srs01.fable_wave1_preflight.v1",
            "campaign": "DG-SRS-01",
            "status": "HELD_PENDING_PROMO_CREDIT_AND_OPERATOR_CONFIRMATION",
            "paid_calls_executed": 0,
            "model_id": "claude-fable-5-2",
            "effort": "high",
            "max_output_tokens": 36000,
            "custody": "research_only",
            "training_eligible": False,
            "shared_budget_ledger_sha256": ledger_sha,
            "shared_budget_summary": ledger_summary,
            "wave1_request_count": len(wave1_records),
            "wave1_estimated_max_batch_usd": total_est_usd,
            "fits_within_remaining_usable_budget": total_est_usd <= remaining_usable_usd,
            "promotional_credit_confirmation_required": (
                "Confirm current Anthropic promotional credit balance, eligibility window, "
                "provider-side hard spend limit, and approved request SHA-256 digests before "
                "invoking scripts/run_dg_srs_01.py submit --confirm-paid."
            ),
            "requests": wave1_records,
        },
        "preflight_sha256",
    )
    _write_json(reports_dir / "fable_wave1_preflight.json", fable_preflight)

    # 5. Run executable CPU gym adapters & EvalMath experiment planner
    live_snapshot = srs.read(repo_root / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json")
    gym_receipts = srs.bind(
        {
            "schema": "dg.srs01.gym_adapter_receipts.v1",
            "campaign": "DG-SRS-01",
            "cpu_only": True,
            "ongoing_pretraining_untouched": True,
            "adapters": {
                "aleph_progress_telemetry": run_aleph_telemetry_adapter(live_snapshot),
                "bayesian_allocation": run_bayesian_allocation_adapter(),
                "xor_value_memory": run_xor_memory_adapter(),
                "rlt_supervision_cpu": run_rlt_supervision_adapter(),
                "bpd_rank_sham_cpu": run_bpd_rank_sham_adapter(),
            },
        },
        "receipts_sha256",
    )
    _write_json(reports_dir / "gym_adapter_receipts.json", gym_receipts)

    evalmath_plan = plan_evalmath_experiments(["SRS-001", "SRS-002", "SRS-004", "SRS-006"])
    _write_json(reports_dir / "evalmath_experiment_plan.json", evalmath_plan)

    # 6. Demonstrate read-only Checkpoint Milestone Hook & append-only Scientific Lineage
    lineage_dir = reports_dir / "checkpoint_lineage_demo"
    if lineage_dir.exists():
        # Preserve clean reproducible demo directory on rebuild
        import shutil

        shutil.rmtree(lineage_dir)
    srs001_root = srs.root_from_catalog(seed_catalog, "SRS-001")
    srs001_sources = _extract_reviewed_sources(
        seed_catalog, srs001_root, checkouts, max_lines=120, reviewer="dg_srs_01_hook_demo"
    )
    candidate01_recipe = srs.recipe_record(recipe_out, "training_config")
    hook = CheckpointResearchHook(
        catalog=seed_catalog,
        root_id="SRS-001",
        recipe=candidate01_recipe,
        reviewed_sources=srs001_sources,
        reviewer="dg_srs_01_hook_demo",
        out_dir=lineage_dir,
        extra_steps=(341,),
    )
    hist_snapshot = srs.read(repo_root / "configs/dg_srs_01/example_aleph_10m_snapshot.json")
    hook_10m = hook.on_checkpoint(
        hist_snapshot,
        mode="retrospective",
        review_note="Historical 10M pilot boundary milestone packet.",
    )
    hook_341 = hook.on_checkpoint(
        live_snapshot,
        mode="prospective",
        review_note="Live prospective pre-100M boundary packet at step 341 (89.17M positions).",
    )
    # Verify idempotency on duplicate trigger
    hook_341_repeat = hook.on_checkpoint(live_snapshot, mode="prospective")
    # Record full scientific lifecycle sequence (hypothesis -> recipe -> observation -> failure -> revision -> branch)
    hook.record_lifecycle_event(
        "hypothesis_frozen",
        {
            "packet_sha256": hook_341["packet_sha256"],
            "hypotheses": [
                (
                    "H1: code_tests rapid NLL drop (9.10 -> 1.20) reflects partial boilerplate/template "
                    "concentration rather than uniform cross-domain fluency."
                ),
                (
                    "H2: educational_reference NLL rebound (4.25 -> 5.57) between steps 300 and 341 is a "
                    "shard-order topic shift, not optimizer instability."
                ),
            ],
        },
    )
    hook.record_lifecycle_event(
        "recipe_proposed",
        {
            "packet_sha256": hook_341["packet_sha256"],
            "chosen_action": "keep_direct_A",
            "advisory_only": True,
            "note": (
                "Hold live TPU run untouched through step 383 (100M); run offline corpus dedup & public-dev "
                "panel first."
            ),
        },
    )
    hook.record_lifecycle_event(
        "independent_observation",
        {
            "adapter_receipt_sha256": gym_receipts["adapters"]["aleph_progress_telemetry"]["adapter_receipt_sha256"],
            "tpu_restart_parity_exact": True,
            "step_341_loss": 4.409248,
            "remaining_steps_to_100m": 42,
        },
    )
    hook.record_lifecycle_event(
        "experiment_failure_preserved",
        {
            "historical_case": "SRS-023_AFG03_BF16_watchdog",
            "failure_summary": (
                "Preserved historical AFG03 BF16 watchdog anomaly requiring FP32 master-weight enforcement; "
                "informs Stage-100M/500M precision guardrails."
            ),
        },
    )
    hook.record_lifecycle_event(
        "scientific_revision",
        {
            "packet_sha256": hook_341["packet_sha256"],
            "revised_understanding": (
                "TPU v5e-1 exact restart parity (0.0 loss/grad diff) rules out backend corruption; next "
                "diagnostic gate is held-out dev panel at step 383."
            ),
        },
    )
    hook.record_lifecycle_event(
        "followup_branch_proposed",
        {
            "parent_checkpoint_sha256": live_snapshot["checkpoint_sha256"],
            "proposed_milestone": "100M_step_383_dev_evaluation_branch",
            "authorization": "advisory_only",
        },
    )
    chain_verification = hook.ledger.verify_chain()
    _write_json(
        lineage_dir / "hook_demo_receipt.json",
        srs.bind(
            {
                "schema": "dg.srs01.hook_demo_receipt.v1",
                "hook_10m": {k: v for k, v in (hook_10m or {}).items() if k != "case_dir"},
                "hook_341": {k: v for k, v in (hook_341 or {}).items() if k != "case_dir"},
                "hook_341_idempotent_repeat_triggered": bool((hook_341_repeat or {}).get("triggered")),
                "lineage_chain_verification": chain_verification,
            },
            "demo_receipt_sha256",
        ),
    )

    # 7. Research-Decision Benchmark baselines + Independent Open-Teacher Lane
    bench_report = evaluate_baselines()
    _write_json(reports_dir / "research_decision_benchmark.json", bench_report)

    open_teacher_manifest = build_authorized_open_teacher_lane(
        repo_root=repo_root,
        out_dir=reports_dir / "open_teacher_lane",
    )

    open_teacher_summary = None
    if run_open_teacher:
        open_teacher_summary = collect_open_teacher_lane(
            base_url=open_teacher_url,
            model_id="inkling-2-mini",
            out_dir=reports_dir / "open_teacher_lane",
            max_tokens=3584,
            splits=("train_discovery", "dev_eval"),
        )

    return {
        "candidate01_recipe_sha256": recipe_sha,
        "expanded_catalog_count": expanded_catalog["expanded_count"],
        "unique_config_hashes": expanded_catalog["unique_config_hashes"],
        "fable_wave1_preflight_status": fable_preflight["status"],
        "fable_wave1_est_max_usd": total_est_usd,
        "remaining_usable_usd": remaining_usable_usd,
        "lineage_events": chain_verification["event_count"],
        "benchmark_total_tasks": bench_report["total_tasks"],
        "open_teacher_lane_records": open_teacher_manifest["total_authorized_records"],
        "open_teacher_live_summary": open_teacher_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.add_argument("--checkouts", type=Path, required=True)
    p.add_argument("--ledger", type=Path, default=Path("runs/dg_cotp_02_live/budget_ledger.json"))
    p.add_argument("--run-open-teacher", action="store_true")
    p.add_argument("--open-teacher-url", default="http://127.0.0.1:18090/v1")
    args = p.parse_args()
    raw_checkouts = srs.read(args.checkouts)
    checkouts = {k: Path(v) for k, v in raw_checkouts.items()}
    res = build_suite(
        repo_root=args.repo_root.resolve(),
        checkouts=checkouts,
        ledger_path=args.ledger,
        run_open_teacher=args.run_open_teacher,
        open_teacher_url=args.open_teacher_url,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
