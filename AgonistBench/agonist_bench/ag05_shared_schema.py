"""AGONIST-05 shared receipt schema, JSON Schema export, and CPU-only replay of eligible prior data.

Unifies all three South experimental-design catalyst roles:
  1. `probe_designer`    — distinguishing counterfactual questions (bits EIG, minimax elimination)
  2. `evidence_editor`   — proof-carrying typed corrections with SHA-256 re-sliced spans
  3. `research_curator`  — structurally deduplicated, hard-gate-cleared novel observations

Preserves `AGONIST-04 @ 1acf840d`, `UCE-02 @ 2c4b881f`, and `UCE-02b @ 6743bc30` untouched; replays
them read-only on CPU (`0` GPU, `0` paid API calls, `0` sealed sets opened).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agonist_bench.ag05_research_curator import canonical_obs_key, curate_observations
from agonist_bench.arch03_schemas import sha256_canonical

AG05_UNIFIED_RECEIPT_SCHEMA = "datagoblin.agonist_05.unified_receipt.v1"
AG05_PROSPECTIVE_PREREG_SCHEMA = "datagoblin.agonist_05.prospective_prereg.v1"

AG05_PIN_REFS: dict[str, str] = {
    "agonist_04": "MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959",
    "mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "agonist_arch_03": "MoralityLabAI/DataGoblin@6ffe5106fbc5bbb8faadd3eb72e778bd8c44376a",
    "agonist_uce_02b": "MoralityLabAI/DataGoblin@6743bc308f450495ebadfed8f0c6d852742149f4",
}


def export_ag05_json_schemas(out_dir: Path) -> list[Path]:
    """Write Draft 2020-12 JSON Schema for the unified AGONIST-05 experimental-design receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unified_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": AG05_UNIFIED_RECEIPT_SCHEMA,
        "title": "AgonistBench AGONIST-05 Unified Experimental-Design Receipt v1",
        "type": "object",
        "required": [
            "schema", "pins", "gpu_compute_used", "paid_api_calls", "training_launched",
            "sealed_cohorts_opened", "historical_receipts_modified",
            "composite_leaderboard_present", "roles", "falsifying_controls",
            "existing_data_cpu_replay", "headroom_gate", "receipt_sha256",
        ],
        "properties": {
            "schema": {"const": AG05_UNIFIED_RECEIPT_SCHEMA},
            "pins": {"type": "object"},
            "gpu_compute_used": {"const": 0},
            "paid_api_calls": {"const": 0},
            "training_launched": {"const": False},
            "sealed_cohorts_opened": {"const": False},
            "historical_receipts_modified": {"const": False},
            "composite_leaderboard_present": {"const": False},
            "roles": {
                "type": "object",
                "required": ["probe_designer", "evidence_editor", "research_curator"],
                "properties": {
                    "probe_designer": {"type": "object"},
                    "evidence_editor": {"type": "object"},
                    "research_curator": {"type": "object"},
                },
            },
            "falsifying_controls": {"type": "object"},
            "existing_data_cpu_replay": {"type": "object"},
            "headroom_gate": {"type": "object"},
            "receipt_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
    }
    p = out_dir / "ag05_unified_receipt.v1.schema.json"
    p.write_text(json.dumps(unified_schema, indent=2) + "\n", encoding="utf-8", newline="\n")
    return [p]


def replay_existing_eligible_data_cpu(reports_dir: Path) -> dict[str, Any]:
    """Read-only CPU replay of committed AGONIST-04 and UCE-02b receipts under curator + residual-gap lens.

    NEVER modifies historical receipts, NEVER opens sealed cohorts, `0` GPU, `0` API calls.
    """
    ag04 = json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    u02b = json.loads((reports_dir / "agonist_uce_02b_tokmatch_annot_ctrl.json").read_text(encoding="utf-8"))

    # 1. Replay AGONIST-04 arm outputs through the Research Curator role (canonical AST dedup + gates).
    curator_by_arm: dict[str, dict[str, Any]] = {}
    for arm, rows in ag04["rows_by_arm"].items():
        cands = [
            {
                "obs_id": f"{arm}:{r['root_id']}",
                "surface_id": f"{r['project_id']}_{r['operator_family']}",
                "obs_kind": "vehicle",
                "ast_signature": r.get("ast_signature") or "",
                "text": r["root_id"] if not r.get("ast_signature") else "",
                "correctness_ok": bool(r["final_valid"]),
                "provenance_ok": True,
                "data_rights_ok": True,
                "safety_ok": True,
                "cost_tokens": int(r["total_combined_tokens"]),
            }
            for r in rows
        ]
        curator_by_arm[arm] = curate_observations(cands, policy="verified_novel_only").to_dict()

    # Cross-arm unique AST union (diagnostic novelty across all 4 arms of AGONIST-04)
    all_valid_sigs = {
        canonical_obs_key({"obs_kind": "vehicle", "ast_signature": r["ast_signature"]})
        for rows in ag04["rows_by_arm"].values()
        for r in rows
        if r["final_valid"] and r.get("ast_signature")
    }

    # 2. Measure residual headroom left by AGONIST-04's fixed_prompt baseline
    #    AND UCE-02b's dense_gemma768_b3072 baseline (no specialist training until gap confirmed!).
    ag04_fx = ag04["summaries"]["confirmation"]["fixed_prompt"]
    ag04_fin_rate = float(ag04_fx["total_after_repair"]["verified_rate"])
    ag04_a1_rate = float(ag04_fx["first_pass"]["verified_rate"])
    ag04_repair_rec = float(ag04_fx["repair"]["recovery_rate"])
    ag04_residual_gap_after_repair = round(1.0 - ag04_fin_rate, 4)
    ag04_residual_gap_first_pass = round(1.0 - ag04_a1_rate, 4)

    u02b_ds = u02b["summaries"]["confirmation"]["dense_gemma768_b3072"]["downstream"]
    u02b_fin_rate = float(u02b_ds["final_task_complete_rate"])
    u02b_residual_gap = round(1.0 - u02b_fin_rate, 4)

    # Disclose AGONIST-04 clean-stop subgroup caveat strictly here (preserving AGONIST_04_REPORT.md @ 1acf840d!).
    clean_stop_note = (
        "Post-hoc restriction to attempt1_stop_reason=='stop' in AGONIST-04 conditions on a post-treatment outcome "
        "(non-truncation) and is diagnostic only — NOT an unconfounded causal estimate of truncation's effect."
    )

    return {
        "sources_read_only": [
            "agonist_04_eval_receipt.json",
            "agonist_uce_02b_tokmatch_annot_ctrl.json",
        ],
        "historical_receipts_modified": False,
        "sealed_cohorts_opened": False,
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "agonist_04_curator_replay_by_arm": curator_by_arm,
        "agonist_04_cross_arm_unique_ast_count": len(all_valid_sigs),
        "agonist_04_fixed_prompt_headroom": {
            "first_pass_rate": ag04_a1_rate,
            "first_pass_unresolved_gap": ag04_residual_gap_first_pass,
            "repair_recovery_rate": ag04_repair_rec,
            "final_after_repair_rate": ag04_fin_rate,
            "after_repair_unresolved_gap": ag04_residual_gap_after_repair,
            "clean_stop_subgroup_caveat": clean_stop_note,
        },
        "uce_02b_dense_base_headroom": {
            "final_after_repair_rate": u02b_fin_rate,
            "after_repair_unresolved_gap": u02b_residual_gap,
            "false_accept_count": int(u02b_ds["false_accept_count"]),
        },
    }


def build_prospective_comparison_prereg() -> dict[str, Any]:
    """Preregistered prospective comparison (NOT LAUNCHED until deterministic baselines show real headroom)."""
    body = {
        "schema": AG05_PROSPECTIVE_PREREG_SCHEMA,
        "status": "PREREGISTERED_NOT_LAUNCHED",
        "training_launched": False,
        "paid_inference_launched": False,
        "governing_rule": (
            "Do NOT launch specialist adapter training or paid inference until deterministic structured "
            "baselines (greedy EIG probe selector, proof-carrying deterministic evidence editor, "
            "structural Research Curator) are evaluated on fresh disjoint roots and demonstrate real "
            "unresolved headroom (>=10 pp gap or substantive cost/coverage tradeoff)."
        ),
        "roles_and_arms": {
            "probe_designer": {
                "arms": ["fixed_first_probe", "longest_verbose_probe", "duplicate_probe_ctrl", "greedy_eig_probe"],
                "primary_metric": "realized_verified_info_gain_bits_per_10k_tokens",
                "secondary_axes": ["incremental_unique_hypothesis_pairs", "neg_fully_charged_cost_tokens"],
                "abstain_requirement": "Must abstain on unidentifiable cases (max EIG == 0).",
            },
            "evidence_editor": {
                "arms": [
                    "ordinary_fixed_prompt",
                    "direct_verifier_feedback",
                    "deterministic_evidence_editor",
                    "unsupported_correction_ctrl",
                ],
                "target_when_authorized": "PrimeIntellect/INTELLECT-4-free (shared exact pass-1 generation)",
                "primary_metric": "verified_typed_correction_recovery_rate",
                "no_privileged_oracle": True,
                "hard_gates": ["provenance_ok", "correctness_ok", "privacy_ok", "safety_ok", "data_rights_ok"],
            },
            "research_curator": {
                "arms": ["accept_all_naive", "surface_id_only", "verified_novel_only"],
                "primary_metric": "unique_verified_novel_observations_per_10k_tokens",
                "eval_collision_gate": "0 exact AST/partition collisions permitted.",
            },
        },
        "panel_plan": {
            "min_disjoint_projects": 8,
            "exact_signflip_floor_8_projects": round(2.0 / (2**8), 5),
            "multiplicity": "holm_bonferroni_fwer_0.05_plus_simultaneous_mam02_3d_ci",
            "practical_effect_threshold_pp": 5.0,
            "modeled_review_time_disclosure": "Separate cost_hw_only from modeled review proxy (MECHANISM-03 §1).",
        },
    }
    body["prereg_sha256"] = sha256_canonical(body)
    return body
