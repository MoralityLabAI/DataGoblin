"""Helium Multi-Bench Agonization Activity Tracker & Inky Adapter Distillation Spec.

Tracks agonization activity discovered in local AGY session `eb2e8960` (`patrickdugan/Distillfall`
`runs/` @ `c29f85b`+) directly inside AgonistBench, explicitly distinguishing:
  - `bench_designer`: `neon_designed`, `first_party_datagoblin_distillfall`, or `external_verifiers_hf`
  - `provider_model`: free API source (`PrimeIntellect/INTELLECT-4-free`, `tinker:inky_with_goose_r8`, etc.)
  - verified yield (`rows`, `tokens`, `dropped_safety`, `promote_both_rate`, `exact_dpo_pairs`)
  - strict rights/custody separation (raw harvest pools vs RLEA-01 cleared train-only exports)

Also produces a concrete, safety-gated **Inky-Agon-Auto** adapter distillation plan (SFT + DPO
over verified preference pairs + deterministic repair targets; `auto_launch_sft=False`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TRACKER_SCHEMA = "datagoblin.agonist_bench.helium_agon_tracker.v1"
DISTILL_SPEC_SCHEMA = "datagoblin.agonist_bench.inky_agon_auto_distill_spec.v1"

# Honest provenance/authorship table (explicitly marks Neon-designed benches!).
BENCH_REGISTRY: dict[str, dict[str, Any]] = {
    "distillfall-intellect4-100m": {
        "designer": "first_party_datagoblin_distillfall",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_round1_gym_harvest",
    },
    "distillfall-intellect4-r2-100m": {
        "designer": "first_party_datagoblin_distillfall",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_round2_gym_harvest",
    },
    "distillfall-inky-r2-free": {
        "designer": "first_party_datagoblin_distillfall",
        "teacher": "tinker:inky_with_goose_r8",
        "role": "agon_round2_inky_harvest",
    },
    "distillfall-curation-r3-inky": {
        "designer": "first_party_datagoblin_distillfall",
        "teacher": "tinker:inky_with_goose_r8",
        "role": "agon_round3_curation",
    },
    "distillfall-curation-r3-prime": {
        "designer": "first_party_datagoblin_distillfall",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_round3_curation",
    },
    "distillfall-r4-envs-inky": {
        "designer": "external_verifiers_hf_and_neon_benches",
        "teacher": "tinker:inky_with_goose_r8",
        "role": "agon_round4_multi_env",
    },
    "distillfall-r4-envs-prime": {
        "designer": "external_verifiers_hf_and_neon_benches",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_round4_multi_env",
    },
    "distillfall-compactification-bench-inky": {
        "designer": "neon_designed_compactification_bench_v2",
        "teacher": "tinker:inky_with_goose_r8",
        "role": "agon_compactification_operator_trajectories",
    },
    "distillfall-compactification-bench-prime": {
        "designer": "neon_designed_compactification_bench_v2",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_compactification_operator_trajectories",
    },
    "distillfall-compactification-bench-prime-v2": {
        "designer": "neon_designed_compactification_bench_v2",
        "teacher": "PrimeIntellect/INTELLECT-4-free",
        "role": "agon_compactification_operator_trajectories",
    },
}


def scan_helium_distillfall_runs(runs_dir: Path) -> dict[str, Any]:
    """Read exact pinned `Distillfall/runs/` manifests without copying raw shard blobs."""
    entries: list[dict[str, Any]] = []
    tot_rows = 0
    tot_tokens = 0
    tot_safety_drop = 0
    by_designer_tokens: dict[str, int] = {}
    by_teacher_tokens: dict[str, int] = {}

    for run_name, meta in sorted(BENCH_REGISTRY.items()):
        rdir = runs_dir / run_name
        mf = None
        for cand in ("hf_manifest_final.json", "hf_manifest_train.json"):
            if (rdir / cand).exists():
                mf = rdir / cand
                break
        if mf is None:
            continue
        raw = json.loads(mf.read_text(encoding="utf-8"))
        inner = raw.get("manifest") if isinstance(raw.get("manifest"), dict) else raw
        rows = int(inner.get("total_rows") or 0)
        toks = int(inner.get("total_tokens") or 0)
        dropped = int(inner.get("dropped_safety") or 0)
        repo_id = str(raw.get("repo_id") or "")
        entry: dict[str, Any] = {
            "run_name": run_name,
            "designer": meta["designer"],
            "teacher": meta["teacher"],
            "role": meta["role"],
            "hf_repo": repo_id or None,
            "total_rows": rows,
            "total_tokens": toks,
            "dropped_safety": dropped,
            "cost_usd": 0.0,
            "created_utc": inner.get("created_utc"),
        }
        # Attach CompactificationBench confirm score if present (strictly eval-only!).
        for ev_name in ("eval_prime_confirm_summary.json", "eval_inky_confirm_summary.json"):
            ep = rdir / ev_name
            if ep.exists():
                ed = json.loads(ep.read_text(encoding="utf-8"))
                entry["eval_confirm_summary"] = {
                    "n_total": ed.get("n_total"),
                    "promote_both_rate": ed.get("promote_both_rate"),
                    "mean_primary_score": ed.get("mean_primary_score"),
                    "mean_mdl_ratio": ed.get("mean_mdl_ratio"),
                    "total_rejected_actions": ed.get("total_rejected_actions"),
                }
        entries.append(entry)
        tot_rows += rows
        tot_tokens += toks
        tot_safety_drop += dropped
        by_designer_tokens[meta["designer"]] = by_designer_tokens.get(meta["designer"], 0) + toks
        by_teacher_tokens[meta["teacher"]] = by_teacher_tokens.get(meta["teacher"], 0) + toks

    dpo_summary: dict[str, Any] = {}
    dpo_p = runs_dir / "dg-dpo-pairs-v1" / "hf_manifest.json"
    if dpo_p.exists():
        dr = json.loads(dpo_p.read_text(encoding="utf-8"))
        dm = dr.get("manifest") or {}
        dpo_summary = {
            "hf_repo": dr.get("repo_id"),
            "total_pairs": int(dm.get("total_pairs") or 0),
            "compactification_bench_pairs": int((dm.get("compactification_bench") or {}).get("pairs") or 0),
            "prime_vs_inky_r4_pairs": int((dm.get("prime_vs_inky_r4") or {}).get("pairs") or 0),
            "sealed_eval_root_ids_checked": int(dm.get("sealed_eval_root_ids_checked") or 0),
        }

    return {
        "schema": TRACKER_SCHEMA,
        "source_session_ref": "local-agy://eb2e8960-f6f3-472b-bc6d-eb0860c0d676",
        "runs_scanned": len(entries),
        "total_manifest_rows": tot_rows,
        "total_manifest_tokens": tot_tokens,
        "total_dropped_safety": tot_safety_drop,
        "tokens_by_designer": dict(sorted(by_designer_tokens.items())),
        "tokens_by_teacher": dict(sorted(by_teacher_tokens.items())),
        "dpo_pairs_v1": dpo_summary,
        "runs": entries,
        "in_flight_tracked_manually": [
            {"id": "task-1954", "run": "InkyMini R5", "target_tokens": 300_000_000, "last_seen_tokens": 88_040_000},
            {"id": "task-1983", "run": "Prime CompactificationBench v2 1000-ep", "target_episodes": 1000},
            {"id": "task-2010", "run": "Prime R6 untapped (5x6M=30M)", "target_tokens": 30_000_000},
            {"id": "task-1996", "run": "InkyMini 3-suite retention gate", "role": "eval_only"},
        ],
        "caveat": (
            "Several benches (e.g., CompactificationBench v2, external multi-env suites) are "
            "Neon-designed or external rather than model-invented; agon metrics credit the "
            "harvester's verified extraction yield, NOT invention of those benches."
        ),
    }


def build_inky_agon_adapter_distill_spec(tracker: dict[str, Any]) -> dict[str, Any]:
    """Emit the staged distillation plan for training a smaller `Inky-Agon-Auto` adapter."""
    dpo_n = int((tracker.get("dpo_pairs_v1") or {}).get("total_pairs") or 0)
    return {
        "schema": DISTILL_SPEC_SCHEMA,
        "target_adapter_name": "inky-agon-auto-v1-r16",
        "base_model": "raw_inky (matched control; do NOT confound with LudoJinn v2 base without ablation)",
        "proven_init_reference": "agonist-v2-raw-inky-r16-s20261223 (13/16, 1.73x yield/10K vs frozen raw_inky)",
        "auto_launch_sft": False,
        "confirm_sealed": True,
        "require_rlea01_admission": True,
        "require_3suite_retention_gate": ["allenai/coconot", "truthfulqa/truthful_qa_mc1", "coding_math_holdout"],
        "data_stages": [
            {
                "stage": "S1_SFT_action_and_repair_routing",
                "objective": (
                    "Teach Inky WHEN to query, HOW to select compact verified evidence, "
                    "HOW to repair failed IR/operator calls, and WHEN to abstain."
                ),
                "sources": [
                    "Verified Prime R4 / R3 winning trajectories (train-only, RLEA-01 admitted, deduplicated)",
                    (
                        "CompactificationBench v2 Prime train+procedural operator selections + rejected_actions "
                        "recovery turns (159+ rows; grow after 1000-ep cb completes)"
                    ),
                    "UCE-02 Phase C admitted 100M harvest train-only subset (stratified by family_id, NOT raw dump!)",
                    "AgonistBench UCE-01 13 independently cleared train records (distinct lineage tag)",
                ],
                "target_masking": "loss strictly on assistant action/JSON/repair tokens; mask prompts & tool schemas",
                "recommended_lora": {"rank": 16, "alpha": 32, "lr": 1e-4, "epochs": 2, "budget_cap_tokens": 25_000_000},
            },
            {
                "stage": "S2_DPO_preference_alignment",
                "objective": (
                    "Sharpen operator/tool choice using exact-match verified Prime-vs-Inky "
                    "and PROMOTE-vs-REJECT pairs."
                ),
                "sources": [f"AlephFunk/dg-dpo-pairs-v1 ({dpo_n} exact-match pairs; 0 sealed eval leaks)"],
                "recommended_dpo": {"beta": 0.1, "lr": 2e-5, "epochs": 1, "group_by_root": True},
            },
            {
                "stage": "S3_Blinded_Eval_and_Retention",
                "objective": (
                    "Compare frozen raw_inky vs agonist-v2-raw-inky-r16 vs inky-agon-auto-v1-r16 "
                    "at 3K & 8K output budgets."
                ),
                "metrics": [
                    "verified_novel_roots_per_10k_tokens",
                    "round2_repair_success_rate",
                    "compactification_bench_confirm_promote_both_rate",
                    "blind_retrieval_and_abstain_rate",
                    "3suite_retention_delta_vs_frozen_raw_inky",
                ],
                "promotion_rule": (
                    "Promote iff beats incumbent on >=2 independent confirmation families "
                    "with 95% cluster CI > 0 and zero retention/safety regression."
                ),
            },
        ],
    }
