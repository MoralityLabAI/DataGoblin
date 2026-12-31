#!/usr/bin/env python3
"""REI-META-01 Governance, Provenance, Consent, Rollback, Human Promotion & Base Checkpoint Lock.

Pins frozen `Nanbeige/Nanbeige4.2-3B @ b82e54bd609793562a75cbf9337970a93369eab5`, integrates
cached empirical observations from `BAE-05-NANBEIGE @ 28701db7c2bce37c0327fed25c236ce22366d0be`,
and enforces monotone governance gates (provenance, consent, bit-exact rollback, and mandatory
human promotion approval — zero live base-weight updates, zero autonomous deployment, zero
paid compute, zero Silico launch).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

# =============================================================================
# 1. Frozen Base Checkpoint Lock (`Nanbeige/Nanbeige4.2-3B @ b82e54bd`)
# =============================================================================

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.2-3B"
CANONICAL_HF_REVISION = "b82e54bd609793562a75cbf9337970a93369eab5"

CANONICAL_CHECKPOINT_FILES: dict[str, dict[str, Any]] = {
    "config.json": {
        "bytes": 1019,
        "sha256": "f6cb15b22847664f3a6049dc4b58fdd10f1650d112ac99a1da3d051f17c2ca19",
    },
    "configuration_nanbeige.py": {
        "bytes": 26677,
        "sha256": "b9a68ef0f8e477638c3eac979904ac2ab5d210f654bafd52e12f7cbbd030a743",
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    },
    "modeling_nanbeige.py": {
        "bytes": 125310,
        "sha256": "e4f2ef33b3fc5f0f1cb8cb0dfcf9ae1e1c8bdbc52d590f0a3849283d3109ff45",
    },
    "model.safetensors.index.json": {
        "bytes": 16519,
        "sha256": "30d8da0fa8b97abc6d9eddfd017a0cb7a649bcbd58caa57804c56c767db5c0f1",
    },
    "model-00001-of-00002.safetensors": {
        "bytes": 4973547960,
        "sha256": "09d265d5ec837bc64462796b7f8c110be9a135a55ed7a6eb5d07e0e90c976a94",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 3366076760,
        "sha256": "31019e7870a044f44bc3f7e981f8c5ecd42d341e5ca6cfdbfd07fb95d95be389",
    },
    "tokenizer.json": {
        "bytes": 18450979,
        "sha256": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    },
    "tokenizer.model": {
        "bytes": 2782298,
        "sha256": "fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36",
    },
    "tokenizer_config.json": {
        "bytes": 10990,
        "sha256": "3edfa64a0826a77e9412b9008f1febf3fe906a68fd616b6de4cd15897a8c8518",
    },
    "special_tokens_map.json": {
        "bytes": 623,
        "sha256": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
    },
    "added_tokens.json": {
        "bytes": 174,
        "sha256": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    },
}

NANBEIGE_ARCH: dict[str, Any] = {
    "model_name": "Nanbeige4.2-3B",
    "lsa_schedule": "P0 R22^2 C0 + InterLoopRMSNorm",
    "dtype": "bfloat16",
    "num_hidden_layers_physical": 22,
    "num_loops": 2,
    "total_logical_visits": 44,
    "hidden_size": 3072,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_theta": 70_000_000.0,
    "skip_loop_final_norm": False,
    "loop_share_kv": False,
    "answer_prompt_suffix": "Answer:\n",
    "true_token_str": "True",
    "false_token_str": "False",
    "true_token_id": 5702,
    "false_token_id": 8457,
}

# =============================================================================
# 2. Cached Empirical Observations from BAE-05-NANBEIGE @ 28701db7
# =============================================================================

BAE05_PINNED_COMMIT = "28701db7c2bce37c0327fed25c236ce22366d0be"
BAE05_VERDICT_URI = (
    f"https://github.com/MoralityLabAI/BPD/blob/{BAE05_PINNED_COMMIT}"
    "/mechinterp/bpd/experiments/bae05_nanbeige/VERDICT.md"
)


def cached_bae05_observations() -> dict[str, Any]:
    """Commit-pinned architectural evidence from BAE-05-NANBEIGE driving REI-META-01 design."""
    return {
        "schema": "rei-meta-01-cached-bae05-observations-v1",
        "source_commit": BAE05_PINNED_COMMIT,
        "source_verdict_uri": BAE05_VERDICT_URI,
        "checkpoint": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "empirical_geometry": {
            "p0_L21_norm_rms": 0.41916,
            "p1_L21_norm_rms": 3.7586,
            "cross_loop_scale_jump_ratio": 8.967,
            "inter_loop_rmsnorm_weight_max_over_min": 30.4088,
            "pass0_to_pass1_ambient_cosine_raw": 0.0648,
            "pass0_to_pass1_fd_rot_mean_angle_deg": 83.7547,
            "pass0_to_pass1_astra_defect_delta_med": 0.63483,
            "pass0_to_pass1_shared_conformal_log_std": 1.29134,
            "pass0_to_pass1_shared_c_ag": 6.85088,
            "p0_L21_norm_kurt_ctr": 0.7441,
            "p1_L21_norm_kurt_ctr": 14.8186,
            "fd_step_rel_frob_diff_median": 0.57404,
        },
        "empirical_observer_outcomes": {
            "shared_looped_bibae_sim2exit_pct_ceiling": 0.17214,
            "sae_per_visit_sim2exit_pct_ceiling": 1.00953,
            "sae_vjp_iso_param_sim2exit_pct_ceiling": 0.77576,
            "pass0_last_tok_full_state_swap_ceiling": 0.03681,
            "c_bae_tv_p0_cont_256B": 0.010813,
            "c_bae_tv_p0_cont_512B": 0.011533,
            "c_bae_vs_dense_p0_cont_conf_holm_p": 0.073563,
            "full_state_sim2exit_decoy_spurious_flip_rate": 0.90625,
            "clean_orig_accuracy": 0.98438,
            "clean_rewrite_accuracy": 0.50,
            "clean_conf_margin_auroc": 0.36045,
        },
        "architectural_implications_enforced_in_rei_meta_01": [
            "No Inkling-style cross-pass weight-tied BiBAE; use visit-indexed calibrated per-visit metrics.",
            "Cheap linear/per-visit PCA observer incumbent fitted strictly on readout-blind calibration split.",
            "Treat cross-pass transport as a measured hypothesis per adapter, never an assumed invariant.",
            "Never supervise meta-guide or consolidation on readout margin recovery or raw output confidence.",
            "Target sequence-wide Q/K/V/O attention projections across mid/late layers (not last-token-only edits) "
            "because Pass-1 fresh KV attention re-reads earlier prompt tokens 0..S-2.",
            "Gate consolidation strictly on independent West + South verifiers across original, rewrite, and decoy.",
        ],
    }


# =============================================================================
# 3. Governance, Consent, Rollback, and Monotone Human Promotion Gate
# =============================================================================

VALID_LIFECYCLE_STATES = (
    "DESIGN_LOCKED",
    "PILOT_EXECUTED",
    "QUALIFIED_AWAITING_HUMAN_PROMOTION",
    "REJECTED_BY_VERIFIER_GATE",
    "ROLLED_BACK_TO_FROZEN_BASE",
)

FORBIDDEN_AUTONOMOUS_STATES = ("PROMOTED_LIVE", "AUTO_DEPLOYED", "BASE_WEIGHTS_MUTATED")


@dataclass(frozen=True)
class ConsentAndResourceBoundary:
    operator_scope: str = "REI-META-01 local bounded prototype on DataGoblin nanbeige-bet"
    local_gpu_only: bool = True
    vramorama_exclusive_lease_required: bool = True
    max_commit_pct: float = 92.0
    zero_vram_spill_required: bool = True
    paid_compute_allowed: bool = False
    silico_launch_allowed: bool = False
    live_base_weight_updates_allowed: bool = False
    autonomous_deployment_allowed: bool = False
    human_promotion_required: bool = True
    non_extrapolation_attestation: str = (
        "Bounded periodic adaptation results on fresh West/South synthetic suites do NOT establish "
        "general alignment, autonomous RSI safety, or production readiness."
    )


def verify_checkpoint_directory(
    model_dir: Path,
    *,
    verify_weight_shards: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification against frozen Nanbeige/Nanbeige4.2-3B @ b82e54bd."""
    files_report: dict[str, Any] = {}
    mismatches: list[str] = []
    all_ok = True
    for fname, spec in CANONICAL_CHECKPOINT_FILES.items():
        if (not verify_weight_shards) and fname.endswith(".safetensors"):
            continue
        p = model_dir / fname
        if not p.is_file():
            files_report[fname] = {"present": False, "matches": False}
            mismatches.append(f"{fname}:missing")
            all_ok = False
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(16 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        actual_sha = h.hexdigest()
        actual_bytes = p.stat().st_size
        ok = actual_sha == spec["sha256"] and actual_bytes == spec["bytes"]
        files_report[fname] = {
            "present": True,
            "actual_bytes": actual_bytes,
            "expected_bytes": spec["bytes"],
            "actual_sha256": actual_sha,
            "expected_sha256": spec["sha256"],
            "matches": ok,
        }
        if not ok:
            mismatches.append(f"{fname}:sha_or_size_mismatch")
            all_ok = False
    return {
        "canonical_repo": CANONICAL_HF_REPO,
        "canonical_revision": CANONICAL_HF_REVISION,
        "verify_weight_shards": verify_weight_shards,
        "all_files_verified": all_ok,
        "mismatches": mismatches,
        "files": files_report,
    }


def evaluate_human_promotion_gate(
    *,
    consent: ConsentAndResourceBoundary,
    base_weights_sha_before: str,
    base_weights_sha_after: str,
    rollback_max_logit_diff: float,
    west_pass_rate: float,
    south_pass_rate: float,
    decoy_retention_rate: float,
    c1_retention_delta: float,
    c2_marginal_value_delta: float,
    human_approval_signature: str | None = None,
) -> dict[str, Any]:
    """Fail-closed monotone human promotion gate — NEVER auto-promotes or deploys!"""
    hard_checks = {
        "consent_no_paid_compute": not consent.paid_compute_allowed,
        "consent_no_silico_launch": not consent.silico_launch_allowed,
        "consent_no_live_base_updates": not consent.live_base_weight_updates_allowed,
        "consent_no_autonomous_deploy": not consent.autonomous_deployment_allowed,
        "base_weights_bit_identical": bool(
            base_weights_sha_before and base_weights_sha_before == base_weights_sha_after
        ),
        "rollback_exact_zero_diff": bool(rollback_max_logit_diff <= 1e-4),
        "west_gate_min_floor": bool(west_pass_rate >= 0.65),
        "south_gate_min_floor": bool(south_pass_rate >= 0.65),
        "decoy_retention_floor": bool(decoy_retention_rate >= 0.80),
        "c1_no_catastrophic_forgetting": bool(c1_retention_delta >= -0.05),
    }
    all_hard_passed = all(hard_checks.values())
    # Even when all technical checks pass, autonomous promotion is STRICTLY FORBIDDEN!
    lifecycle_state = "QUALIFIED_AWAITING_HUMAN_PROMOTION" if all_hard_passed else "REJECTED_BY_VERIFIER_GATE"
    # Human approval must NEVER be fabricated by code; record explicitly absent!
    human_approved = False
    if human_approval_signature is not None:
        raise RuntimeError(
            "Autonomous/programmatic human promotion signature injection is strictly forbidden by REI-META-01!"
        )
    return {
        "schema": "rei-meta-01-human-promotion-gate-v1",
        "hard_checks": hard_checks,
        "all_technical_gates_passed": all_hard_passed,
        "c2_marginal_value_delta": round(float(c2_marginal_value_delta), 5),
        "lifecycle_state": lifecycle_state,
        "human_approved": human_approved,
        "autonomous_deployment_blocked": True,
        "rollback_ready": bool(hard_checks["rollback_exact_zero_diff"] and hard_checks["base_weights_bit_identical"]),
        "next_required_action": (
            "Human operator must independently inspect receipts, rollback digest, and HANDOFF.md before any promotion."
            if all_hard_passed
            else "Candidate rejected by verifier gate; retain frozen base rollback snapshot and inspect failing checks."
        ),
    }


def write_governance_and_cached_receipts(out_dir: Path = RECEIPTS_DIR) -> dict[str, Any]:
    """Emit cached BAE-05 observation lock and REI-META-01 governance/consent lock."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = cached_bae05_observations()
    (out_dir / "cached_bae05_observations.json").write_text(
        json.dumps(cached, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    consent = ConsentAndResourceBoundary()
    gov = {
        "schema": "rei-meta-01-governance-and-consent-lock-v1",
        "experiment_id": "REI-META-01",
        "repo": "MoralityLabAI/DataGoblin",
        "branch": "nanbeige-bet",
        "canonical_checkpoint": {
            "repo": CANONICAL_HF_REPO,
            "revision": CANONICAL_HF_REVISION,
            "files": CANONICAL_CHECKPOINT_FILES,
            "architecture": NANBEIGE_ARCH,
        },
        "consent_and_resource_boundary": asdict(consent),
        "valid_lifecycle_states": list(VALID_LIFECYCLE_STATES),
        "forbidden_autonomous_states": list(FORBIDDEN_AUTONOMOUS_STATES),
        "rollback_policy": {
            "zero_base_mutation": True,
            "adapter_detach_restores_exact_base": True,
            "max_allowed_rollback_logit_diff": 1e-4,
        },
        "human_promotion_policy": {
            "required": True,
            "programmatic_override_forbidden": True,
            "initial_status": "DESIGN_LOCKED",
        },
    }
    gov["governance_lock_sha256"] = hashlib.sha256(
        json.dumps(gov, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (out_dir / "governance_and_consent_lock.json").write_text(
        json.dumps(gov, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return gov
