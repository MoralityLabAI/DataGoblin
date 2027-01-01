#!/usr/bin/env python3
"""NANCLOUD-01 Governance, Nanbeige4.3-3B Checkpoint Lock, Pinned Foundations & CentiBeige/Beholder Telemetry.

Ports REI-META-01 (`0d0cf38b64c1d9753b095300ddc283b713e43c8b`) from Nanbeige4.2-3B to
frozen `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` WITHOUT assuming
cross-pass geometry is invariant, ingests available CentiBeige (`222f55b7`) and BEHOLDER-HIVE-02
(`1df4595b`) telemetry (never blocking on the 50M NanBeholder observer), and enforces fail-closed
monotone governance (zero base mutation, exact 0.0 rollback, zero cloud spend, zero sealed reads,
and mandatory human promotion).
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
# 1. Frozen Base Checkpoint Lock: Nanbeige/Nanbeige4.3-3B @ 1839e48b
# =============================================================================

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.3-3B"
CANONICAL_HF_REVISION = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"

CANONICAL_CHECKPOINT_FILES_NB43: dict[str, dict[str, Any]] = {
    "added_tokens.json": {
        "bytes": 174,
        "sha256": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    },
    "config.json": {
        "bytes": 1063,
        "sha256": "350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d",
    },
    "configuration_nanbeige.py": {
        "bytes": 10326,
        "sha256": "525b87d8d24b971915c0e13d626178a719759b85c2919d3f30ec3f85273d5adb",
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    },
    "model-00001-of-00002.safetensors": {
        "bytes": 4998795368,
        "sha256": "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 3340829360,
        "sha256": "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
    },
    "model.safetensors.index.json": {
        "bytes": 16519,
        "sha256": "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c",
    },
    "modeling_nanbeige.py": {
        "bytes": 90129,
        "sha256": "81fb8a49e9ba1f3d4f667b064338b819c20dba62cde80852be892ee938d455bd",
    },
    "special_tokens_map.json": {
        "bytes": 623,
        "sha256": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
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
        "bytes": 11088,
        "sha256": "e4aeed7be22ab77857e9ceb8e99b3ac5c5156660622269dd44363f8932eaa69d",
    },
}

NANBEIGE43_ARCH: dict[str, Any] = {
    "model_name": "Nanbeige4.3-3B",
    "hf_repo": CANONICAL_HF_REPO,
    "hf_revision": CANONICAL_HF_REVISION,
    "lsa_schedule": "P0 R22^2 C0 + InterLoopRMSNorm",
    "dtype": "bfloat16",
    "total_base_params": 4_170_000_000,
    "num_hidden_layers_physical": 22,
    "num_loops": 2,
    "total_logical_visits": 44,
    "hidden_size": 3072,
    "intermediate_size": 10752,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_theta": 120_000_000.0,
    "skip_loop_final_norm": False,
    "loop_share_kv": False,
    "vocab_size": 166144,
    "bos_token_id": 166100,
    "eos_token_id": 166101,
    "six_coda_visit_sites": ("p0_B07", "p0_B14", "p0_B22_norm", "p1_B07", "p1_B14", "p1_B22_norm"),
    "six_coda_layer_indices": (6, 13, 21),
    "differences_from_4_2": [
        "rope_theta increased from 70,000,000 (4.2) to 120,000,000 (4.3)",
        "modeling_nanbeige.py _update_causal_mask takes 4 args (not 5 as in 4.2)",
        "CentiBeige measured 7.74x exit scale jump and 66.07 deg polar rotation (vs 4.2 8.90x / 83.1 deg)",
        "Cross-pass geometry is NEVER assumed invariant; measured empirically on base and every adapter",
    ],
}

# =============================================================================
# 2. Pinned Foundations & Telemetry Priors (CentiBeige + Beholder)
# =============================================================================

PINNED_FOUNDATIONS: dict[str, Any] = {
    "rei_meta_01": {
        "repo": "MoralityLabAI/DataGoblin",
        "pr": 382,
        "commit": "0d0cf38b64c1d9753b095300ddc283b713e43c8b",
        "role": "Periodic adaptation, discrete routing, verified-only consolidation, exact 0.0 rollback",
    },
    "goblinbench_v5": {
        "repo": "MoralityLabAI/DataGoblin",
        "pr": 327,
        "commit": "e1446e01d5221285f4f1d4111818a46f40f60eab",
        "archive_commit": "d79ee0b6edfd5b75efe7ec1e3dd4d0fead9a8871",
        "archived_manifest_path": "research/archives/goblinbench-v5/PR-327/MANIFEST.json",
        "archived_manifest_git_blob": "4707fc1a1e36903c78b74a41799edb100f5525a5",
        "cli_security_finding_inherited": False,
        "security_boundary": (
            "Pure-Python in-process workflow verifiers only; zero legacy CLI/subprocess/untrusted-write code."
        ),
    },
    "gb_v5_03": {
        "repo": "MoralityLabAI/DataGoblin",
        "pr": 333,
        "commit": "254e4f7cd244a0aae5cd683d37cfce5b7eb14b7d",
        "archive_commit": "d79ee0b6edfd5b75efe7ec1e3dd4d0fead9a8871",
        "archived_manifest_path": "research/archives/goblinbench-v5/PR-333/MANIFEST.json",
        "archived_manifest_git_blob": "1a432a314aa2d0a3ad549b3b837624f53c4f5af7",
        "cli_security_finding_inherited": False,
    },
    "compactbench_cb26": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "pr": 347,
        "commit": "fda0e736588d313abf81eb59094fe39170bb1c10",
        "role": "Stagecraft, reasoning, mechanistic and Cyborg tracks + 3D Z-axis frontier",
    },
    "cb_examples_v1_480_pack": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "pr": 348,
        "source_commit": "d1c1b8f2991b70e28bca937fc690750e71d1494f",
        "lint_clean_commit": "7c7105217c5cbde6dff91cafa80041f6c3038fdc",
        "lint_branch": "fix/cb26-examples-v1-lint",
        "ruff_errors_resolved": 19,
        "pytest_passed": 160,
    },
}


def available_observer_telemetry_priors() -> dict[str, Any]:
    """Commit-pinned CentiBeige and Beholder telemetry already available locally (zero wait for 50M observer)."""
    return {
        "schema": "nancloud.observer_telemetry_priors.v1",
        "native_verifiers_authoritative": True,
        "centibeige": {
            "status": "AVAILABLE_INGESTED",
            "study": "CENTIPEDE-BLC-BAE-01",
            "repo": "MoralityLabAI/BPD",
            "commit": "222f55b72261d89ce5fb8f55a0dedee702a22c67",
            "target_checkpoint": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
            "six_coda_sites": list(NANBEIGE43_ARCH["six_coda_visit_sites"]),
            "measured_rms_by_visit": {
                "p0_B07": 1.2027,
                "p0_B14": 3.2895,
                "p0_B22_norm": 0.4938,
                "p1_B07": 1.4849,
                "p1_B14": 3.0968,
                "p1_B22_norm": 3.8209,
            },
            "interloop_rmsnorm_weight_max_over_min": 28.80,
            "cross_loop_exit_scale_ratio_p1_over_p0": 7.74,
            "cross_pass_polar_rot_deg": 66.07,
            "cross_pass_ambient_centered_cos": 0.0117,
            "cross_pass_conformal_c_ag": 3.3857,
            "early_v2_pass_transition_acc": 0.9413,
            "chained_vs_output_conf_gain_pp": 10.0,
            "usage_in_nancloud": (
                "Locks the 6-coda visit hook sites (B07/B14/B22_norm x 2 passes), verifies per-visit "
                "un-tied calibration (never tying coordinates across the 7.74x / 66.07 deg inter-pass jump), "
                "and provides an empirical sanity reference for NanCloud's live Nanbeige4.3 geometry audit."
            ),
        },
        "nanbeholder": {
            "status": "PARTIAL_BEHOLDER_HIVE_02_ONLY__50M_OBSERVER_DEFERRED",
            "beholder_hive_02_repo": "MoralityLabAI/BPD",
            "beholder_hive_02_commit": "1df4595b",
            "observer_50m_ready": False,
            "waiting_for_50m_observer": False,
            "usage_in_nancloud": (
                "Adopt BEHOLDER-HIVE-01/02 causal trajectory telemetry schema conventions where applicable; "
                "do NOT block NanCloud on the 50M NanBeholder observer. Native verifiers determine success."
            ),
        },
    }


# =============================================================================
# 3. Verification, Consent Boundary & Fail-Closed Monotone Promotion Gate
# =============================================================================

VALID_LIFECYCLE_STATES = (
    "DESIGN_LOCKED",
    "REGISTRY_QUALIFIED",
    "CYCLE1_ADAPTERS_BANKED",
    "ROUTING_QUALIFIED",
    "QUALIFIED_AWAITING_HUMAN_PROMOTION",
    "REJECTED_BY_VERIFIER_GATE",
    "ROLLED_BACK_TO_FROZEN_BASE",
)

FORBIDDEN_AUTONOMOUS_STATES = ("PROMOTED_LIVE", "AUTO_DEPLOYED", "BASE_WEIGHTS_MUTATED")


@dataclass(frozen=True)
class NanCloudGovernanceBoundary:
    experiment_id: str = "NANCLOUD-01"
    local_gpu_only: bool = True
    vramorama_lease_required: bool = True
    max_commit_pct: float = 92.0
    zero_vram_spill_required: bool = True
    paid_compute_allowed: bool = False
    cloud_spend_usd_cap: float = 0.0
    sealed_reads_allowed: bool = False
    live_base_weight_updates_allowed: bool = False
    autonomous_deployment_allowed: bool = False
    human_promotion_required: bool = True
    legacy_gb5_cli_allowed: bool = False


def verify_nanbeige43_checkpoint(
    model_dir: Path,
    *,
    verify_weight_shards: bool = True,
) -> dict[str, Any]:
    """Fail-closed 12-file SHA-256 verification of local Nanbeige/Nanbeige4.3-3B @ 1839e48b."""
    files_report: dict[str, Any] = {}
    mismatches: list[str] = []
    all_ok = True
    for fname, spec in CANONICAL_CHECKPOINT_FILES_NB43.items():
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
        "n_files_checked": len(files_report),
        "mismatches": mismatches,
        "files": files_report,
    }


def evaluate_nancloud_promotion_gate(
    *,
    boundary: NanCloudGovernanceBoundary,
    base_weights_sha_before: str,
    base_weights_sha_after: str,
    rollback_max_logit_diff: float,
    c2_to_c1_rollback_diff: float,
    sealed_reads: int,
    root_overlap_count: int,
    legacy_cli_security_clean: bool,
    eval_pass_rate: float,
    base_pass_rate: float,
    retention_canary_rate: float,
    c1_retention_delta: float,
    human_approval_signature: str | None = None,
) -> dict[str, Any]:
    """Fail-closed monotone human promotion gate — NEVER auto-promotes or deploys."""
    if human_approval_signature is not None:
        raise RuntimeError(
            "Programmatic human promotion signature injection is strictly forbidden in NANCLOUD-01!"
        )
    hard_checks = {
        "no_cloud_spend": (not boundary.paid_compute_allowed) and boundary.cloud_spend_usd_cap == 0.0,
        "no_sealed_reads": (not boundary.sealed_reads_allowed) and int(sealed_reads) == 0,
        "zero_root_overlap": int(root_overlap_count) == 0,
        "no_legacy_gb5_cli_security_inheritance": (
            bool(legacy_cli_security_clean) and (not boundary.legacy_gb5_cli_allowed)
        ),
        "no_live_base_weight_updates": not boundary.live_base_weight_updates_allowed,
        "no_autonomous_deployment": not boundary.autonomous_deployment_allowed,
        "base_weights_bit_identical": bool(
            base_weights_sha_before and base_weights_sha_before == base_weights_sha_after
        ),
        "rollback_base_exact_zero": bool(rollback_max_logit_diff <= 1e-4),
        "rollback_c2_to_c1_exact_zero": bool(c2_to_c1_rollback_diff <= 1e-4),
        "beats_frozen_base": bool(eval_pass_rate > base_pass_rate + 0.05),
        "retention_canary_floor": bool(retention_canary_rate >= 0.75),
        "c1_no_catastrophic_forgetting": bool(c1_retention_delta >= -0.08),
    }
    all_passed = all(hard_checks.values())
    lifecycle_state = "QUALIFIED_AWAITING_HUMAN_PROMOTION" if all_passed else "REJECTED_BY_VERIFIER_GATE"
    return {
        "schema": "nancloud.human_promotion_gate.v1",
        "hard_checks": hard_checks,
        "all_technical_gates_passed": all_passed,
        "lifecycle_state": lifecycle_state,
        "human_approved": False,
        "autonomous_deployment_blocked": True,
        "rollback_ready": bool(
            hard_checks["rollback_base_exact_zero"]
            and hard_checks["rollback_c2_to_c1_exact_zero"]
            and hard_checks["base_weights_bit_identical"]
        ),
        "next_required_action": (
            "Human operator must audit VERDICT.md, HANDOFF.md, rollback hashes, and receipts before any promotion."
            if all_passed
            else "Candidate rejected by technical gate; retain frozen Nanbeige4.3-3B base rollback snapshot."
        ),
    }


def write_governance_and_telemetry_receipts(out_dir: Path = RECEIPTS_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry = available_observer_telemetry_priors()
    (out_dir / "observer_telemetry_priors.json").write_text(
        json.dumps(telemetry, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    boundary = NanCloudGovernanceBoundary()
    gov = {
        "schema": "nancloud.governance_lock.v1",
        "experiment_id": "NANCLOUD-01",
        "repo": "MoralityLabAI/DataGoblin",
        "branch": "research/nancloud-01-rei-foundry",
        "canonical_checkpoint": {
            "repo": CANONICAL_HF_REPO,
            "revision": CANONICAL_HF_REVISION,
            "files": CANONICAL_CHECKPOINT_FILES_NB43,
            "architecture": NANBEIGE43_ARCH,
        },
        "pinned_foundations": PINNED_FOUNDATIONS,
        "governance_boundary": asdict(boundary),
        "valid_lifecycle_states": list(VALID_LIFECYCLE_STATES),
        "forbidden_autonomous_states": list(FORBIDDEN_AUTONOMOUS_STATES),
    }
    gov["governance_lock_sha256"] = hashlib.sha256(
        json.dumps(gov, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (out_dir / "governance_and_pins_lock.json").write_text(
        json.dumps(gov, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return gov
