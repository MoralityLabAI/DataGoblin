#!/usr/bin/env python3
"""Offline Receipt Integrity, Governance, Rollback & Leak Verifier for REI-META-01.

Run pre-GPU (`python verify_rei_meta_01.py`) to verify the CPU design lock, or post-GPU
(`python verify_rei_meta_01.py --final`) to verify all live pilot receipts, base-weight
immutability, exact `0.0` rollback parity, qualified-only consolidation, human promotion
gate enforcement, and zero weight/secret/local-path leakage in tracked repository artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"

_FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"D:\\models\\", re.IGNORECASE),
    re.compile(r"D:/models/", re.IGNORECASE),
    re.compile(r"D:\\rei_meta_01_cache", re.IGNORECASE),
    re.compile(r"D:/rei_meta_01_cache", re.IGNORECASE),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
)


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _scan_text_for_leaks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    hits: list[str] = []
    for pat in _FORBIDDEN_TEXT_PATTERNS:
        if pat.search(text):
            hits.append(f"{path.name}: matched forbidden pattern {pat.pattern!r}")
    return hits


def verify_rei_meta_01(final_mode: bool = False) -> dict[str, Any]:
    errors: list[str] = []

    # 1. Verify no model/adapter binary weight files were placed in tracked repo directory
    for ext in ("*.pt", "*.pth", "*.safetensors", "*.bin", "*.gguf"):
        for found in HERE.rglob(ext):
            errors.append(f"Forbidden binary weight file in repo: {found.relative_to(HERE)}")

    # 2. Verify PREREGISTRATION.json self-hash and pre-GPU receipt SHAs
    prereg_path = HERE / "PREREGISTRATION.json"
    if not prereg_path.exists():
        errors.append("Missing PREREGISTRATION.json")
        return {"ok": False, "errors": errors}

    prereg = _load_json(prereg_path)
    recorded_self_sha = prereg.get("preregistration_sha256")
    prereg_copy = {k: v for k, v in prereg.items() if k != "preregistration_sha256"}
    recomputed_self_sha = hashlib.sha256(
        json.dumps(prereg_copy, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if recorded_self_sha != recomputed_self_sha:
        errors.append(
            f"PREREGISTRATION.json self-SHA mismatch: recorded={recorded_self_sha} vs {recomputed_self_sha}"
        )

    for fname, expected_sha in prereg.get("locked_receipt_sha256s", {}).items():
        fp = RECEIPTS / fname
        if not fp.exists():
            errors.append(f"Missing locked pre-GPU receipt: {fname}")
        elif _file_sha256(fp) != expected_sha:
            errors.append(f"Receipt SHA mismatch for {fname}")

    # 3. Verify governance lock & readout-blind calibration gold-stripping
    gov = _load_json(RECEIPTS / "governance_and_consent_lock.json")
    consent = gov.get("consent_and_resource_boundary", {})
    for flag in (
        "paid_compute_allowed",
        "silico_launch_allowed",
        "live_base_weight_updates_allowed",
        "autonomous_deployment_allowed",
    ):
        if consent.get(flag) is not False:
            errors.append(f"Governance violation: {flag} is not False")
    if consent.get("human_promotion_required") is not True:
        errors.append("Governance violation: human_promotion_required is not True")

    cal_blind = _load_json(RECEIPTS / "calibration_readout_blind.json")
    if cal_blind.get("gold_labels_stripped") is not True:
        errors.append("calibration_readout_blind.json must declare gold_labels_stripped=True")
    for item in cal_blind.get("items", []):
        for forbidden_key in ("gt_label", "gt_answer", "target_label"):
            if forbidden_key in item:
                errors.append(f"Gold label key {forbidden_key!r} leaked into calibration_readout_blind.json")

    # 4. Scan all JSON receipts & markdown docs for local paths or secrets
    scan_targets = [*RECEIPTS.glob("*.json"), prereg_path]
    for md_name in ("VERDICT.md", "HANDOFF.md"):
        md_p = HERE / md_name
        if md_p.exists():
            scan_targets.append(md_p)
    for tgt in scan_targets:
        errors.extend(_scan_text_for_leaks(tgt))

    checks_summary: dict[str, Any] = {
        "preregistration_sha256": recorded_self_sha,
        "pre_gpu_receipts_verified": len(prereg.get("locked_receipt_sha256s", {})),
        "final_mode": final_mode,
    }

    if final_mode:
        required_pilot = (
            "pilot_phase0_gates_and_rollback.json",
            "pilot_phase1_visit_calibration.json",
            "pilot_phase2_cycle1_adapters.json",
            "pilot_phase3_routing_tournament.json",
            "pilot_phase4_consolidation_and_cycle2.json",
            "adapter_provenance_manifest.json",
        )
        for rf in required_pilot:
            if not (RECEIPTS / rf).exists():
                errors.append(f"Missing required live pilot receipt: {rf}")
        for md_name in ("VERDICT.md", "HANDOFF.md"):
            if not (HERE / md_name).exists():
                errors.append(f"Missing required handoff report: {md_name}")

        if not errors:
            p0 = _load_json(RECEIPTS / "pilot_phase0_gates_and_rollback.json")
            p1 = _load_json(RECEIPTS / "pilot_phase1_visit_calibration.json")
            p2 = _load_json(RECEIPTS / "pilot_phase2_cycle1_adapters.json")
            p3 = _load_json(RECEIPTS / "pilot_phase3_routing_tournament.json")
            p4 = _load_json(RECEIPTS / "pilot_phase4_consolidation_and_cycle2.json")

            if p0.get("checkpoint_lock", {}).get("all_files_verified") is not True:
                errors.append("Phase 0 checkpoint_lock not verified")
            if p0.get("dtype") != "bfloat16":
                errors.append(f"Phase 0 dtype must be bfloat16, got {p0.get('dtype')}")
            if p0.get("rollback_max_logit_diff") != 0.0:
                errors.append(f"Phase 0 rollback_max_logit_diff != 0.0 ({p0.get('rollback_max_logit_diff')})")
            if p0.get("vramorama_gate", {}).get("spill_mib", 0) != 0:
                errors.append("Phase 0 reported non-zero VRAM spill")

            if p1.get("readout_blind_fit") is not True:
                errors.append("Phase 1 visit calibration was not readout-blind")

            if p2.get("base_weights_bit_identical") is not True:
                errors.append("Phase 2 base weights mutated")
            if p2.get("post_train_rollback_max_logit_diff") != 0.0:
                errors.append("Phase 2 post-train rollback diff != 0.0")

            if p3.get("supervision_readout_recovery_used") is not False:
                errors.append("Phase 3 meta-guide must not use readout recovery supervision")

            if p4.get("consolidation_filter_qualified_only") is not True:
                errors.append("Phase 4 consolidation must be strictly qualified-only (West AND South)")
            if p4.get("base_weights_sha_before") != p4.get("base_weights_sha_after"):
                errors.append("Phase 4 base weights SHA changed across pilot!")
            if p4.get("final_rollback_max_logit_diff") != 0.0:
                errors.append("Phase 4 final rollback diff != 0.0")

            gate = p4.get("human_promotion_gate", {})
            if gate.get("human_approved") is not False:
                errors.append("Phase 4 human_promotion_gate must keep human_approved=False")
            if gate.get("autonomous_deployment_blocked") is not True:
                errors.append("Phase 4 human_promotion_gate must keep autonomous_deployment_blocked=True")

            checks_summary["phase0_rollback_diff"] = p0.get("rollback_max_logit_diff")
            checks_summary["phase4_base_identical"] = (
                p4.get("base_weights_sha_before") == p4.get("base_weights_sha_after")
            )
            checks_summary["human_gate_state"] = gate.get("lifecycle_state")

    return {"ok": len(errors) == 0, "errors": errors, "summary": checks_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify REI-META-01 receipts and governance invariants.")
    parser.add_argument("--final", action="store_true", help="Verify complete post-GPU pilot receipts & handoff.")
    args = parser.parse_args()
    res = verify_rei_meta_01(final_mode=args.final)
    print(json.dumps(res, indent=2, sort_keys=True))
    if not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
