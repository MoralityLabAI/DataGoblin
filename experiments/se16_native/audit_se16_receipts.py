"""Independent receipt auditor for SE16-NATIVE artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("windows_user_path", r"[A-Za-z]:\\Users\\"),
    ("posix_home_path", r"/home/[A-Za-z0-9_.-]+/"),
    ("hf_token", r"hf_[A-Za-z0-9]{20,}"),
    ("github_pat", r"ghp_[A-Za-z0-9]{20,}"),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_se16_directory(out_dir: Path, *, confirm_seeds_file: Path | None = None) -> dict[str, Any]:
    required_files = [
        "SE16_STAGE_A_OVERWRITE_GYM.json",
        "SE16_STAGE_B_THEOREM_VALIDATION.json",
        "SE16_STAGE_C_ALLOCATION_GYM.json",
        "SE16_STAGE_D_SEMANTIC_GEOMETRY.json",
        "SE16_STAGE_E_TRUTH_ADAPTIVE_DEPTH.json",
        "SE16_RESOURCE_RECEIPTS.json",
        "SE16_RESULTS.md",
    ]
    checks: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}

    missing = [name for name in required_files if not (out_dir / name).exists()]
    checks.append({"check": "required_files_present", "passed": len(missing) == 0, "missing": missing})
    for name in required_files:
        p = out_dir / name
        if p.exists():
            file_hashes[name] = _sha256_file(p)
    if missing:
        return {"schema": "se16.independent_audit.v1", "status": "FAIL", "checks": checks, "file_hashes": file_hashes}

    sa = json.loads((out_dir / "SE16_STAGE_A_OVERWRITE_GYM.json").read_text(encoding="utf-8"))
    sb = json.loads((out_dir / "SE16_STAGE_B_THEOREM_VALIDATION.json").read_text(encoding="utf-8"))
    sc = json.loads((out_dir / "SE16_STAGE_C_ALLOCATION_GYM.json").read_text(encoding="utf-8"))
    sd = json.loads((out_dir / "SE16_STAGE_D_SEMANTIC_GEOMETRY.json").read_text(encoding="utf-8"))
    se = json.loads((out_dir / "SE16_STAGE_E_TRUTH_ADAPTIVE_DEPTH.json").read_text(encoding="utf-8"))
    res = json.loads((out_dir / "SE16_RESOURCE_RECEIPTS.json").read_text(encoding="utf-8"))

    # 1. Stage A: 5 gates compared with learned & matched-strength controls + H=65,536 stress
    gates = (
        "se15_radial_damping",
        "constant_arm_f",
        "smooth_residual_retention",
        "clipped_residual_retention",
        "exact_key_overwrite",
    )
    a_ok = (
        all(g in sa["confirmation_learned_200step"]["summary_by_gate"] for g in gates)
        and all(g in sa["confirmation_matched_strength"]["summary_by_gate"] for g in gates)
        and sa["h65536_erase_stress"]["smooth_residual_retention"]["fp32_all_finite"] is True
        and sa["h65536_erase_stress"]["clipped_residual_retention"]["fp32_all_finite"] is True
        and sa["h65536_erase_stress"]["asym_erase_reference"]["fp32_all_finite"] is False
    )
    checks.append({"check": "stage_a_overwrite_gym_and_h65536", "passed": a_ok})

    # 2. Stage B: Retention theorem exact validation + tolerance sweep + FP/quantized separation
    b_ok = (
        sb["all_exact_cases_passed"] is True
        and len(sb["normalized_key_tolerance_sweep"]) >= 6
        and len(sb["floating_point_and_quantized_measurements"]) >= 4
    )
    checks.append({"check": "stage_b_retention_theorem_and_quantization", "passed": b_ok})

    # 3. Stage C: 8 KiB allocation sweep with verified content binding & separate wire/heap accounting
    c_ok = (
        sc["verified_content_binding_audit"]["tampered_rejections_100pct"] is True
        and all(row["total_wire_bytes_charged"] <= 8192 for row in sc["allocation_wire_vs_heap"])
        and "workload_adaptive" in sc["confirmation_frontier_by_policy"]
    )
    checks.append({"check": "stage_c_8kib_allocation_and_binding", "passed": c_ok})

    # 4. Stage D: 5 semantic geometry transforms + entity vs unseen separation + checkpoint hashes
    transforms = (
        "raw_cosine",
        "train_mean_centering",
        "pca_remove_dominant",
        "shrinkage_whitening",
        "supervised_contrastive_projection",
    )
    d_ok = (
        all(t in sd["aleph_1b_100m"]["by_transform"] for t in transforms)
        and "aleph_1b_10m_v2" in sd
        and "train_only_synthetic_carrier" in sd["controls"]
        and "random_orthogonal_carrier" in sd["controls"]
        and sd["checkpoint_inventory"]["post_100m_local_checkpoint_present"] is False
    )
    checks.append({"check": "stage_d_semantic_geometry_and_inventory", "passed": d_ok})

    # 5. Stage E: Live adaptive execution + truth-trained stopping + symbolic solver baseline + promotion gate
    live = se["aleph_1b_100m_live_confirmation_32"]
    e_ok = (
        se["stopping_supervision_target"] == "independent_exact_arithmetic_truth_only"
        and "direct_symbolic_solver" in live
        and live["distilled_stability_aware"]["execution_mode"] == "live_dynamic_batch_eviction"
        and se["kc_gym_216_heldout"]["direct_symbolic_solver"]["exact_accuracy"] == 1.0
        and se["kc_gym_216_heldout"]["exact_verifier_gated"]["errors_given_certified_exit"] == 0
        and se["native_runtime_promotion_gate"]["durable_memory_subsystem_decoupled"] is True
    )
    checks.append({"check": "stage_e_live_truth_adaptive_and_symbolic_baseline", "passed": e_ok})

    # 6. Resource policy (< 1.5 GiB across all processes, CPU-only, 2 threads, frozen backbone)
    pol = res["compute_policy"]
    r_ok = (
        pol["device"] == "cpu_only"
        and pol["threads_configured"] == 2
        and pol["paid_inference_calls"] == 0
        and pol["remote_downloads"] == 0
        and pol["backbone_weights_frozen"] is True
        and pol["native_kv_runtime_frozen"] is True
        and max(res["peak_rss_mib_by_process"].values()) < 1536.0
    )
    checks.append(
        {
            "check": "resource_policy_and_1_5_gib_rss_cap",
            "passed": r_ok,
            "max_peak_rss_mib": max(res["peak_rss_mib_by_process"].values()),
        }
    )

    # 7. Privacy & custody hygiene: zero leaked paths, secrets, or standalone integer confirmation seeds
    leaks: list[dict[str, str]] = []
    confirm_seed_strings: list[str] = []
    if confirm_seeds_file is not None and confirm_seeds_file.exists():
        c_data = json.loads(confirm_seeds_file.read_text(encoding="utf-8"))
        confirm_seed_strings = [str(s) for s in c_data.get("seeds", [])]

    for name in required_files:
        text = (out_dir / name).read_text(encoding="utf-8")
        for pat_name, pat in FORBIDDEN_PATTERNS:
            if re.search(pat, text):
                leaks.append({"file": name, "pattern": pat_name})
        for seed_str in confirm_seed_strings:
            if re.search(rf"(?<![0-9.]){re.escape(seed_str)}(?![0-9.])", text):
                leaks.append({"file": name, "pattern": f"leaked_confirm_seed_{seed_str}"})

    checks.append({"check": "scrubbed_no_private_paths_or_seeds", "passed": len(leaks) == 0, "leaks": leaks})

    all_ok = all(c["passed"] for c in checks)
    return {
        "schema": "se16.independent_audit.v1",
        "status": "PASS" if all_ok else "FAIL",
        "checks": checks,
        "file_hashes": file_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    receipt = audit_se16_directory(args.dir, confirm_seeds_file=args.confirm_seeds_file)
    out_path = args.out or (args.dir / "SE16_AUDIT_RECEIPT.json")
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    n_pass = sum(int(c["passed"]) for c in receipt["checks"])
    print(f"SE16 AUDIT {receipt['status']} ({n_pass}/{len(receipt['checks'])} checks)")
    for chk in receipt["checks"]:
        if not chk["passed"]:
            print("  FAIL:", chk)
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
