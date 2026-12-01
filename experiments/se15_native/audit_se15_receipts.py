"""Independent receipt auditor for SE15-NATIVE artifacts."""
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


def audit_se15_directory(out_dir: Path, *, confirm_seeds_file: Path | None = None) -> dict[str, Any]:
    required_files = [
        "SE15_STAGE_A_BOUNDARIES.json",
        "SE15_STAGE_B_FACTORIAL.json",
        "SE15_STAGE_C_RADIAL_GATE.json",
        "SE15_STAGE_D_SEMANTIC.json",
        "SE15_STAGE_E_ADAPTIVE_DEPTH.json",
        "SE15_RESOURCE_RECEIPTS.json",
        "SE15_RESULTS.md",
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
        return {"schema": "se15.independent_audit.v1", "status": "FAIL", "checks": checks, "file_hashes": file_hashes}

    sa = json.loads((out_dir / "SE15_STAGE_A_BOUNDARIES.json").read_text(encoding="utf-8"))
    sb = json.loads((out_dir / "SE15_STAGE_B_FACTORIAL.json").read_text(encoding="utf-8"))
    sc = json.loads((out_dir / "SE15_STAGE_C_RADIAL_GATE.json").read_text(encoding="utf-8"))
    sd = json.loads((out_dir / "SE15_STAGE_D_SEMANTIC.json").read_text(encoding="utf-8"))
    se = json.loads((out_dir / "SE15_STAGE_E_ADAPTIVE_DEPTH.json").read_text(encoding="utf-8"))
    res = json.loads((out_dir / "SE15_RESOURCE_RECEIPTS.json").read_text(encoding="utf-8"))

    # 1. Stage A: SE14 reproduction & strict unseen CausalSwitches boundary
    a_ok = (
        sa["se14_repro_audit_status"] == "PASS"
        and sa["unseen_causal_switches_development"]["unseen_eval_answers_inserted_into_memory"] is False
        and sa["unseen_causal_switches_confirmation"]["unseen_eval_answers_inserted_into_memory"] is False
    )
    checks.append({"check": "stage_a_se14_repro_and_unseen_boundary", "passed": a_ok})

    # 2. Stage B: Actual packed serialization <= budget & roundtrip verified
    p4 = sb["packed_serialization_measurements"]["budget_4096"]
    p8 = sb["packed_serialization_measurements"]["budget_8192"]
    b_ok = (
        p4["roundtrip_verified"] is True
        and p8["roundtrip_verified"] is True
        and p4["packed_serialized_bytes_full"] <= 4096
        and p8["packed_serialized_bytes_full"] <= 8192
        and all(str(n) in sb["confirmation"]["by_record_count"] for n in (12, 39, 78, 156))
    )
    checks.append({"check": "stage_b_packed_serialization_and_sweep", "passed": b_ok})

    # 3. Stage C: Radial gate analytical derivative validation (jacrev + FD) & <= alpha bound & H=65536 finite
    c_ok = (
        sc["derivative_validation"]["all_passed"] is True
        and sc["derivative_validation"]["all_satisfy_le_alpha"] is True
        and sc["h65536_erase_only_stress"]["radial_residual_gate"]["fp32_all_finite"] is True
        and sc["h65536_erase_only_stress"]["radial_residual_gate"]["max_local_jacobian_gain"] <= 1.0 + 1e-6
        and sc["confirmation_200step"]["summary_by_gate"]["radial_residual_gate"]["all_finite_all_horizons"] is True
        and sc["confirmation_200step"]["summary_by_gate"]["radial_residual_gate"]["max_full_jacobian_gain_max"]
        <= 1.0 + 1e-5
    )
    checks.append({"check": "stage_c_radial_gate_proof_and_h65536_stress", "passed": c_ok})

    # 4. Stage D: Disjoint real Aleph semantic transfer + KC-GYM exact checker
    kc = sd["kc_gym_exact_checker_audit"]
    d_ok = (
        kc["smoke_passed"] is True
        and kc["admitted_verified_answers"] == kc["total_tasks"]
        and "real_frozen_aleph_100m" in sd["representations"]
        and "train_only_synthetic_carrier" in sd["representations"]
        and "random_orthogonal_carrier" in sd["representations"]
    )
    checks.append({"check": "stage_d_semantic_transfer_and_kc_gym", "passed": d_ok})

    # 5. Stage E: Zero extra backbone passes at inference & task correctness reported separately from R=4 agreement
    conf_e = se["confirmation_aleph_math_32"]
    e_ok = (
        all(row["extra_backbone_passes_at_inference"] == 0 for row in conf_e.values())
        and all("task_exact_correctness" in row and "agreement_with_r4" in row for row in conf_e.values())
        and se["kc_gym_exact_verifier_heldout_72"]["errors_given_certified_exit"] == 0
    )
    checks.append({"check": "stage_e_zero_extra_pass_and_separate_correctness", "passed": e_ok})

    # 6. Resource policy (< 1.5 GiB peak RSS across both processes, CPU-only, 2 threads, frozen backbone)
    pol = res["compute_policy"]
    r_ok = (
        pol["device"] == "cpu_only"
        and pol["threads_configured"] == 2
        and pol["paid_inference_calls"] == 0
        and pol["remote_downloads"] == 0
        and pol["backbone_weights_frozen"] is True
        and pol["native_kv_runtime_frozen"] is True
        and res["extraction_peak_rss_mib"] < 1536.0
        and res["campaign_peak_rss_mib"] < 1536.0
    )
    checks.append(
        {
            "check": "resource_policy_and_1_5_gib_rss_cap",
            "passed": r_ok,
            "extraction_peak_rss_mib": res["extraction_peak_rss_mib"],
            "campaign_peak_rss_mib": res["campaign_peak_rss_mib"],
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
        "schema": "se15.independent_audit.v1",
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

    receipt = audit_se15_directory(args.dir, confirm_seeds_file=args.confirm_seeds_file)
    out_path = args.out or (args.dir / "SE15_AUDIT_RECEIPT.json")
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    n_pass = sum(int(c["passed"]) for c in receipt["checks"])
    print(f"SE15 AUDIT {receipt['status']} ({n_pass}/{len(receipt['checks'])} checks)")
    for chk in receipt["checks"]:
        if not chk["passed"]:
            print("  FAIL:", chk)
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
