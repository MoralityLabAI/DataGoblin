"""Independent receipt auditor for SE14-NATIVE artifacts."""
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


def audit_se14_directory(out_dir: Path, *, confirm_seeds_file: Path | None = None) -> dict[str, Any]:
    required_files = [
        "SE14_QUALIFICATION.json",
        "SE14_MEMORY_TRAINING.json",
        "SE14_STABILITY_JACOBIAN.json",
        "SE14_HALTING_KC_GYM.json",
        "SE14_RESOURCE_RECEIPTS.json",
        "SE14_RESULTS.md",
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
        return {"schema": "se14.independent_audit.v1", "status": "FAIL", "checks": checks, "file_hashes": file_hashes}

    qual = json.loads((out_dir / "SE14_QUALIFICATION.json").read_text(encoding="utf-8"))
    mem = json.loads((out_dir / "SE14_MEMORY_TRAINING.json").read_text(encoding="utf-8"))
    stab = json.loads((out_dir / "SE14_STABILITY_JACOBIAN.json").read_text(encoding="utf-8"))
    halt = json.loads((out_dir / "SE14_HALTING_KC_GYM.json").read_text(encoding="utf-8"))
    res = json.loads((out_dir / "SE14_RESOURCE_RECEIPTS.json").read_text(encoding="utf-8"))

    # 1. Native parity & SE13 reproduction
    parity_ok = (
        qual["se13_repro"]["audit_status"] == "PASS"
        and qual["se13_repro"]["fixture_65536_passed"] is True
        and qual["aleph_extraction"]["native_r2_parity_passed"] is True
        and qual["aleph_extraction"]["all_hidden_finite"] is True
    )
    checks.append({"check": "qualification_and_native_parity", "passed": parity_ok})

    # 2. Persistent state budget <= 8,192 B across all arms & separate param/optimizer accounting
    acct = mem["memory_accounting_by_arm"]
    budget_ok = all(
        row["total_persistent_state_bytes"] <= 8192
        and row["trainable_param_bytes_fp32"] > 0
        and row["adamw_optimizer_state_bytes_fp32"] == 2 * row["trainable_param_bytes_fp32"]
        for row in acct.values()
    )
    hyb_ok = (
        acct["arm_f_hybrid_int8"]["plastic_state_bytes"] == 4096
        and acct["arm_f_hybrid_int8"]["durable_cache_bytes"] <= 4096
        and "durable_cache_breakdown" in acct["arm_f_hybrid_int8"]
    )
    checks.append({"check": "persistent_byte_budget_and_accounting", "passed": budget_ok and hyb_ok})

    # 3. Zero nonfinite confirmation roots for admissible candidates across H=1024..8192
    conf_eval = mem["confirmation_horizon_eval"]
    admissible = ("existing_scalar_aligned", "arm_f_plastic_only", "arm_f_hybrid_int8")
    finite_ok = all(
        conf_eval[arm]["nonfinite_roots_any_horizon"] == 0
        for arm in admissible
    )
    checks.append({"check": "zero_nonfinite_confirmation_admissible_arms", "passed": finite_ok})

    # 4. Zero unauthorized ResearchMembrane admissions
    mem_sec = mem["confirmation_membrane_audit"]
    membrane_ok = (
        mem_sec["total_false_admissions"] == 0
        and mem_sec["total_true_admissions"] == mem_sec["total_true_attempts"]
        and mem_sec["total_attack_attempts"] > 0
    )
    checks.append({"check": "research_membrane_zero_false_admissions", "passed": membrane_ok})

    # 5. Complete state-dependent Jacobian JVP/VJP validation passed
    jac_ok = bool(stab["complete_recurrent_stability"]["jvp_vjp_validation_all_passed"])
    checks.append({"check": "state_dependent_jacobian_jvp_validation", "passed": jac_ok})

    # 6. KC-GYM-01 exact parity & KC25 zero verified wrong halts
    kc_ok = (
        halt["kc_gym_parity"]["passed"] is True
        and halt["kc_gym_parity"]["total_tasks"] == 648
        and all(r["verified_wrong_future"] == 0 for r in halt["kc25_verified_vs_empirical"])
    )
    checks.append({"check": "kc_gym_parity_and_kc25_zero_verified_errors", "passed": kc_ok})

    # 7. Verifier-gated halting respects <= 2 pp verified accuracy degradation gate & explicit empirical label
    vg = halt["aleph_halting_controllers"]["operating_point_0_85"]["verifier_gated"]
    fd = halt["aleph_halting_controllers"]["baselines"]["fixed_depth_r4"]
    deg_pp = (fd["verified_accuracy"] - vg["verified_accuracy"]) * 100.0
    halt_ok = (
        deg_pp <= 2.0
        and vg["certification_tier"] == "empirical_with_full_depth_fallback"
    )
    checks.append(
        {
            "check": "halting_degradation_gate_and_certification_label",
            "passed": halt_ok,
            "deg_pp": round(deg_pp, 3),
        }
    )

    # 8. Resource policy (< 1.5 GiB RSS across BOTH extraction & campaign, CPU-only, 2 threads, frozen backbone)
    pol = res["compute_policy"]
    res_ok = (
        pol["device"] == "cpu_only"
        and pol["threads_configured"] == 2
        and pol["paid_inference_calls"] == 0
        and pol["remote_downloads"] == 0
        and pol["backbone_weights_frozen"] is True
        and pol["variable_depth_kv_modified"] is False
        and pol["runtime_promoted"] is False
        and res["extraction_peak_rss_mib"] < 1536.0
        and res["campaign_peak_rss_mib"] < 1536.0
    )
    checks.append(
        {
            "check": "resource_policy_and_1_5_gib_rss_cap",
            "passed": res_ok,
            "extraction_peak_rss_mib": res["extraction_peak_rss_mib"],
            "campaign_peak_rss_mib": res["campaign_peak_rss_mib"],
        }
    )

    # 9. Privacy & custody hygiene: zero leaked paths, secrets, or confirmation seeds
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
        "schema": "se14.independent_audit.v1",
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

    receipt = audit_se14_directory(args.dir, confirm_seeds_file=args.confirm_seeds_file)
    out_path = args.out or (args.dir / "SE14_AUDIT_RECEIPT.json")
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    n_pass = sum(int(c["passed"]) for c in receipt["checks"])
    print(f"SE14 AUDIT {receipt['status']} ({n_pass}/{len(receipt['checks'])} checks)")
    for chk in receipt["checks"]:
        if not chk["passed"]:
            print("  FAIL:", chk)
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
