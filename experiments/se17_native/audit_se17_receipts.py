"""Independent receipt auditor for SE17-NATIVE artifacts."""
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


def audit_se17_directory(out_dir: Path, *, confirm_seeds_file: Path | None = None) -> dict[str, Any]:
    required_files = [
        "SE17_STAGE_A_NORM_CORRECTED.json",
        "SE17_PRECISION_PROBE_RECEIPT.json",
        "SE17_STAGE_C_BOUNDED_WRITES.json",
        "SE17_STAGE_D_FIXED_BYTE_MEMORY.json",
        "SE17_STAGE_E_WHITENED_RETRIEVAL.json",
        "SE17_RESOURCE_RECEIPTS.json",
        "SE17_RESULTS.md",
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
        return {"schema": "se17.independent_audit.v1", "status": "FAIL", "checks": checks, "file_hashes": file_hashes}

    sa = json.loads((out_dir / "SE17_STAGE_A_NORM_CORRECTED.json").read_text(encoding="utf-8"))
    sb = json.loads((out_dir / "SE17_PRECISION_PROBE_RECEIPT.json").read_text(encoding="utf-8"))
    sc = json.loads((out_dir / "SE17_STAGE_C_BOUNDED_WRITES.json").read_text(encoding="utf-8"))
    sd = json.loads((out_dir / "SE17_STAGE_D_FIXED_BYTE_MEMORY.json").read_text(encoding="utf-8"))
    se = json.loads((out_dir / "SE17_STAGE_E_WHITENED_RETRIEVAL.json").read_text(encoding="utf-8"))
    res = json.loads((out_dir / "SE17_RESOURCE_RECEIPTS.json").read_text(encoding="utf-8"))

    # 1. Stage A: Norm-corrected retention validated & degenerate keys rejected
    a_ok = (
        sa["degenerate_keys_rejected"] is True
        and sa["all_exact_cases_passed"] is True
        and all(r["se17_excess"] == 0.0 for r in sa["se16_vs_se17_key_drift_comparison"])
    )
    checks.append({"check": "stage_a_norm_corrected_and_drift_eliminated", "passed": a_ok})

    # 2. Stage B: Exact dyadic postconditions, escalation, and H=1024/8192/65536 propagation
    b_ok = (
        len(sb["arithmetic_vs_storage_matrix"]) >= 8
        and sb["escalation_and_abstention_64writes"]["certified_accepted"] == 64
        and all(str(h) in sb["horizon_error_propagation"] for h in (1024, 8192, 65536))
        and sb["horizon_error_propagation"]["65536"]["all_finite"] is True
    )
    checks.append({"check": "stage_b_exact_dyadic_and_horizon_propagation", "passed": b_ok})

    # 3. Stage C: 6 gates compared + feasibility + membrane high-trust write binding
    gates = (
        "se15_radial_damping",
        "se16_smooth_retention",
        "se16_clipped_retention",
        "constant_arm_f",
        "se17_bounded_write_retention",
        "exact_key_overwrite",
    )
    c_ok = (
        all(g in sc["confirmation_200step"]["summary_by_gate"] for g in gates)
        and sc["membrane_trust_binding_audit"]["all_unauthorized_downgraded"] is True
        and sc["feasibility_and_displacement_audit"]["all_displacement_bounds_respected"] is True
    )
    checks.append({"check": "stage_c_bounded_writes_and_trust_binding", "passed": c_ok})

    # 4. Stage D: Every serialized transition <= 8,192 B + causal allocator + Pareto frontier
    d_ok = (
        sd["all_transitions_within_8192_bytes"] is True
        and sd["causal_online_uses_past_events_only"] is True
        and len(sd["pareto_frontier_policies"]) >= 1
        and all(
            p in sd["confirmation_by_policy"]
            for p in (
                "plastic_only_8192",
                "cache_only_8192",
                "fixed_hybrid_4096_4096",
                "offline_oracle_upper_bound",
                "causal_online_allocator",
            )
        )
    )
    checks.append({"check": "stage_d_fixed_byte_serialization_and_pareto", "passed": d_ok})

    # 5. Stage E: Whitened retrieval across 16/32/64/128-d + lexical/entity/unseen + depth held
    e_ok = (
        all(str(dim) in se["dimension_compression_sweep"] for dim in (16, 32, 64, 128))
        and "lexical_surface_baseline" in se
        and "full_2048d_whitened" in se
        and se["native_adaptive_depth_status"] == "HELD_NOT_RERUN_ON_UNCHANGED_100M_CHECKPOINT"
    )
    checks.append({"check": "stage_e_whitened_retrieval_and_depth_held", "passed": e_ok})

    # 6. Resource policy (< 1.5 GiB across all processes, CPU-only, 2 threads, frozen backbone)
    pol = res["compute_policy"]
    r_ok = (
        pol["device"] == "cpu_only"
        and pol["threads_configured"] == 2
        and pol["paid_inference_calls"] == 0
        and pol["remote_downloads"] == 0
        and pol["backbone_weights_frozen"] is True
        and pol["native_kv_runtime_frozen"] is True
        and pol["native_adaptive_depth_promoted"] is False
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
        "schema": "se17.independent_audit.v1",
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

    receipt = audit_se17_directory(args.dir, confirm_seeds_file=args.confirm_seeds_file)
    out_path = args.out or (args.dir / "SE17_AUDIT_RECEIPT.json")
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    n_pass = sum(int(c["passed"]) for c in receipt["checks"])
    print(f"SE17 AUDIT {receipt['status']} ({n_pass}/{len(receipt['checks'])} checks)")
    for chk in receipt["checks"]:
        if not chk["passed"]:
            print("  FAIL:", chk)
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
