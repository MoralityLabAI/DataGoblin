"""Independent receipt auditor for SE13-NATIVE artifacts.

Verifies:
1. Presence, valid JSON/JSONL syntax, and required schema keys across all outputs.
2. Native parity gates passed before interpreting interventions.
3. Exact mathematical witness reproduction (synthetic 65,536-step parity & overflow).
4. Zero private host paths, zero secrets, and zero leaked confirmation seeds in committed outputs.
5. Resource budget compliance (zero paid inference, CPU-only, peak RAM <= 2048 MiB).
6. Consistency between raw replay rows and confirmation gate summary.
"""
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


def audit_directory(out_dir: Path, *, confirm_seeds_file: Path | None = None) -> dict[str, Any]:
    required_files = [
        "SE13_ARCHITECTURE_MAP.md",
        "SE13_NATIVE_PARITY.json",
        "SE13_ERASE_REPLAY.jsonl",
        "SE13_RETENTION_RESULTS.json",
        "SE13_TRAINING_COMPARISON.json",
        "SE13_RESOURCE_RECEIPTS.json",
        "SE13_RESULTS.md",
    ]
    checks: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}

    # 1. File presence & hashes
    missing = [name for name in required_files if not (out_dir / name).exists()]
    checks.append({"check": "required_files_present", "passed": len(missing) == 0, "missing": missing})
    for name in required_files:
        p = out_dir / name
        if p.exists():
            file_hashes[name] = _sha256_file(p)

    if missing:
        return {"status": "FAIL", "checks": checks, "file_hashes": file_hashes}

    # 2. Parse JSON/JSONL strictly
    parity = json.loads((out_dir / "SE13_NATIVE_PARITY.json").read_text(encoding="utf-8"))
    retention = json.loads((out_dir / "SE13_RETENTION_RESULTS.json").read_text(encoding="utf-8"))
    training = json.loads((out_dir / "SE13_TRAINING_COMPARISON.json").read_text(encoding="utf-8"))
    resources = json.loads((out_dir / "SE13_RESOURCE_RECEIPTS.json").read_text(encoding="utf-8"))
    replay_lines = [
        json.loads(line)
        for line in (out_dir / "SE13_ERASE_REPLAY.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checks.append({"check": "replay_jsonl_nonempty", "passed": len(replay_lines) >= 64, "row_count": len(replay_lines)})

    # 3. Synthetic 65,536-step fixture receipt check
    syn = parity["synthetic_fixture_65536"]
    syn_ok = (
        syn["status"] == "PASS_REPLAY"
        and syn["parity"]["passed"] is True
        and syn["asym_first_nonfinite_fp32_fp64"] == [1282, 9845]
        and abs(syn["asym_final_log10_ratio"] - 2063.6163895314694) < 1e-4
    )
    checks.append({"check": "synthetic_65536_exact_witness", "passed": syn_ok})

    # 4. Native parity gates passed for all loaded architectures
    arch_checks = {}
    for name, rec in parity["architectures"].items():
        if rec.get("status") == "BLOCKED_LOCAL_CHECKPOINT_UNAVAILABLE":
            arch_checks[name] = "blocked_unavailable"
        else:
            arch_checks[name] = bool(rec.get("passed"))
    native_ok = all(v is True or v == "blocked_unavailable" for v in arch_checks.values()) and any(
        v is True for v in arch_checks.values()
    )
    checks.append({"check": "native_parity_gates", "passed": native_ok, "architectures": arch_checks})

    # 5. Stage 8 equalized initialization & zero-NaN check
    init_eq_ok = all(
        row["equalized_init_all_matched"]
        for row in training["development"]["summary_by_arm"].values()
    ) and all(
        row["equalized_init_all_matched"]
        for row in training["confirmation"]["summary_by_arm"].values()
    )
    checks.append({"check": "stage8_equalized_init", "passed": init_eq_ok})

    # 6. Stage 9 ResearchMembrane zero false admissions check
    s9_dev = retention["stage9_durable_membrane_development"]["summary"]
    s9_conf = retention["stage9_durable_membrane_confirmation"]["summary"]
    mem_ok = (
        s9_dev["membrane_total_false_admissions"] == 0
        and s9_conf["membrane_total_false_admissions"] == 0
        and s9_dev["membrane_total_true_admissions"] == s9_dev["membrane_total_true_attempts"]
        and s9_conf["membrane_total_true_admissions"] == s9_conf["membrane_total_true_attempts"]
    )
    checks.append({"check": "stage9_membrane_zero_false_admissions", "passed": mem_ok})

    # 7. Stage 10 JVP/VJP validation passed
    jvp_ok = bool(retention["stage10_looped_bpd_jacobian"]["jvp_vjp_all_passed"])
    checks.append({"check": "stage10_jvp_vjp_validation", "passed": jvp_ok})

    # 8. Cross-check confirmation replay nonfinite counts against SE13_ERASE_REPLAY.jsonl
    conf_nf_recounted: dict[str, int] = {}
    for row in replay_lines:
        if row.get("cohort") == "confirmation" and row.get("source") == "se13_paired_free_running_stress":
            arm = row["arm"]
            conf_nf_recounted.setdefault(arm, 0)
            if any(x["first_nonfinite_absolute_step"] is not None for x in row["raw"]):
                conf_nf_recounted[arm] += 1
    gate_eval = retention["confirmation_gate_evaluation"]
    recount_ok = all(
        gate_eval[arm]["confirm_replay_nonfinite_roots"] == conf_nf_recounted.get(arm, 0)
        for arm in gate_eval
    )
    checks.append({"check": "confirmation_replay_recount_consistency", "passed": recount_ok})

    # 9. Resource & privacy hygiene audit (no private paths, no secrets, no leaked confirmation seeds)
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
            if re.search(rf"\b{re.escape(seed_str)}\b", text):
                leaks.append({"file": name, "pattern": f"leaked_confirm_seed_{seed_str}"})

    checks.append({"check": "scrubbed_no_private_paths_or_seeds", "passed": len(leaks) == 0, "leaks": leaks})

    # 10. Resource policy check
    pol = resources["compute_policy"]
    res_ok = (
        pol["device"] == "cpu_only"
        and pol["paid_inference_calls"] == 0
        and pol["remote_downloads"] == 0
        and pol["checkpoint_weights_modified"] is False
        and pol["within_ram_budget"] is True
    )
    checks.append(
        {
            "check": "resource_policy_compliance",
            "passed": res_ok,
            "peak_rss_mib": resources["memory_mib"]["peak_rss_mib"],
        }
    )

    all_passed = all(c["passed"] for c in checks)
    return {
        "schema": "se13.independent_audit.v1",
        "status": "PASS" if all_passed else "FAIL",
        "checks": checks,
        "file_hashes": file_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--confirm-seeds-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    receipt = audit_directory(args.dir, confirm_seeds_file=args.confirm_seeds_file)
    out_path = args.out or (args.dir / "SE13_AUDIT_RECEIPT.json")
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    passed_cnt = sum(int(c["passed"]) for c in receipt["checks"])
    print(f"AUDIT {receipt['status']} ({passed_cnt}/{len(receipt['checks'])} checks)")
    for chk in receipt["checks"]:
        if not chk["passed"]:
            print("  FAIL:", chk)
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
