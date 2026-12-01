"""Stage A: Programmatic audit of RSI-03 attribution, custody, and local checkpoint ladder inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json


def _file_sha_short(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stage_a_audit(
    *,
    repo_root: Path,
    out_path: Path,
    checkpoints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit RSI-03 receipts & code as immutable dev evidence and record exact attribution corrections."""
    rsi03_dir = repo_root / "training" / "rlt_gym" / "rsi03"
    rec_dir = rsi03_dir / "receipts"

    stage_b = json.loads((rec_dir / "stage_b_reasoning_gym.json").read_text(encoding="utf-8"))
    stage_c = json.loads((rec_dir / "stage_c_qualification.json").read_text(encoding="utf-8"))
    stage_e = json.loads((rec_dir / "stage_e_student_fit.json").read_text(encoding="utf-8"))
    stage_f = json.loads((rec_dir / "stage_f_bpd_controller.json").read_text(encoding="utf-8"))
    stage_g = json.loads((rec_dir / "stage_g_compactification.json").read_text(encoding="utf-8"))
    res_cap = json.loads((rec_dir / "resource_cap_summary.json").read_text(encoding="utf-8"))

    # Inspect RSI-03 source files for exact methodological audit points
    resident_src = (rsi03_dir / "resident_gym.py").read_text(encoding="utf-8")
    fit_src = (rsi03_dir / "student_fit.py").read_text(encoding="utf-8")

    uses_best_wrong_filter = "wrong_indices = [i for i, (ok, _) in enumerate(verdicts) if not ok]" in resident_src
    moving_ref_reuses_cached_text = 't_entry = item["t_prev_unverified"]' in fit_src and "generate" not in fit_src
    train_peak_mib = res_cap["runs"]["stage_eg_training_8192mib"]["vramorama_report"]["peak_mib"]
    train_limit_mib = res_cap["runs"]["stage_eg_training_8192mib"]["limit_mib"]

    audit = {
        "schema": "dg-rsi-04.stage_a_audit.v1",
        "rsi03_base_commit": "b8dbde2a5a9d4cd899f9e63057b61e1543995c53",
        "rsi03_pr": {
            "number": 262,
            "url": "https://github.com/MoralityLabAI/DataGoblin/pull/262",
            "status": "opened_on_pr_190",
        },
        "rsi03_receipt_digests_preserved_immutable": {p.name: sha256_file(p) for p in sorted(rec_dir.glob("*.json"))},
        "attribution_corrections": [
            {
                "id": "AUDIT-01-moving-weights-vs-regenerated-text",
                "finding": (
                    "RSI-03 Arms C and F updated teacher weights online (moving teacher weights) "
                    "while keeping the reference completion string and prior-attempt prompt text fixed "
                    "from Stage B (cached reference text)."
                ),
                "verified_in_rsi03_source": moving_ref_reuses_cached_text,
                "dg_rsi_04_remediation": (
                    "Stage D executes a full 2x2 factorial crossing {frozen, moving} teacher weights "
                    "with {frozen, genuinely regenerated on-policy} reference text between rounds."
                ),
            },
            {
                "id": "AUDIT-02-implicit-verifier-in-best-wrong-prior",
                "finding": (
                    "RSI-03 resident_gym selected best_wrong by filtering out gold_idx using exact "
                    "verdicts, giving unverified Arms B/C/D an implicitly verifier-selected wrong prior "
                    "context even though their completion targets were unverified."
                ),
                "verified_in_rsi03_source": uses_best_wrong_filter,
                "dg_rsi_04_remediation": (
                    "All unverified arms in DG-RSI-04 use strictly verifier-free model-chosen attempt-1 "
                    "priors (c1 = argmax, zero gold filtering), strictly separated from privileged "
                    "verified-reference arms."
                ),
            },
            {
                "id": "AUDIT-03-metric-decomposition",
                "finding": (
                    "RSI-03 reported candidate ranking, open-ended generation, stochastic expected "
                    "accuracy, greedy argmax accuracy, and verifier-gated pass@k across tables."
                ),
                "rsi03_separated_dev_metrics_cal": {
                    "open_ended_json_parsed_rate": (
                        stage_b["open_ended_diagnostic"]["d1_json_parsed"]
                        / max(1, stage_b["open_ended_diagnostic"]["roots"])
                    ),
                    "open_ended_exact_verified_rate": (
                        stage_b["open_ended_diagnostic"]["d1_verified"]
                        / max(1, stage_b["open_ended_diagnostic"]["roots"])
                    ),
                    "candidate_ranking_greedy_acc_d1": stage_b["cal_summary"]["independent_single"]["greedy_acc"],
                    "candidate_ranking_stochastic_expected_acc_d1": (
                        stage_b["cal_summary"]["independent_single"]["expected_acc"]
                    ),
                    "verifier_assisted_best_of_4_acc": (
                        stage_b["cal_summary"]["independent_repeated_4"]["best_of_4_acc"]
                    ),
                    "verifier_assisted_expected_pass_at_4": (
                        stage_b["cal_summary"]["independent_repeated_4"]["expected_pass_at_4"]
                    ),
                    "free_running_gate_passed": stage_c["free_running_gate_passed"],
                },
                "dg_rsi_04_remediation": (
                    "All DG-RSI-04 stages keep these five metrics in strictly separate schema fields."
                ),
            },
            {
                "id": "AUDIT-04-projected-vs-measured-compression-speedup",
                "finding": (
                    "RSI-03's 6.27x combined speedup (4.12x d4/d1 x 1.5214x K06) is a multiplicative "
                    "projection; actual post-fit student inference runtime with adapters or merged "
                    "weights was not separately timed on the resident runtime."
                ),
                "rsi03_projected_combined_speedup": (
                    stage_g["matched_workload_combined_benchmark"]["multiplicative_combined_speedup_d4_x_k06"]
                ),
                "reclassified_label": "multiplicative_projection_not_measured_student_runtime",
                "dg_rsi_04_remediation": (
                    "DG-RSI-04 directly measures actual fitted student inference wall/CPU latency "
                    "(both PyTorch LoRA and merged Q4-P16 resident VNNI) before making end-to-end "
                    "compression claims."
                ),
            },
            {
                "id": "AUDIT-05-bpd-vs-family-only-and-training-ram-headroom",
                "finding": (
                    f"RSI-03 BPD error controller "
                    f"(AUC={stage_f['controllers']['bpd_loop_full']['cal_error_roc_auc']}) "
                    f"added only +0.0016 AUC over family_only "
                    f"({stage_f['controllers']['family_only']['cal_error_roc_auc']}), "
                    f"and Stage E peaked at {train_peak_mib} MiB / {train_limit_mib} MiB "
                    f"(only {train_limit_mib - train_peak_mib} MiB headroom)."
                ),
                "rsi03_train_peak_mib": train_peak_mib,
                "rsi03_train_headroom_mib": train_limit_mib - train_peak_mib,
                "dg_rsi_04_remediation": (
                    "Stage F trains marginal-utility V(x,R) controllers with explicit feature-acquisition "
                    "costs and residualized BPD; Stages C-E use streaming BF16 loading + gradient "
                    "checkpointing / microbatching to stay well below 6500 MiB."
                ),
            },
        ],
        "local_checkpoint_ladder": checkpoints,
        "rsi03_arm_summary_dev_evidence": {
            name: {
                "cal_greedy_acc": arm["cal_greedy_acc"],
                "cal_expected_acc": arm["cal_expected_acc"],
                "cal_greedy_delta_vs_base": arm["cal_greedy_delta_vs_base"],
            }
            for name, arm in stage_e["arms"].items()
        },
    }
    audit["audit_digest"] = sha256_json(audit)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[Stage A] Audit written ({len(audit['attribution_corrections'])} findings, "
        f"digest={audit['audit_digest'][:12]})"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    ckpts = [
        {
            "label": "aleph_10m_step39",
            "tokens_seen": 10_000_000,
            "step": 39,
            "source_sha256": "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8",
            "local_available": True,
            "packed_q4_ready": True,
        },
        {
            "label": "aleph_100m_step383",
            "tokens_seen": 100_000_000,
            "step": 383,
            "source_sha256": "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991",
            "local_available": True,
            "packed_q4_ready": True,
        },
        {
            "label": "aleph_400m_gold_v1",
            "tokens_seen": 400_000_000,
            "step": 999,
            "source_sha256": "921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a",
            "local_available": True,
            "packed_q4_ready": True,
            "selected_primary_backbone": True,
        },
        {
            "label": "aleph_1b_next450m_step2420",
            "tokens_seen": 1_000_000_000,
            "step": 2420,
            "source_sha256": "54cd8cef41e3759cbc0b8dff3d402d4e5cd7a91538adc7ed249c7c6bd3f706ae",
            "local_available": False,
            "note": (
                "Only TPU metadata JSON present locally; weights not present on disk "
                "and not downloaded per policy."
            ),
        },
    ]
    run_stage_a_audit(repo_root=root, out_path=args.out, checkpoints=ckpts)


if __name__ == "__main__":
    main()
