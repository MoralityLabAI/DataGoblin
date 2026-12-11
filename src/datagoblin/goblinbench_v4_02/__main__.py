"""CLI entry point for GoblinBench v4.02 (GB-V4-02) offline & live workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bpd_student_gym import run_bpd_student_study
from .campaign_v42 import run_v42_full_campaign
from .phase0_identity import run_phase0_identity_audit
from .recovery_gym import generate_v42_pack


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagoblin.goblinbench_v4_02")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate fresh sealed GB-V4-02 pack (>=128 held-out roots).")
    p_gen.add_argument("--out", type=Path, required=True)
    p_gen.add_argument("--seed", type=int, default=20261215)

    p_stu = sub.add_parser("student-gym", help="Run BPD-compatible local Looped Transformer student gym.")
    p_stu.add_argument("--out", type=Path, required=True)
    p_stu.add_argument("--steps", type=int, default=220)
    p_stu.add_argument("--device", type=str, default="auto")

    p_p0 = sub.add_parser("phase0", help="Run Phase 0 archived V4 SFT identity audit on Tinker.")
    p_p0.add_argument("--v4-pack", type=Path, required=True)
    p_p0.add_argument("--v3-pack", type=Path, required=True)
    p_p0.add_argument("--v3-fresh-ood", type=Path, required=True)
    p_p0.add_argument("--orig-v4-receipts", type=Path, required=True)
    p_p0.add_argument("--orig-v4-dev-cache", type=Path, required=True)
    p_p0.add_argument("--work-dir", type=Path, required=True)
    p_p0.add_argument("--receipts-dir", type=Path, required=True)

    p_camp = sub.add_parser("campaign", help="Run full GB-V4-02 multi-seed recovery campaign on Tinker.")
    p_camp.add_argument("--restored-v4-state", type=str, required=True)
    p_camp.add_argument("--v42-pack", type=Path, required=True)
    p_camp.add_argument("--v3-pack", type=Path, required=True)
    p_camp.add_argument("--v3-fresh-ood", type=Path, required=True)
    p_camp.add_argument("--v3-auth-cache", type=Path, required=True)
    p_camp.add_argument("--auth-star-dir", type=Path, required=True)
    p_camp.add_argument("--v4-sft-dir", type=Path, required=True)
    p_camp.add_argument("--work-dir", type=Path, required=True)
    p_camp.add_argument("--receipts-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        manifest = generate_v42_pack(args.out, seed=args.seed)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.cmd == "student-gym":
        rec = run_bpd_student_study(out_dir=args.out, steps=args.steps, device_preference=args.device)
        print(
            json.dumps(
                {
                    "device": rec["device"],
                    "peak_vram_mib": rec["peak_vram_mib"],
                    "trace_format_ablation": {
                        k: v["mean_eval_action_accuracy"] for k, v in rec["trace_format_ablation"].items()
                    },
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "phase0":
        run_phase0_identity_audit(
            v4_pack_dir=args.v4_pack,
            v3_pack_dir=args.v3_pack,
            v3_fresh_ood_dir=args.v3_fresh_ood,
            orig_v4_receipts_dir=args.orig_v4_receipts,
            orig_v4_dev_cache_dir=args.orig_v4_dev_cache,
            work_dir=args.work_dir,
            out_receipts_dir=args.receipts_dir,
        )
        return 0
    if args.cmd == "campaign":
        run_v42_full_campaign(
            restored_v4_sft_state=args.restored_v4_state,
            v42_pack_dir=args.v42_pack,
            v3_pack_dir=args.v3_pack,
            v3_fresh_ood_dir=args.v3_fresh_ood,
            v3_authentic_cache=args.v3_auth_cache,
            auth_star_local_dir=args.auth_star_dir,
            v4_sft_local_dir=args.v4_sft_dir,
            work_dir=args.work_dir,
            receipts_dir=args.receipts_dir,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
