"""CLI entry point for GoblinBench v4 (GB-V4-01) generation, restoration, ablations, and campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import DEFAULT_SEED
from .campaign import run_v4_campaign
from .channel_fidelity import run_phase_c_channel_fidelity
from .generators import generate_v4_pack
from .hf_restore import (
    delete_tinker_temp_checkpoint,
    fetch_and_verify_hf_adapter,
    upload_adapter_to_tinker,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="Generate split-disjoint GB-V4 pack offline.")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)

    rst = sub.add_parser("restore", help="Download, verify, and restore Authentic Star from HF to Tinker.")
    rst.add_argument("--local-dir", type=Path, required=True)
    rst.add_argument("--hf-key-file", type=Path, default=None)
    rst.add_argument("--key-file", type=Path, default=None)
    rst.add_argument("--ttl-seconds", type=int, default=14400)

    cln = sub.add_parser("cleanup", help="Delete a temporary Tinker checkpoint created during GB-V4.")
    cln.add_argument("--tinker-path", type=str, required=True)
    cln.add_argument("--key-file", type=Path, default=None)

    pc = sub.add_parser("phase-c", help="Run Phase C controlled multi-seed channel-fidelity ablation.")
    pc.add_argument("--restored-state", type=str, required=True)
    pc.add_argument("--v3-pack", type=Path, required=True)
    pc.add_argument("--v3-authentic-cache", type=Path, required=True)
    pc.add_argument("--work-dir", type=Path, required=True)
    pc.add_argument("--receipts-dir", type=Path, required=True)
    pc.add_argument("--key-file", type=Path, default=None)

    run = sub.add_parser("campaign", help="Run full GB-V4 Phases B, D, E campaign on Tinker.")
    run.add_argument("--restored-state", type=str, required=True)
    run.add_argument("--v4-pack", type=Path, required=True)
    run.add_argument("--v3-pack", type=Path, required=True)
    run.add_argument("--v3-fresh-ood", type=Path, required=True)
    run.add_argument("--v3-authentic-cache", type=Path, required=True)
    run.add_argument("--work-dir", type=Path, required=True)
    run.add_argument("--receipts-dir", type=Path, required=True)
    run.add_argument("--key-file", type=Path, default=None)
    run.add_argument("--hf-key-file", type=Path, default=None)
    run.add_argument("--sft-epochs", type=int, default=2)
    run.add_argument("--sft-lr", type=float, default=2.5e-5)
    run.add_argument("--rlvr-rounds", type=int, default=6)
    run.add_argument("--rlvr-lr", type=float, default=1.5e-5)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--no-export-hf", action="store_true")

    args = parser.parse_args()
    if args.cmd == "generate":
        print(json.dumps(generate_v4_pack(args.out, seed=args.seed), indent=2, sort_keys=True))
    elif args.cmd == "restore":
        files, hf_meta = fetch_and_verify_hf_adapter(args.local_dir, hf_key_file=args.hf_key_file)
        ext, tk_meta = upload_adapter_to_tinker(
            files,
            lora_rank=int(hf_meta["adapter_config"]["r"]),
            ttl_seconds=args.ttl_seconds,
            key_file=args.key_file,
        )
        print(json.dumps({"tinker_path": ext, "hf": hf_meta, "tinker": tk_meta}, indent=2, sort_keys=True))
    elif args.cmd == "cleanup":
        print(json.dumps(delete_tinker_temp_checkpoint(args.tinker_path, key_file=args.key_file), indent=2))
    elif args.cmd == "phase-c":
        res = run_phase_c_channel_fidelity(
            args.restored_state,
            args.v3_pack,
            args.v3_authentic_cache,
            args.work_dir,
            args.receipts_dir,
            key_file=args.key_file,
        )
        print(json.dumps(res["pooled_paired_vis2think_vs_authentic"], indent=2, sort_keys=True))
    else:
        res = run_v4_campaign(
            args.restored_state,
            args.v4_pack,
            args.v3_pack,
            args.v3_fresh_ood,
            args.v3_authentic_cache,
            args.work_dir,
            args.receipts_dir,
            key_file=args.key_file,
            hf_key_file=args.hf_key_file,
            sft_epochs=args.sft_epochs,
            sft_lr=args.sft_lr,
            rlvr_rounds=args.rlvr_rounds,
            rlvr_lr=args.rlvr_lr,
            workers=args.workers,
            export_winner_hf=not args.no_export_hf,
        )
        print(
            json.dumps(
                {k: res[k] for k in ("wall_seconds", "dev_selection", "targets_evaluation") if k in res},
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
