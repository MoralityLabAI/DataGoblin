"""CLI entry point for GoblinBench v3 pack generation and live Tinker campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import DEFAULT_SEED
from .corpus import generate_pack
from .tinker_runner import run_full_campaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="Generate split-disjoint GoblinBench v3 pack offline.")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--train-per-family", type=int, default=24)
    gen.add_argument("--dev-per-family", type=int, default=4)
    gen.add_argument("--ood-per-family", type=int, default=6)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)

    run = sub.add_parser("campaign", help="Run full live Tinker GoblinBench v3 + Data Ogre campaign.")
    run.add_argument("--pack", type=Path, required=True)
    run.add_argument("--work-dir", type=Path, required=True)
    run.add_argument("--receipts-dir", type=Path, required=True)
    run.add_argument("--key-file", type=Path, default=None)
    run.add_argument("--fresh-ood-pack", type=Path, default=None)
    run.add_argument("--distill-mode", choices=("authentic_star", "clean_opsd_vis2think"), default="authentic_star")
    run.add_argument("--mine-budget", type=int, default=48)
    run.add_argument("--sft-epochs", type=int, default=2)
    run.add_argument("--sft-lr", type=float, default=2e-5)
    run.add_argument("--rlvr-rounds", type=int, default=6)
    run.add_argument("--rlvr-loss", choices=("cispo", "gspo", "importance_sampling"), default="cispo")
    run.add_argument("--rlvr-lr", type=float, default=2e-5)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--try-export-hf", action="store_true")
    run.add_argument("--stop-after", choices=("baselines", "distill", "all"), default="all")

    args = parser.parse_args()
    if args.cmd == "generate":
        manifest = generate_pack(
            args.out,
            train_per_family=args.train_per_family,
            dev_per_family=args.dev_per_family,
            ood_per_family=args.ood_per_family,
            seed=args.seed,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        summary = run_full_campaign(
            args.pack,
            args.work_dir,
            args.receipts_dir,
            key_file=args.key_file,
            fresh_ood_pack=args.fresh_ood_pack,
            distill_mode=args.distill_mode,
            mine_budget=args.mine_budget,
            sft_epochs=args.sft_epochs,
            sft_lr=args.sft_lr,
            rlvr_rounds=args.rlvr_rounds,
            rlvr_loss=args.rlvr_loss,
            rlvr_lr=args.rlvr_lr,
            workers=args.workers,
            try_export_hf=args.try_export_hf,
            stop_after=args.stop_after,
        )
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in ("wall_seconds", "dev_selection", "paired_ood", "paired_fresh_ood")
                    if k in summary
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
